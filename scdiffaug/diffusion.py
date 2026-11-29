"""Forward DDPM, conditional DDIM sampling, and the seven generator losses."""

import torch
import torch.nn.functional as F

from . import LOOSE


def region_l1(a, b, mask):
    w = mask.expand_as(a)
    dims = tuple(range(1, a.ndim))
    return ((a - b).abs() * w).sum(dims) / w.sum(dims).clamp_min(1e-8)


def ssim(a, b):
    axis = torch.arange(-5, 6, device=a.device, dtype=a.dtype)
    k = torch.exp(-0.5 * (axis / 1.5).square())
    k /= k.sum()
    filt = (k[:, None] * k[None, :]).expand(a.shape[1], 1, 11, 11).contiguous()

    def avg(x):
        return F.conv2d(F.pad(x, (5, 5, 5, 5), mode="replicate"), filt, groups=x.shape[1])

    ma, mb = avg(a), avg(b)
    va, vb = (avg(a * a) - ma * ma).clamp_min(0), (avg(b * b) - mb * mb).clamp_min(0)
    cov = avg(a * b) - ma * mb
    lum = (2 * ma * mb + 0.01**2) / (ma.square() + mb.square() + 0.01**2)
    contrast = (2 * cov + 0.03**2) / (va + vb + 0.03**2)
    return (lum * contrast).mean()


def diversity_loss(features, sigma, labels=None):
    if len(features) < 2:
        return features.sum() * 0
    distance = torch.pdist(features, p=2)
    if labels is not None:
        left, right = torch.triu_indices(len(features), len(features), offset=1, device=features.device)
        distance = distance[labels[left] == labels[right]]
        if distance.numel() == 0:
            return features.sum() * 0
    return torch.exp(-distance.square() / sigma**2).mean()


def margin_loss(logits, labels, rivals, delta):
    allowed = rivals[labels]
    # If a target has no validation confusion above threshold, its margin is inactive.
    competitors = logits.masked_fill(~allowed, -torch.inf).amax(1)
    target = logits.gather(1, labels[:, None]).flatten()
    return F.relu(delta + competitors - target).square().mean()


def blend(candidate, source, soft):
    return soft * candidate + (1 - soft) * source


def conditions(x, geo, detector, level, *, reconstruction=False):
    mask, soft = geo["mask"], geo["soft"]
    if level >= 2:
        with torch.no_grad():
            observed_edge, observed_wire = detector(x)
        if reconstruction:
            edge, wire = observed_edge, observed_wire
        else:
            wire = geo["wire"]
            target = torch.maximum(geo["contour"], wire)
            edge = (1 - mask) * observed_edge + mask * target
        structural = [edge, geo["contour"], wire]
    else:
        observed_edge = edge = torch.zeros_like(mask)
        structural = [edge] * 3
    control = torch.cat([mask, soft, *structural], dim=1)
    return (x * 2 - 1) * (1 - mask), control, observed_edge, edge


class Diffusion:
    def __init__(self, cfg, device):
        betas = torch.linspace(
            cfg["beta_start"], cfg["beta_end"], cfg["diffusion_steps"], device=device
        )
        self.alpha_bar = torch.cumprod(1 - betas, 0)

    def coefficients(self, t):
        ab = self.alpha_bar[t][:, None, None, None]
        return ab.sqrt(), (1 - ab).sqrt()

    def add_noise(self, clean, t, noise):
        a, b = self.coefficients(t)
        return a * clean + b * noise

    def clean(self, noisy, t, pred):
        a, b = self.coefficients(t)
        return (noisy - b * pred) / a

    def objective(self, model, x, labels, geo, baseline, detector, rivals, level, cfg):
        clean = x * 2 - 1
        t = torch.randint(len(self.alpha_bar), (len(x),), device=x.device)
        noise = torch.randn_like(x)
        noisy = self.add_noise(clean, t, noise)
        ctx, ctrl, source_edge, target_edge = conditions(x, geo, detector, level, reconstruction=True)
        pred = model(noisy, t, ctx, ctrl, labels)
        m, soft = geo["mask"], geo["soft"]
        weight = 1 + cfg["mask_weight"] * soft if level >= 1 else 1
        terms = {"diff": ((noise - pred) * weight).square().mean()}
        if level >= 1:
            raw = (self.clean(noisy, t, pred) + 1) / 2
            rgb = raw.clamp(0, 1)
            terms["def"] = region_l1(raw, x, m).mean()
            terms["bg"] = region_l1(raw, x, 1 - soft).mean() + cfg["ssim_weight"] * (
                1 - ssim((1 - soft) * rgb, (1 - soft) * x)
            )
        if level >= 2:
            edge, wire = detector(rgb)
            terms["edge"] = (
                region_l1(edge, source_edge, 1 - soft)
                + cfg["inside_edge_weight"] * region_l1(edge, target_edge, soft)
            ).mean()
            terms["skel"] = (region_l1(wire, ctrl[:, 4:5], soft) * (labels == LOOSE)).mean()
        if level >= 3:
            logits, features = baseline(blend(rgb, x, soft))
            terms["cls"] = margin_loss(logits, labels, rivals, cfg["margin"])
            terms["div"] = diversity_loss(features, cfg["diversity_sigma"], labels)
        loss = sum(cfg["loss_weights"][name] * value for name, value in terms.items())
        return loss, {name: float(value.detach()) for name, value in terms.items()}

    @torch.no_grad()
    def sample(self, model, x, labels, geo, detector, level, cfg, *, return_raw=False):
        ctx, ctrl, _, _ = conditions(x, geo, detector, level)
        source = 2 * x - 1
        start = round((len(self.alpha_bar) - 1) * cfg["edit_strength"])
        steps = (
            torch.linspace(start, 0, min(start + 1, cfg["sampling_steps"])).round().long().tolist()
        )
        known_noise, latent = torch.randn_like(x), torch.randn_like(x)
        if cfg["edit_strength"] < 1:
            t0 = torch.full((len(x),), start, dtype=torch.long, device=x.device)
            latent = self.add_noise(source, t0, latent)
        support = geo["soft"] > 0
        for i, step in enumerate(steps):
            t = torch.full((len(x),), step, dtype=torch.long, device=x.device)
            latent = torch.where(support, latent, self.add_noise(source, t, known_noise))
            eps = model(latent, t, ctx, ctrl, labels)
            clean = self.clean(latent, t, eps).clamp(-1, 1)
            if i + 1 == len(steps):
                break
            ab, prev = self.alpha_bar[step], self.alpha_bar[steps[i + 1]]
            std = (
                cfg["sampling_eta"] * ((1 - prev) / (1 - ab) * (1 - ab / prev)).clamp_min(0).sqrt()
            )
            direction = (1 - prev - std.square()).clamp_min(0).sqrt() * eps
            latent = prev.sqrt() * clean + direction
            if cfg["sampling_eta"]:
                latent = latent + std * torch.randn_like(latent)
        raw = (clean + 1) / 2
        candidate = blend(raw, x, geo["soft"]).clamp(0, 1)
        return (candidate, raw) if return_raw else candidate

