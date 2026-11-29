"""Standard augmentation, rule edits, and a conditional PatchGAN comparison."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn
from torchvision import transforms as T

from . import BROKEN, CLASSES
from .data import as_image
from .diffusion import blend, region_l1
from .geometry import annotations, raster
from .models import Denoiser, freeze
from .training import fault_batch


def standard_augment(x, size):
    transform = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.RandomResizedCrop(size, scale=(0.82, 1.0), antialias=True),
            T.RandomRotation(8, interpolation=T.InterpolationMode.BILINEAR),
            T.ColorJitter(0.12, 0.12, 0.12, 0.025),
            T.RandomApply([T.GaussianBlur(3, (0.2, 1.0))], p=0.25),
        ]
    )
    x = transform(x)
    if torch.rand(()).item() < 0.35:
        x = (x + 0.025 * torch.randn_like(x)).clamp(0, 1)
    return T.RandomErasing(p=0.20, scale=(0.01, 0.05))(x)


def filled_contour(line):
    im = as_image(line)
    canvas = Image.new("L", (im.width + 2, im.height + 2))
    canvas.paste(im, (1, 1))
    ImageDraw.floodfill(canvas, (0, 0), 128)
    inside = np.array(canvas)[1:-1, 1:-1] != 128
    return torch.from_numpy(inside.copy()).float()[None]


def rule_edit(x, geo, label, row, rng, matched, *, return_raw=False):
    """A notch replaces porcelain with nearby background. A wire edit redraws a local curve."""
    device, size = x.device, x.shape[-1]
    mask, soft = geo["mask"][0], geo["soft"][0]
    yy, xx = torch.where(mask[0] > 0.5)
    xmin, xmax = int(xx.min()), int(xx.max())
    ymin, ymax = int(yy.min()), int(yy.max())
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    w, h = max(xmax - xmin, 1), max(ymax - ymin, 1)
    replacement = torch.roll(x[0], shifts=(round(size * 0.08), round(size * 0.14)), dims=(-2, -1))
    if label == 0:
        # Rule-based restoration uses the annotated healthy target geometry.
        source_loops, old = annotations(row, size)
        body = raster(source_loops, size, fill=True).to(device)
        target_body = filled_contour(geo["contour"][0]).to(device)
        known_body = body * (1 - soft)
        color = (x[0] * known_body).sum((1, 2), keepdim=True) / known_body.sum().clamp_min(1)
        if known_body.sum() < 1:
            raise ValueError("Rule repair requires visible unmasked body pixels")
        result = x[0]
        if old is not None:
            old_wire = raster([old], size, width=max(2, round(size * 0.027))).to(device)
            fill = target_body * color + (1 - target_body) * replacement
            result = blend(fill, result, old_wire * mask)
        restored = (target_body - body).clamp_min(0) * mask
        result = blend(color, result, restored)
        line = F.max_pool2d(geo["wire"], 3, 1, 1)[0] * mask
        result = blend(torch.full_like(result, 0.20), result, line)
    elif label == BROKEN:
        if matched:
            source_loops, _ = annotations(row, size)
            original = raster(source_loops, size, fill=True)
            edited = filled_contour(geo["contour"][0])
            chip = (original - edited).clamp_min(0).to(device) * mask
        else:
            notch = np.array([[xmin, cy - h * 0.3], [cx + w * 0.3, cy], [xmin, cy + h * 0.4]])
            chip = raster([notch], size, fill=True).to(device)
        result = blend(replacement, x[0], chip)
    else:
        if matched:
            _, old = annotations(row, size)
            old_wire = raster(
                [] if old is None else [old], size, width=max(2, round(size * 0.027))
            ).to(device)
            line = F.max_pool2d(geo["wire"], 3, 1, 1)[0]
        else:
            old_wire = torch.zeros_like(mask)
            u = np.linspace(0, 1, 24)
            curve = np.stack(
                [xmin + w * u, cy + h * rng.uniform(0.22, 0.44) * np.sin(np.pi * u)], axis=1
            )
            line = raster([curve], size, width=max(1, round(size * 0.024))).to(device)
        clean = blend(replacement, x[0], old_wire)
        wire_color = (x[0] * mask).sum((1, 2), keepdim=True) / mask.sum().clamp_min(1) * 0.35
        result = blend(wire_color, clean, line)
    raw = result.unsqueeze(0).clamp(0, 1)
    candidate = blend(raw, x, geo["soft"])
    return (candidate, raw) if return_raw else candidate


class Judge(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.labels = nn.Embedding(len(CLASSES), 4)
        self.net = nn.Sequential(
            nn.Conv2d(11, width, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, width * 2, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width * 2, width * 4, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width * 4, 1, 3, padding=1),
        )

    def forward(self, rgb, context, mask, y):
        lab = self.labels(y)[:, :, None, None].expand(-1, -1, *mask.shape[-2:])
        return self.net(torch.cat([rgb, context, mask, lab], 1))


def gan_sample(model, x, geo, y, *, return_raw=False):
    m, soft = geo["mask"], geo["soft"]
    controls = torch.cat([m, soft, torch.zeros_like(m).expand(-1, 3, -1, -1)], 1)
    raw = model(
        torch.randn_like(x), torch.zeros_like(y), (2 * x - 1) * (1 - m), controls, y
    ).sigmoid()
    candidate = blend(raw, x, soft)
    return (candidate, raw) if return_raw else candidate


def fit_gan(rows, cfg, device, rng):
    targets = {k for k, v in cfg.get("synthetic_ratios", {"ps": 1, "zxst": 1}).items() if v > 0}
    targets.update(k for k, v in cfg.get("synthetic_counts", {}).items() if v > 0)
    faults = [r for r in rows if r["label"] in targets]
    if not faults:
        raise ValueError("GAN training requires annotated fault classes")
    gen = Denoiser(cfg["unet_width"]).to(device)
    judge = Judge(cfg["unet_width"]).to(device)
    gopt = torch.optim.Adam(gen.parameters(), lr=cfg["generator_lr"], betas=(0.5, 0.999))
    dopt = torch.optim.Adam(judge.parameters(), lr=cfg["generator_lr"], betas=(0.5, 0.999))
    history = []
    for step in range(cfg["generator_steps"]):
        x, y, geo = fault_batch(faults, cfg, rng, device, level=0)
        m = geo["mask"]
        context = x * (1 - m)
        synth = gan_sample(gen, x, geo, y)
        judge.requires_grad_(True)
        dloss = (
            F.softplus(-judge(x, context, m, y)).mean()
            + F.softplus(judge(synth.detach(), context, m, y)).mean()
        )
        dopt.zero_grad(set_to_none=True)
        dloss.backward()
        dopt.step()
        judge.requires_grad_(False)
        gloss = (
            F.softplus(-judge(synth, context, m, y)).mean()
            + cfg["gan_reconstruction_weight"] * region_l1(synth, x, m).mean()
        )
        gopt.zero_grad(set_to_none=True)
        gloss.backward()
        gopt.step()
        history.append(
            {
                "step": step + 1,
                "generator": float(gloss.detach()),
                "discriminator": float(dloss.detach()),
            }
        )
    return freeze(gen), history

