"""Candidate scoring. All quality terms are computed before the accept decision."""

import numpy as np
import torch
import torch.nn.functional as F

from . import LOOSE, NORMAL
from .diffusion import region_l1


def wire_alignment(probability, points):
    """Search around the desired line, then score endpoints, support, curvature and attachment."""
    h, w = probability.shape
    xy = points * np.array([w - 1, h - 1])
    radius = max(2, round(min(h, w) * 0.035))
    recovered, support = [], []
    for x, y in xy:
        ix, iy = round(x), round(y)
        ax, bx = max(0, ix - radius), min(w, ix + radius + 1)
        ay, by = max(0, iy - radius), min(h, iy + radius + 1)
        yy, xx = np.mgrid[ay:by, ax:bx]
        distance2 = (xx - x) ** 2 + (yy - y) ** 2
        win = probability[ay:by, ax:bx]
        # A confident ridge close to the requested point wins.
        strength = win * np.exp(-distance2 / (2 * radius**2))
        j, i = np.unravel_index(strength.argmax(), win.shape)
        recovered.append([int(xx[j, i]), int(yy[j, i])])
        support.append(bool(win[j, i] >= 0.5))
    path = np.array(recovered)
    offsets = np.linalg.norm(path[[0, -1]] - xy[[0, -1]], axis=1)
    endpoint = float(np.exp(-offsets.mean() / radius))
    continuity = float(np.mean(np.logical_and(support[:-1], support[1:])))

    # Compare directional changes on a coarser grid to avoid pixel quantization.
    def curvature(p):
        d = np.diff(p[np.r_[0:31:4, 31]], axis=0)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        return np.arccos(np.clip((d[:-1] * d[1:]).sum(1), -1, 1))

    curve_match = float(np.exp(-np.mean(np.abs(curvature(path) - curvature(xy)))))
    attachment = float(np.mean(np.array(support)[[0, -1]] * np.exp(-offsets / radius)))
    return (endpoint + continuity + curve_match + attachment) / 4 * float(np.mean(support))


class QualityFilter:
    def __init__(self, baseline, detector, weights, independent=False, classifierfree=False):
        if independent and classifierfree:
            raise ValueError("An independent classifier and a classifier-free filter are distinct variants")
        self.baseline = baseline
        self.detector = detector
        self.weights = weights
        self.independent = independent
        self.classifierfree = classifierfree
        self.banks = {}
        self.counts = {}

    def remember(self, feature, label):
        count = self.counts.get(label, 0)
        bank = self.banks.get(label)
        if bank is None:
            bank = feature.new_empty(128, feature.shape[1])
        elif count == len(bank):
            bank = torch.cat((bank, torch.empty_like(bank)))
        bank[count].copy_(feature[0])
        self.banks[label] = bank
        self.counts[label] = count + 1

    @torch.no_grad()
    def score(self, x, candidate, geo, label, *, raw):
        edge, centerline = self.detector(candidate)
        soft, mask = geo["soft"], geo["mask"]
        bg = 1 - region_l1(x, raw, 1 - soft).item()
        delta = (x - candidate).abs().mean(1, keepdim=True)
        if label == LOOSE:
            structural = wire_alignment(
                centerline[0, 0].cpu().numpy(), geo["points"][0].cpu().numpy()
            )
        elif label == NORMAL:
            contour_alignment = 1 - region_l1(edge, geo["contour"], mask).item()
            target_wire = geo["wire"]
            if target_wire.sum().item() > 0 and geo["points"].abs().sum().item() > 0:
                wire_score = wire_alignment(
                    centerline[0, 0].cpu().numpy(), geo["points"][0].cpu().numpy()
                )
            else:
                wire_score = 1 - region_l1(centerline, target_wire, mask).item()
            structural = 0.5 * (contour_alignment + wire_score)
        else:
            width = max(3, (x.shape[-1] // 32) | 1)
            band = F.max_pool2d(geo["contour"], width, stride=1, padding=width // 2)
            delta_local = delta * mask
            location = ((delta_local * band).sum() / delta_local.sum().clamp_min(1e-8)).item()
            contour_alignment = 1 - region_l1(edge, geo["contour"], mask).item()
            structural = (
                0.5 * (location + contour_alignment) if delta_local.max().item() > 1 / 255 else 0.0
            )
        if self.classifierfree:
            feature = F.normalize(
                F.adaptive_avg_pool2d(torch.cat((candidate, edge), 1), 8).flatten(1)
            )
            cls = None
        else:
            logits, feature = self.baseline(candidate)
            cls = logits.softmax(1)[0, label].item()
        feature = F.normalize(feature.detach().float(), dim=1).cpu()
        diversity = 1.0
        if label in self.banks:
            accepted = self.banks[label][: self.counts[label]]
            nearest = min(torch.linalg.vector_norm(block - feature, dim=1).min().item()
                          for block in accepted.split(1024))
            diversity = min(1.0, 0.5 * nearest)
        ring = ((soft > 0) & (soft < 1)).float()
        drift = candidate - x
        dx = F.pad(
            (drift[:, :, :, 1:] - drift[:, :, :, :-1]).abs().mean(1, keepdim=True), (0, 1, 0, 0)
        )
        dy = F.pad((drift[:, :, 1:] - drift[:, :, :-1]).abs().mean(1, keepdim=True), (0, 0, 0, 1))
        seam = ((dx + dy) * ring).sum() / ring.sum().clamp_min(1)

        artifact = float(seam)
        scores = {"cls": cls, "bg": bg, "str": structural, "div": diversity, "art": artifact}
        positive = [k for k in ("cls", "bg", "str", "div") if scores[k] is not None]
        scale = sum(self.weights[k] for k in ("cls", "bg", "str", "div")) / sum(
            self.weights[k] for k in positive
        )
        scores["quality"] = (
            scale * sum(self.weights[k] * scores[k] for k in positive)
            - self.weights["art"] * artifact
        )
        return scores, feature

    @staticmethod
    def reasons(scores, gates):
        failed = []
        cls = scores["cls"]
        if cls is not None and not gates["confidence"][0] <= cls <= gates["confidence"][1]:
            failed.append("confidence")
        for key, gate in (("bg", "background"), ("str", "structure"), ("div", "diversity")):
            if scores[key] < gates[gate]:
                failed.append(gate)
        if scores["quality"] <= gates["quality"]:
            failed.append("quality")
        return failed

