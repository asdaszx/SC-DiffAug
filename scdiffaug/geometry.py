"""Pixel-space defect masks and target geometry from crop-relative polylines."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def _xy(points, size, minimum=2):
    p = np.asarray(points, dtype=np.float32)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) < minimum
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Expected crop-relative (x, y) coordinates in [0,1]")
    return p * (size - 1)


def resample(points, count, closed=False):
    p = np.asarray(points, dtype=np.float32)
    if closed:
        p = np.vstack([p, p[0]])
    offsets = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if offsets[-1] < 1e-5:
        raise ValueError("A polyline must have positive length")
    t = np.linspace(0, offsets[-1], count, endpoint=not closed)
    return np.column_stack([np.interp(t, offsets, col) for col in p.T]).astype(np.float32)


def raster(paths, size, *, closed=False, fill=False, width=1):
    canvas = Image.new("L", (size, size))
    draw = ImageDraw.Draw(canvas)
    for p in paths:
        xy = [tuple(map(float, pt)) for pt in p]
        if len(xy) < 2:
            continue
        if fill:
            draw.polygon(xy, fill=255)
        else:
            draw.line(xy + xy[: int(closed)], fill=255, width=width, joint="curve")
    return torch.from_numpy(np.array(canvas)).float().unsqueeze(0) / 255


def soften(mask, radius, sigma):
    x = mask.unsqueeze(0)
    if radius:
        k = torch.arange(-radius, radius + 1, dtype=x.dtype)
        disk = (k[:, None].square() + k[None, :].square() <= radius**2).float()
        x = (F.conv2d(x, disk[None, None], padding=radius) > 0).float()
    if sigma:
        n = math.ceil(3 * sigma)
        k = torch.arange(-n, n + 1, dtype=x.dtype)
        k = torch.exp(-0.5 * (k / sigma).square())
        k = k / k.sum()
        x = F.conv2d(F.pad(x, (n, n, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, n, n), mode="replicate"), k.view(1, 1, -1, 1))
    return x[0].clamp(0, 1)


def annotations(row, size):
    g = row.get("geometry", {})
    contours = [_xy(p, size, 3) for p in g.get("contours", [])]
    wire = _xy(g["wire"], size) if g.get("wire") else None
    return contours, wire


def observed_maps(row, size):
    contours, wire = annotations(row, size)
    contour = raster(contours, size, closed=True, width=max(1, round(size / 160)))
    centerline = raster([] if wire is None else [wire], size, width=max(1, round(size / 180)))
    return contour, centerline


def _notch(contours, roi, amount, size):
    center = roi.mean(0)
    scale = np.maximum(np.ptp(roi, axis=0) / 2, 1)
    target = []
    for loop in contours:
        p = resample(loop, max(64, size), closed=True)
        dist = np.linalg.norm((p - center) / scale, axis=1)
        influence = np.maximum(1 - dist, 0)[:, None]
        inward = loop.mean(0) - p
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1)
        target.append(np.clip(p + amount * size * influence * inward, 0, size - 1))
    return target


def _bend(wire, amount, size):
    p = resample(wire, 40)
    axis = p[-1] - p[0]
    normal = np.array([-axis[1], axis[0]]) / max(np.linalg.norm(axis), 1)
    envelope = np.sin(np.linspace(0, np.pi, len(p)))[:, None] ** 2
    return np.clip(p + envelope * normal * amount * size, 0, size - 1)


def geometry(row, target, route, cfg, rng, *, generic=False):
    size = cfg["image_size"]
    blank = torch.zeros(1, size, size)
    points = np.zeros((32, 2), dtype=np.float32)
    g = row.get("geometry", {})
    if generic:
        lo = rng.uniform(0.08, 0.55, size=2)
        hi = lo + rng.uniform(0.20, 0.41, size=2)
        rect = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]) * (size - 1)
        mask, contour, wire = raster([rect], size, fill=True), blank, blank
    else:
        loops, observed = annotations(row, size)
        if not loops:
            raise ValueError(f"{row['id']}: missing annotated body contour")
        if target == "zc":
            if route == "observed":
                # Learning normal inpainting uses a real normal target. It does
                # not infer a healthy contour from a broken training image.
                if row["label"] != "zc":
                    raise ValueError(f"{row['id']}: normal training requires a real normal crop")
                roi = g.get("normal_roi") or g.get("break_roi") or g.get("wire_roi")
                roi = _xy(roi, size, 3)
                curve = observed
            elif route in {"broken_normal", "loose_normal"}:
                if not g.get("repair_contours") or "repair_wire" not in g:
                    raise ValueError(f"{row['id']}: repair needs repair_contours and explicit repair_wire")
                roi = _xy(g.get("repair_roi"), size, 3)
                loops = [_xy(p, size, 3) for p in g["repair_contours"]]
                curve = _xy(g["repair_wire"], size) if g["repair_wire"] else None
                if route == "loose_normal" and curve is None:
                    raise ValueError(f"{row['id']}: loose_normal needs an annotated healthy repair_wire")
            else:
                raise ValueError(f"Unknown normal-target route: {route}")
            mask = raster([roi], size, fill=True)
            wire = raster([] if curve is None else [curve], size, width=max(1, round(size / 180)))
            if curve is not None:
                points = resample(curve, 32) / (size - 1)
        elif target == "ps":
            roi = _xy(g.get("break_roi"), size, 3)
            mask = raster([roi], size, fill=True)
            if route != "observed":
                if g.get("break_target") and route != "normal_boundary":
                    loops = [_xy(p, size, 3) for p in g["break_target"]]
                else:
                    depth = (
                        rng.uniform(0.018, 0.040)
                        if route == "normal_boundary"
                        else rng.uniform(0.07, 0.16)
                    )
                    loops = _notch(loops, roi, depth, size)
            wire = blank
        elif target == "zxst":
            if route == "observed":
                if observed is None:
                    raise ValueError(f"{row['id']}: a loose training crop needs its observed wire")
                curve = observed
            elif g.get("wire_target"):
                curve = _xy(g["wire_target"], size)
            else:
                guide = observed if observed is not None else _xy(g.get("wire_guide"), size)
                curve = _bend(guide, rng.choice([-1, 1]) * rng.uniform(0.08, 0.18), size)
            paths = [curve] if observed is None else [observed, curve]
            mask = raster(paths, size, width=max(3, round(size * 0.13)))
            if g.get("wire_roi"):
                mask = torch.maximum(mask, raster([_xy(g["wire_roi"], size, 3)], size, fill=True))
            wire = raster([curve], size, width=max(1, round(size / 180)))
            points = resample(curve, 32) / (size - 1)
        else:
            raise ValueError(f"Unsupported generation target: {target}")
        contour = raster(loops, size, closed=True, width=max(1, round(size / 160)))
    if mask.sum() == 0 or mask.min() == 1:
        raise ValueError(f"{row['id']}: expected a nonempty local editing region")
    return {
        "mask": mask,
        "soft": soften(mask, cfg["mask_radius"], cfg["mask_sigma"]),
        "contour": contour,
        "wire": wire,
        "points": torch.as_tensor(points).float(),
    }

