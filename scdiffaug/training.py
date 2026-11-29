"""Fitting and inference for priors, baseline, conditional generator and final classifier."""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import CLASSES
from .data import epoch_batches, read_image
from .diffusion import Diffusion
from .geometry import geometry, observed_maps
from .metrics import metrics
from .models import Classifier, Denoiser, freeze, structural_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def batch_images(rows, size, device):
    return torch.stack([read_image(r, size) for r in rows]).to(device)


def batch_geo(items, device):
    return {k: torch.stack([g[k] for g in items]).to(device) for k in items[0]}


def _valid_annotation_path(value, minimum, *, polygon=False):
    """Check the observed annotation before sampling a training minibatch."""
    try:
        points = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < minimum
            or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any()):
        return False
    if polygon:
        # A local editing polygon / body contour must enclose nonzero area.
        area2 = np.dot(points[:, 0], np.roll(points[:, 1], -1)) - np.dot(
            points[:, 1], np.roll(points[:, 0], -1)
        )
        return abs(float(area2)) > 1e-8
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) > 1e-5


def _observed_geometry_issue(row):
    """Return one exclusion reason; synthesis target/repair guides do not count."""
    g = row.get("geometry")
    if not isinstance(g, dict):
        return "missing_geometry"
    contours = g.get("contours")
    if (not isinstance(contours, (list, tuple)) or not contours
            or not all(_valid_annotation_path(p, 3, polygon=True) for p in contours)):
        return "missing_or_invalid_contours"
    wire = g.get("wire")
    # [] is an explicit absence annotation, whereas a missing key is unknown.
    has_wire = isinstance(wire, (list, tuple)) and len(wire) > 0
    if wire is not None and not isinstance(wire, (list, tuple)):
        return "invalid_observed_wire"
    if has_wire and not _valid_annotation_path(wire, 2):
        return "invalid_observed_wire"
    if row["label"] == "ps":
        if not _valid_annotation_path(g.get("break_roi"), 3, polygon=True):
            return "missing_or_invalid_break_roi"
    elif row["label"] == "zxst":
        if not has_wire:
            return "missing_observed_wire"
        if g.get("wire_roi") and not _valid_annotation_path(g["wire_roi"], 3, polygon=True):
            return "invalid_wire_roi"
    elif row["label"] == "zc":
        if not isinstance(wire, (list, tuple)):
            return "missing_explicit_wire_annotation"
        roi = g.get("normal_roi") or g.get("break_roi") or g.get("wire_roi")
        if not _valid_annotation_path(roi, 3, polygon=True):
            return "missing_or_invalid_normal_roi"
    return None


def generator_training_rows(rows, targets, level):
    """Return eligible real training rows and per-class inclusion accounting.

    G0 can use every real target image. Local / structural variants use only
    images with the *observed* geometry required for their real-class objective;
    guide, target, or repair annotations never substitute for those observations.
    Every enabled target must retain at least one image, or fitting stops before
    loading a model. The summary is JSON/checkpoint-safe provenance metadata.
    """
    targets = set(targets)
    if not targets or targets - {"zc", "ps", "zxst"}:
        raise ValueError("Generator targets must be a nonempty subset of zc, ps, zxst")
    if level not in range(5):
        raise ValueError("Generator level must be one of 0, 1, 2, 3, 4")
    ordered = [name for name in CLASSES if name in targets]
    summary = {
        "policy": "all_real_target_images" if level == 0 else "annotated_observed_subset",
        "targets": ordered,
        "per_class": {name: {"available": 0, "selected": 0, "excluded": 0,
                             "exclusion_reasons": {}} for name in ordered},
    }
    selected = []
    for row in rows:
        if row["label"] not in targets:
            continue
        if row.get("split", "train") != "train" or row.get("origin", "real") not in {"real", "demo"}:
            raise ValueError("Generator fitting accepts original training images only")
        count = summary["per_class"][row["label"]]
        count["available"] += 1
        issue = None if level == 0 else _observed_geometry_issue(row)
        if issue is None:
            selected.append(row)
            count["selected"] += 1
        else:
            count["excluded"] += 1
            reasons = count["exclusion_reasons"]
            reasons[issue] = reasons.get(issue, 0) + 1
    summary["selected_total"] = len(selected)
    summary["excluded_total"] = sum(c["excluded"] for c in summary["per_class"].values())
    missing = [name for name, count in summary["per_class"].items() if not count["selected"]]
    if missing:
        counts = {name: summary["per_class"][name] for name in missing}
        raise ValueError(f"Generator has no eligible real training images for target classes {missing}: {counts}")
    return selected, summary


def fit_classifier(rows, base_count, cfg, device, seed, weighted=False):
    seed_all(seed)
    rng = np.random.default_rng(seed)
    model = Classifier(cfg["backbone"], cfg["imagenet_init"]).to(device)
    options = {"lr": cfg["classifier_lr"], "weight_decay": cfg["weight_decay"]}
    optimizer_name = cfg.get("classifier_optimizer", "sgd")
    if optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), **options)
    elif optimizer_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), momentum=cfg["momentum"], **options)
    else:
        raise ValueError(f"Unknown classifier optimizer: {optimizer_name}")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["classifier_epochs"])
    freq = np.bincount([r["_label"] for r in rows], minlength=len(CLASSES))
    weights = np.where(freq > 0, len(rows) / (len(CLASSES) * np.maximum(freq, 1)), 0)
    weights = torch.tensor(weights, device=device, dtype=torch.float)
    history = []
    for epoch in range(cfg["classifier_epochs"]):
        frozen = epoch < cfg["freeze_epochs"]
        model.train()
        model.encoder.requires_grad_(not frozen).train(not frozen)
        batch = cfg["batch_frozen"] if frozen else cfg["batch_unfrozen"]
        steps = cfg["classifier_steps_per_epoch"] or math.ceil(base_count / batch)
        losses = []
        for indices in epoch_batches(len(rows), batch, steps, rng):
            records = [rows[i] for i in indices]
            x = batch_images(records, cfg["image_size"], device)
            y = torch.tensor([r["_label"] for r in records], device=device)
            logits, _ = model(x)
            if weighted and cfg["b2_loss"] == "focal":
                ce = F.cross_entropy(logits, y, reduction="none")
                loss = (weights[y] * (1 - (-ce).exp()).pow(cfg["focal_gamma"]) * ce).mean()
            else:
                loss = F.cross_entropy(logits, y, weight=weights if weighted else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append(
            {
                "epoch": epoch + 1,
                "updates": steps,
                "frozen": frozen,
                "loss": float(np.mean(losses)),
                "lr": opt.param_groups[0]["lr"],
            }
        )
        schedule.step()
    return freeze(model), history


@torch.no_grad()
def evaluate(model, rows, cfg, device):
    predictions = []
    model.eval()
    batch = cfg["batch_unfrozen"]
    for start in range(0, len(rows), batch):
        chunk = rows[start : start + batch]
        logits, _ = model(batch_images(chunk, cfg["image_size"], device))
        for r, p in zip(chunk, logits.softmax(1).cpu().tolist()):
            predictions.append(
                {"id": r["id"], "group": r["group"], "label": r["label"], "probabilities": p}
            )
    scores = [r["probabilities"] for r in predictions]
    return metrics([r["_label"] for r in rows], scores), predictions


def balanced_bce(logits, target):
    positive = target.sum((2, 3), keepdim=True)
    pixels = target.shape[-2] * target.shape[-1]
    weight = torch.where(target > 0.5, (pixels - positive) / pixels, positive / pixels)
    weight = torch.where((positive == 0) | (positive == pixels), torch.ones_like(weight), weight)
    return (
        F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight
    ).sum() / weight.sum().clamp_min(1)


def fit_priors(rows, cfg, device, rng):
    model = structural_model(cfg).to(device)
    if cfg["prior_checkpoint"]:
        model.load_state_dict(
            torch.load(cfg["prior_checkpoint"], map_location=device, weights_only=True)
        )
        return freeze(model), []
    records = [r for r in rows if r.get("geometry", {}).get("contours") and "wire" in r["geometry"]]
    if not records:
        raise ValueError(
            "HED/wire fitting needs training contours and 'wire' ([] means known absent)"
        )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["prior_lr"])
    history = []
    size = cfg["image_size"]
    for _ in range(cfg["prior_steps"]):
        chosen = [records[i] for i in rng.integers(len(records), size=cfg["prior_batch"])]
        rgb = batch_images(chosen, size, device)
        edge_gt, wire_gt = [], []
        for row in chosen:
            contour, wire = observed_maps(row, size)
            edge = torch.maximum(contour, wire)
            if row.get("_edge_path"):
                with Image.open(row["_edge_path"]) as im:
                    e = (
                        im.convert("L")
                        .crop(row["_box"])
                        .resize((size, size), Image.Resampling.NEAREST)
                    )
                edge = torch.from_numpy((np.array(e) >= 128).astype(np.float32))[None]
            edge_gt.append(edge)
            wire_gt.append(wire)
        edges, wires = model.logits(rgb)
        e, k = torch.stack(edge_gt).to(device), torch.stack(wire_gt).to(device)
        loss = torch.stack(
            [balanced_bce(z, e) for z in edges] + [balanced_bce(z, k) for z in wires]
        ).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    return freeze(model), history


def fault_batch(rows, cfg, rng, device, level):
    indices = rng.integers(len(rows), size=cfg["generator_batch"])
    chosen = [rows[i] for i in indices]
    geo = [geometry(r, r["label"], "observed", cfg, rng, generic=level == 0) for r in chosen]
    x = batch_images(chosen, cfg["image_size"], device)
    y = torch.tensor([r["_label"] for r in chosen], device=device)
    return x, y, batch_geo(geo, device)


def generator_batches(rows, cfg, rng, device, level):
    """Draw same-target batches for the feature loss, preserving class sampling frequencies."""
    pools = {}
    if level >= 3 and cfg["loss_weights"]["div"] > 0:
        for row in rows:
            pools.setdefault(row["label"], []).append(row)
    while True:
        pool = pools[rows[rng.integers(len(rows))]["label"]] if pools else rows
        yield fault_batch(pool, cfg, rng, device, level)


def fit_generator(rows, baseline, detector, rivals, level, cfg, device, rng):
    if cfg.get("generator_backend") == "sd15_controlnet":
        from .sd_backend import fit_sd_generator
        return fit_sd_generator(rows, baseline, detector, rivals, level, cfg, device, rng)
    if cfg.get("generator_backend", "pixel_unet") != "pixel_unet":
        raise ValueError("generator_backend must be sd15_controlnet or pixel_unet")
    target_labels = {k for k, v in cfg.get("synthetic_ratios", {"ps": 1, "zxst": 1}).items() if v > 0}
    target_labels.update(k for k, v in cfg.get("synthetic_counts", {}).items() if v > 0)
    faults, training_rows = generator_training_rows(rows, target_labels, level)
    model = Denoiser(cfg["unet_width"]).to(device)
    diffusion = Diffusion(cfg, device)
    rival_mask = torch.tensor(rivals, dtype=torch.bool, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["generator_lr"])
    history = []
    batches = generator_batches(faults, cfg, rng, device, level)
    for step in range(cfg["generator_steps"]):
        x, labels, geo = next(batches)
        loss, terms = diffusion.objective(
            model, x, labels, geo, baseline, detector, rival_mask, level, cfg
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite generator loss at step {step + 1}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        record = {"step": step + 1, "total": float(loss.detach()), **terms}
        if step == 0:
            record["training_rows"] = training_rows
        history.append(record)
    return freeze(model), diffusion, history

