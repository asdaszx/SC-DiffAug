"""Explicit class budgets and validation-driven routing within each target class."""

import numpy as np

from . import CLASSES

ROUTES = {
    "normal_break": ("zc", "ps"),
    "normal_loose": ("zc", "zxst"),
    "missing_loose": ("zxqs", "zxst"),
    "normal_boundary": ("zc", "ps"),
    "broken_hard": ("ps", "ps"),
    # The paper groups both repairs under the defect-to-normal pathway.
    "broken_normal": ("ps", "zc"),
    "loose_normal": ("zxst", "zc"),
}


def class_budgets(rows, cfg):
    """Resolve accepted-sample counts before choosing any method or source image.

    Absolute counts override ratios for the corresponding class only. Ratios use
    original real training counts, never augmented counts or validation counts.
    """
    ratios = cfg.get("synthetic_ratios", {})
    overrides = cfg.get("synthetic_counts", {})
    if not isinstance(ratios, dict) or not isinstance(overrides, dict):
        raise ValueError("synthetic_ratios and synthetic_counts must be objects")
    unknown = (set(ratios) | set(overrides)) - {"zc", "ps", "zxst"}
    if unknown:
        raise ValueError(f"Unsupported augmentation target classes: {sorted(unknown)}")
    if not ratios and not overrides:
        raise ValueError("Specify synthetic_ratios or synthetic_counts per target class")
    counts = {label: sum(r["label"] == label for r in rows) for label in ("zc", "ps", "zxst")}
    budgets = {}
    for label, original in counts.items():
        ratio = ratios.get(label, 0.0)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not np.isfinite(ratio) or ratio < 0:
            raise ValueError(f"Invalid synthetic ratio for {label}")
        value = overrides.get(label, int(round(original * ratio)))
        if type(value) is not int or value < 0:
            raise ValueError(f"synthetic_counts.{label} must be a nonnegative integer")
        budgets[label] = value
    return budgets


def eligible_source(row, route, needs_geometry=True):
    source, target = ROUTES[route]
    if row["label"] != source:
        return False
    g = row.get("geometry", {})
    if target == "zc":
        # A damaged observed contour is never a substitute for the desired
        # repaired contour. An empty repair_wire is an explicit absence label.
        return bool(
            g.get("repair_roi")
            and g.get("repair_contours")
            and "repair_wire" in g
            and (route != "loose_normal" or g["repair_wire"])
        )
    if not needs_geometry:
        return True
    if not g.get("contours"):
        return False
    return bool(
        g.get("break_roi")
        if target == "ps"
        else (g.get("wire") or g.get("wire_guide") or g.get("wire_target"))
    )


def confusion(counts, threshold):
    a = np.asarray(counts, dtype=float)
    norm = a / np.maximum(a.sum(1, keepdims=True), 1)
    rivals = np.maximum(norm, norm.T) > threshold
    np.fill_diagonal(rivals, False)
    return norm, rivals


def plan(rows, norm, rivals, budget, rng, aware, floor, needs_geometry=True, allow_missing=False):
    """Allocate fixed class totals across eligible routes within that same class.

    Integer budgets are accepted only for legacy, five-path unit fixtures. The
    experiment runner always supplies the explicit class mapping.
    """
    pools, weights = {}, {}
    for name, (src, dst) in ROUTES.items():
        if isinstance(budget, dict) and not budget.get(dst, 0):
            continue
        if not isinstance(budget, dict) and dst == "zc":
            continue
        pool = [r for r in rows if eligible_source(r, name, needs_geometry)]
        if not pool:
            continue
        pools[name] = pool
        a, b = CLASSES.index(src), CLASSES.index(dst)
        if name == "broken_hard":
            signal = float(norm[b, rivals[b]].sum())
        else:
            signal = max(norm[a, b], norm[b, a]) if rivals[a, b] else 0.0
        weights[name] = floor + signal if aware else 1.0
    def allocate(keys, total):
        if not keys:
            return {}
        w = np.array([weights[k] for k in keys])
        base = int(total >= len(keys))
        shares = (total - base * len(keys)) * w / w.sum()
        counts = np.floor(shares).astype(int) + base
        rank = rng.permutation(len(keys))
        order = rank[np.argsort(-(shares - np.floor(shares))[rank], kind="stable")]
        counts[order[: total - int(counts.sum())]] += 1
        return dict(zip(keys, counts.tolist()))

    if not isinstance(budget, dict):
        if not pools:
            raise ValueError("No eligible training source for a requested generation path")
        return pools, allocate(list(pools), int(budget)), weights
    quotas = {}
    for target, total in budget.items():
        keys = [name for name in pools if ROUTES[name][1] == target]
        if total and not keys and not allow_missing:
            details = " (normal repair requires repair_roi, repair_contours and explicit repair_wire)" if target == "zc" else ""
            raise ValueError(f"No eligible training source for target {target}{details}")
        quotas.update(allocate(keys, total))
    return pools, quotas, weights

