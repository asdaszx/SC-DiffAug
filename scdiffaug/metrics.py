"""One-vs-rest AP at distinct score thresholds, grouped intervals and paired tests."""

import numpy as np

from . import CLASSES


def metrics(y, scores, *, curves=True):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if scores.shape != (len(y), len(CLASSES)) or not len(y) or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty N by 5 finite score matrix")
    pred = scores.argmax(1)
    counts = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(counts, (y, pred), 1)
    report = {}
    for i, name in enumerate(CLASSES):
        truth = y == i
        n, tp, predicted = int(truth.sum()), int(counts[i, i]), int(counts[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / n if n else None
        f1 = 2 * tp / (n + predicted) if n else None
        order = np.argsort(-scores[:, i], kind="stable")
        sorted_scores = scores[order, i]
        ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(y) - 1]
        cumulative = np.cumsum(truth[order])[ends]
        p = cumulative / (ends + 1)
        r = cumulative / n if n else np.zeros_like(p)
        ap = float(np.sum(np.diff(np.r_[0, r]) * p)) if n else None
        report[name] = {"count": n, "ap": ap, "precision": precision, "recall": recall, "f1": f1}
        if curves:
            report[name]["pr"] = (
                {
                    "threshold": sorted_scores[ends].tolist(),
                    "precision": p.tolist(),
                    "recall": r.tolist(),
                }
                if n
                else None
            )
    full = all(c["count"] for c in report.values())
    return {
        "classes": list(CLASSES),
        "counts": counts.tolist(),
        "per_class": report,
        "mAP": float(np.mean([c["ap"] for c in report.values()])) if full else None,
        "macro_F1": float(np.mean([c["f1"] for c in report.values()])) if full else None,
        "accuracy": float((y == pred).mean()),
    }


def flat_metrics(result):
    overall = {k: result[k] for k in ("mAP", "macro_F1", "accuracy")}
    for name, c in result["per_class"].items():
        overall.update({f"{name}.{k}": c[k] for k in ("ap", "precision", "recall", "f1")})
    return overall


def mean_seed_statistics(y, probabilities, groups, draws, seed, other=None):
    """Whole-group bootstrap of the mean per-seed metric, not ensemble predictions.

    The sampled groups and permutation swaps are synchronized across all seeds and
    both methods. Seed SD is reported separately; the CI conditions on fitted seeds.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    probabilities = np.asarray(probabilities)
    if other is not None:
        other = np.asarray(other)
    names = np.unique(groups)
    if draws <= 0 or len(names) < 2:
        return {"groups": len(names), "draws": 0, "intervals": {}}
    blocks = [np.flatnonzero(groups == name) for name in names]
    rng = np.random.default_rng(seed)

    def values(idx, models):
        all_values = [flat_metrics(metrics(y[idx], p[idx], curves=False)) for p in models]
        if len(all_values) == 1:
            return all_values[0]
        return {k: (float(np.mean([v[k] for v in all_values])) if all(v[k] is not None for v in all_values)
                    else None) for k in all_values[0]}

    samples = {}
    for _ in range(draws):
        idx = np.concatenate([blocks[i] for i in rng.integers(len(names), size=len(names))])
        left = values(idx, probabilities)
        right = values(idx, other) if other is not None else {}
        for key, value in left.items():
            if value is not None and (other is None or right[key] is not None):
                samples.setdefault(key, []).append(value - right.get(key, 0))
    out = {"groups": len(names), "draws": draws, "intervals": {
        key: {"ci95": np.quantile(v, [0.025, 0.975]).tolist(), "valid_draws": len(v)}
        for key, v in samples.items()
    }}
    if other is not None:
        idx = np.arange(len(y))
        left, right = values(idx, probabilities), values(idx, other)
        delta = {k: v - right[k] for k, v in left.items() if v is not None and right[k] is not None}
        # Shift the paired bootstrap distribution to the null of zero difference.
        p_boot = {}
        for key, observed in delta.items():
            sampled = np.asarray(samples.get(key, []))
            if sampled.size:
                centered = sampled - observed
                hits = np.count_nonzero(np.abs(centered) >= abs(observed) - 1e-12)
                p_boot[key] = (int(hits) + 1) / (len(sampled) + 1)
        out["paired_bootstrap_p"] = p_boot
        # Keep the optional group-swap diagnostic in the JSON output.
        extreme = {k: 0 for k in delta}
        for _ in range(draws):
            selected = names[rng.integers(2, size=len(names)).astype(bool)]
            swap = np.isin(groups, selected)[None, :, None]
            a = values(idx, np.where(swap, other, probabilities))
            b = values(idx, np.where(swap, probabilities, other))
            for key in delta:
                extreme[key] += abs(a[key] - b[key]) >= abs(delta[key]) - 1e-12
        out["delta_A_minus_B"] = delta
        out["paired_permutation_p"] = {k: (int(v) + 1) / (draws + 1) for k, v in extreme.items()}
    return out


def group_statistics(y, probs, groups, draws, seed, other=None):
    """Whole-group resampling for a single fitted seed."""
    comparison = None if other is None else np.asarray(other)[None]
    return mean_seed_statistics(y, np.asarray(probs)[None], groups, draws, seed, comparison)
