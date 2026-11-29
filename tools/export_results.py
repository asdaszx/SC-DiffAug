"""Compute per-class, across-seed and paired statistics from saved test predictions."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scdiffaug.metrics import flat_metrics, group_statistics, mean_seed_statistics, metrics
from tools._reporting import (CLASSES, EvidenceError, count_map, finite_number, identity_fingerprint,
                              load_predictions, manifest_status, read_json, sha256_file, write_json)


def _require_numeric_equal(actual, expected, name):
    if expected is None:
        if actual is not None:
            raise EvidenceError(f"{name}: stored value differs from recomputed undefined value")
    elif not finite_number(actual) or not np.isclose(actual, expected, atol=1e-9, rtol=1e-8):
        raise EvidenceError(f"{name}: stored value {actual!r} differs from prediction-derived {expected!r}")


def validate_run(run, seeds, methods=None, *, demo=False, expected_fingerprint=None, manifest=None):
    """Require all requested seeds; never silently drop an unsuccessful method or run."""
    run = Path(run)
    spec = read_json(run / "run.json")
    if not isinstance(spec, dict) or not isinstance(spec.get("config"), dict):
        raise EvidenceError("run.json must contain the effective config")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise EvidenceError("Give the complete, unique, nonnegative seed list explicitly")
    recorded = spec.get("seeds")
    if (not isinstance(recorded, list) or any(type(s) is not int or s < 0 for s in recorded) or len(recorded) != len(set(recorded))
            or set(recorded) != set(seeds)):
        raise EvidenceError("Requested seeds must equal the complete seed set recorded in run.json")
    if type(spec.get("demo")) is not bool or spec["demo"] != demo:
        raise EvidenceError("Run mode mismatch: demo artifacts require --demo; real export requires demo=false")
    available = spec.get("methods")
    if not isinstance(available, list) or not available or len(set(available)) != len(available):
        raise EvidenceError("run.json must contain unique method identifiers")
    methods = list(available if methods is None else methods)
    if not methods or len(set(methods)) != len(methods):
        raise EvidenceError("Choose unique methods")
    if any(not isinstance(m, str) or not re.fullmatch(r"[A-Za-z0-9_+\-]+", m) for m in methods):
        raise EvidenceError("Invalid method identifier")
    if not set(methods) <= set(available):
        raise EvidenceError("Requested methods are absent from run.json")
    partition = "demo_validation" if demo else "real_test"
    records, hashes, common_keys, original_counts = {}, {}, None, None
    hashes["run.json"] = sha256_file(run / "run.json")
    augmented_budgets, update_counts = {}, set()
    for seed in seeds:
        records[seed] = {}
        for method in methods:
            base = run / f"seed-{seed}" / method
            summary, saved = read_json(base / "summary.json"), read_json(base / "metrics.json")
            keys, y, prob = load_predictions(base / "predictions.json")
            for name in ("summary.json", "metrics.json", "predictions.json"):
                hashes[(base / name).relative_to(run).as_posix()] = sha256_file(base / name)
            if summary.get("seed") != seed or summary.get("method") != method:
                raise EvidenceError(f"{base}: summary seed/method mismatch")
            if summary.get("partition") != partition or saved.get("partition") != partition:
                raise EvidenceError(f"{base}: expected partition={partition}")
            requested, accepted = summary.get("requested_additions"), summary.get("accepted")
            if (type(requested) is not int or requested < 0 or type(accepted) is not int
                    or accepted != requested or summary.get("budget_met") is not True):
                raise EvidenceError(f"{base}: augmentation budget was not met")
            original = count_map(summary.get("original_counts"), "original_counts")
            augmented = count_map(summary.get("augmented_counts"), "augmented_counts")
            count_map(summary.get("validation_counts"), "validation_counts")
            count_map(summary.get("test_counts"), "test_counts")
            delta = tuple(augmented[c] - original[c] for c in CLASSES)
            if min(delta) < 0 or sum(delta) != accepted:
                raise EvidenceError(f"{base}: class-count increments disagree with accepted budget")
            if original_counts is None:
                original_counts = original
            elif original != original_counts:
                raise EvidenceError(f"{base}: original training class counts changed across methods/seeds")
            if requested:
                augmented_budgets[f"{seed}/{method}"] = delta
            updates = summary.get("classifier_updates")
            if type(updates) is not int or updates < 1:
                raise EvidenceError(f"{base}: missing valid classifier update count")
            update_counts.add(updates)
            if common_keys is None:
                common_keys = keys
            elif common_keys != keys:
                raise EvidenceError(f"{base}: test identity/label/group fingerprint differs across seeds/methods")
            report = metrics(y, prob, curves=False)
            if not demo and report["mAP"] is None:
                raise EvidenceError(f"{base}: real five-class report requires test examples of every class")
            counts = count_map(summary.get("validation_counts" if demo else "test_counts"), "evaluation_counts")
            if any(counts[c] != report["per_class"][c]["count"] for c in CLASSES):
                raise EvidenceError(f"{base}: evaluation counts disagree with predictions")
            stored = saved.get("metrics", {})
            if stored.get("classes") != list(CLASSES) or stored.get("counts") != report["counts"]:
                raise EvidenceError(f"{base}: class order or confusion matrix differs from predictions")
            if any(stored.get("per_class", {}).get(c, {}).get("count") != report["per_class"][c]["count"] for c in CLASSES):
                raise EvidenceError(f"{base}: stored per-class counts differ from predictions")
            for key, expected in flat_metrics(report).items():
                if "." in key:
                    cls, metric = key.split(".")
                    value = stored.get("per_class", {}).get(cls, {}).get(metric)
                else:
                    value = stored.get(key)
                _require_numeric_equal(value, expected, f"{base}/{key}")
            for key in ("mAP", "macro_F1"):
                _require_numeric_equal(summary.get(key), report[key], f"{base}/summary/{key}")
            records[seed][method] = {"report": report, "probabilities": prob, "summary": summary}
    if len(set(augmented_budgets.values())) > 1:
        raise EvidenceError("Augmented methods/seeds have unequal accepted counts per target class")
    if len(update_counts) != 1:
        raise EvidenceError("Classifier update counts differ across requested comparisons")
    fingerprint = identity_fingerprint(common_keys)
    if expected_fingerprint and fingerprint != expected_fingerprint:
        raise EvidenceError("Evaluation fingerprint does not match --expected-test-fingerprint")
    manifest_info = None
    if manifest:
        manifest_info = manifest_status(manifest, demo=demo)
        if manifest_info["evaluation_identity_sha256"] != fingerprint:
            raise EvidenceError("Evaluation identities/labels/groups differ from the supplied locked manifest")
    group_count = len({k[2] for k in common_keys})
    if not demo and (len(seeds) < 2 or group_count < 2):
        raise EvidenceError("Real across-seed/group inference needs at least two seeds and two held-out groups")
    return {
        "run": run, "spec": spec, "seeds": list(seeds), "methods": methods, "records": records,
        "keys": common_keys, "y": np.array([CLASSES.index(k[1]) for k in common_keys]),
        "groups": np.array([k[2] for k in common_keys]), "fingerprint": fingerprint,
        "input_artifact_sha256": hashes, "manifest": manifest_info,
    }


def _holm(values):
    ordered = sorted(values, key=values.get)
    adjusted, previous = {}, 0.0
    for position, key in enumerate(ordered):
        previous = max(previous, (len(ordered) - position) * values[key])
        adjusted[key] = min(1.0, previous)
    return adjusted


def build_report(checked, reference, draws=1000, stats_seed=2026, demo=False):
    methods, seeds = checked["methods"], checked["seeds"]
    if reference not in methods:
        raise EvidenceError("Reference method must be among the validated methods")
    if draws < 0 or (not demo and draws < 1):
        raise EvidenceError("Real results require a positive bootstrap draw count")
    y, groups, records = checked["y"], checked["groups"], checked["records"]
    per_seed, aggregate, paired = {}, {}, {}
    for mi, method in enumerate(methods):
        per_seed[method] = {}
        stack = np.stack([records[s][method]["probabilities"] for s in seeds])
        for si, seed in enumerate(seeds):
            flat = flat_metrics(records[seed][method]["report"])
            uncertainty = group_statistics(y, stack[si], groups, draws, stats_seed + si)
            per_seed[method][str(seed)] = {"metrics": flat, "group_bootstrap": uncertainty}
        flat_rows = [per_seed[method][str(s)]["metrics"] for s in seeds]
        means = {}
        for key in flat_rows[0]:
            values = [r[key] for r in flat_rows]
            defined = all(v is not None for v in values)
            means[key] = {
                "mean": float(np.mean(values)) if defined else None,
                "sd": float(np.std(values, ddof=1)) if defined and len(values) > 1 else None,
                "seeds": len(seeds),
            }
        aggregate[method] = {"metrics": means, "group_bootstrap": mean_seed_statistics(
            y, stack, groups, draws, stats_seed
        )}
        if method != reference:
            comparison = {"reference": reference, "per_seed": {}}
            ref_stack = np.stack([records[s][reference]["probabilities"] for s in seeds])
            for si, seed in enumerate(seeds):
                comparison["per_seed"][str(seed)] = group_statistics(
                    y, stack[si], groups, draws, stats_seed + si, ref_stack[si]
                )
            comparison["across_seeds"] = mean_seed_statistics(
                y, stack, groups, draws, stats_seed, ref_stack
            )
            paired[method] = comparison
    family = {(method, key): p for method, comparison in paired.items()
              for key, p in comparison["across_seeds"].get("paired_bootstrap_p", {}).items()}
    adjusted = _holm(family)
    for method, comparison in paired.items():
        comparison["across_seeds"]["holm_p_across_reported_comparisons_and_metrics"] = {
            key: value for (m, key), value in adjusted.items() if m == method
        }
    return {
        "schema_version": 2, "artifact_type": "validated_prediction_report",
        "mode": "demo_smoke_artifacts" if demo else "reported_real_test_artifacts",
        "requested_scope_complete": True, "paper_complete": False, "experimental_claims_verified": False,
        "verification_scope": "Evaluation identity matching, file consistency and statistics from saved predictions.",
        "seeds": seeds, "methods": methods, "reference": reference,
        "omitted_run_methods": [m for m in checked["spec"]["methods"] if m not in methods],
        "classes": list(CLASSES), "metric_unit": "proportion in JSON; percentage/percentage-point columns in CSV",
        "test_samples": len(y), "test_groups": len(np.unique(groups)),
        "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "evaluation_identity_sha256": checked["fingerprint"],
        "fingerprint_scope": "sorted sample ID, label, and acquisition group; not image content",
        "input_artifact_sha256": checked["input_artifact_sha256"], "locked_manifest": checked["manifest"],
        "inference": {"draws": draws, "random_seed": stats_seed,
            "ci": "95% percentile bootstrap of whole held-out groups, synchronized across fitted seeds",
            "across_seed_estimand": "mean of per-seed metrics; seed variability separately reported as sample SD",
            "p": "two-sided, null-centered paired group bootstrap with +1 correction on valid draws",
            "multiplicity": "Holm across all reported across-seed method-versus-reference metrics; per-seed p values are unadjusted"},
        "per_seed": per_seed, "aggregate": aggregate, "paired_comparisons": paired,
    }


def _csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_report(report, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "results.json", report)
    pct = lambda x: None if x is None else 100 * x
    rows = []
    for method, seeds in report["per_seed"].items():
        for seed, info in seeds.items():
            for metric, value in info["metrics"].items():
                interval = info["group_bootstrap"]["intervals"].get(metric, {})
                lo, hi = interval.get("ci95", [None, None])
                rows.append([method, seed, metric, pct(value), pct(lo), pct(hi), interval.get("valid_draws", 0)])
    _csv(out / "per_seed_metrics.csv", ["method", "seed", "metric", "value_pct", "ci95_low_pct", "ci95_high_pct", "valid_draws"], rows)
    rows = []
    for method, info in report["aggregate"].items():
        for metric, value in info["metrics"].items():
            interval = info["group_bootstrap"]["intervals"].get(metric, {})
            lo, hi = interval.get("ci95", [None, None])
            rows.append([method, metric, pct(value["mean"]), pct(value["sd"]), pct(lo), pct(hi), value["seeds"], interval.get("valid_draws", 0)])
    _csv(out / "aggregate_metrics.csv", ["method", "metric", "mean_pct", "sd_pct", "ci95_low_pct", "ci95_high_pct", "seed_count", "valid_draws"], rows)
    rows = []
    for method, comparison in report["paired_comparisons"].items():
        for scope, info in [("across_seeds", comparison["across_seeds"]), *comparison["per_seed"].items()]:
            for metric, value in info.get("delta_A_minus_B", {}).items():
                interval = info["intervals"].get(metric, {})
                lo, hi = interval.get("ci95", [None, None])
                rows.append([method, comparison["reference"], scope, metric, pct(value), pct(lo), pct(hi),
                             info["paired_bootstrap_p"].get(metric), info.get("holm_p_across_reported_comparisons_and_metrics", {}).get(metric), interval.get("valid_draws", 0)])
    _csv(out / "paired_comparisons.csv", ["method_A", "reference_B", "scope", "metric", "difference_pp", "ci95_low_pp", "ci95_high_pp", "p_raw", "p_holm_across_seed_family", "valid_draws"], rows)
    _csv(out / "class_counts.csv", ["class", "test_count"], report["class_counts"].items())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True, help="Complete intended seed set, never a successful subset")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--reference", required=True)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--stats-seed", type=int, default=2026)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--expected-test-fingerprint")
    p.add_argument("--demo", action="store_true", help="Export validation predictions from a demo run")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    args = p.parse_args()
    try:
        checked = validate_run(args.run, args.seeds, args.methods, demo=args.demo,
                               expected_fingerprint=args.expected_test_fingerprint, manifest=args.manifest)
        report = build_report(checked, args.reference, args.draws, args.stats_seed, args.demo)
        write_report(report, args.out)
    except (EvidenceError, OSError, KeyError, TypeError) as exc:
        p.exit(2, f"ERROR: {exc}\nNo complete report was produced.\n")
    print(f"Saved evaluation tables to {args.out}.")


if __name__ == "__main__":
    main()
