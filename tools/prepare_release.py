"""Package validated numerical evidence without private images, weights, or raw IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._reporting import EvidenceError, identity_fingerprint, load_predictions, read_json
from tools.export_results import validate_run

TABLES = ("per_seed_metrics.csv", "aggregate_metrics.csv", "paired_comparisons.csv", "class_counts.csv")


def scrub_config(value, key=""):
    if re.search(r"token|password|secret|credential|api_key|access_key", key, re.I):
        return "<omitted>"
    if isinstance(value, dict):
        return {k: scrub_config(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_config(v, key) for v in value]
    if isinstance(value, str) and (value.startswith(("/", "\\\\", "~")) or re.match(r"^[A-Za-z]:[\\/]", value)
                                   or re.search(r"checkpoint|manifest|cache_dir|file_path", key, re.I)):
        return "<external-path-omitted>"
    return value


def prepare(run, report_dir, out, demo=False):
    run, report_dir, out = Path(run), Path(report_dir), Path(out)
    report = read_json(report_dir / "results.json")
    if report.get("artifact_type") != "validated_prediction_report" or not report.get("requested_scope_complete"):
        raise EvidenceError("Export and validate the results before preparing a release")
    mode = "demo_smoke_artifacts" if demo else "reported_real_test_artifacts"
    if report.get("mode") != mode:
        raise EvidenceError("Explicit release mode disagrees with report mode")
    checked = validate_run(run, report["seeds"], report["methods"], demo=demo,
                           expected_fingerprint=report["evaluation_identity_sha256"])
    if checked["input_artifact_sha256"] != report.get("input_artifact_sha256"):
        raise EvidenceError("Input artifacts changed after result export")
    id_map = {key[0]: f"sample_{i:08d}" for i, key in enumerate(checked["keys"])}
    group_map = {group: f"group_{i:06d}" for i, group in enumerate(sorted(set(checked["groups"])))}
    payloads = {}
    encode = lambda x: (json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    spec = checked["spec"]
    payloads["run/run.json"] = encode({
        "config": scrub_config(spec["config"]), "seeds": report["seeds"], "methods": report["methods"],
        "demo": demo, "device": spec.get("device"), "python": spec.get("python"),
        "torch": spec.get("torch"), "torchvision": spec.get("torchvision"),
        "release_identity_remapped": True,
    })
    keep_summary = {"method", "seed", "partition", "requested_additions", "budget_met", "accepted",
                    "original_counts", "augmented_counts", "validation_counts", "test_counts",
                    "classifier_updates", "mAP", "macro_F1"}
    remapped_keys = [(id_map[rid], label, group_map[group]) for rid, label, group in checked["keys"]]
    for seed in report["seeds"]:
        for method in report["methods"]:
            relative = f"seed-{seed}/{method}"
            folder = run / relative
            summary = read_json(folder / "summary.json")
            payloads[f"run/{relative}/summary.json"] = encode({k: summary[k] for k in keep_summary if k in summary})
            payloads[f"run/{relative}/metrics.json"] = encode({
                "partition": summary["partition"], "metrics": checked["records"][seed][method]["report"]
            })
            keys, _, probabilities = load_predictions(folder / "predictions.json")
            payloads[f"run/{relative}/predictions.json"] = encode([
                {"id": id_map[rid], "group": group_map[group], "label": label, "probabilities": prob.tolist()}
                for (rid, label, group), prob in zip(keys, probabilities)
            ])
    public_report = json.loads(json.dumps(report))
    public_report["evaluation_identity_sha256"] = identity_fingerprint(remapped_keys)
    public_report["input_artifact_sha256"] = {
        name.removeprefix("run/"): hashlib.sha256(content).hexdigest()
        for name, content in payloads.items() if name.startswith("run/")
    }
    public_report["locked_manifest"] = None
    public_report["release_sanitization"] = "Sample/group IDs replaced consistently; original identity mapping, images, paths and weights excluded. Statistics are unchanged."
    payloads["reports/results.json"] = encode(public_report)
    for name in TABLES:
        path = report_dir / name
        if not path.is_file():
            raise EvidenceError(f"Missing exported table: {name}")
        payloads[f"reports/{name}"] = path.read_bytes()
    payloads["README.txt"] = (
        "SC-DiffAug evaluation export\n\n"
        f"Mode: {mode}\n"
        "The export contains numerical predictions and aggregated tables with anonymized sample and group IDs.\n"
        "To recompute metrics, extract the package and use tools/export_results.py from the matching source release with --run <extracted>/run and the seeds/methods/reference in reports/results.json.\n"
    ).encode("utf-8")
    package = {"schema_version": 1, "artifact_type": "numerical_evidence_package", "mode": mode,
               "paper_complete": False, "experimental_claims_verified": False,
               "evaluation_identity_sha256": identity_fingerprint(remapped_keys),
               "files": {name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()}}
    payloads["EVIDENCE_PACKAGE.json"] = encode(package)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(payloads.items()):
            archive.writestr(name, content)
    return package


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True, help="Directory produced by export_results.py")
    p.add_argument("--out", type=Path, required=True, help="New ZIP filename")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    try:
        result = prepare(args.run, args.report, args.out, args.demo)
    except (EvidenceError, OSError, ValueError, KeyError) as exc:
        p.exit(2, f"ERROR: {exc}\n")
    print(f"Packaged {len(result['files'])} numerical evidence files: {args.out}")


if __name__ == "__main__":
    main()
