"""Check the experiment configuration, split and saved outputs before analysis."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._reporting import (CLASSES, EvidenceError, finite_number, manifest_status,
                              read_json, sha256_file, write_json)
from tools.export_results import validate_run


def merged_config(base, changes, prefix=""):
    result = json.loads(json.dumps(base))
    for key, value in changes.items():
        if key not in base:
            raise EvidenceError(f"Unknown configuration key: {prefix}{key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise EvidenceError(f"{prefix}{key} must be an object")
            # Class-to-count/ratio mappings intentionally allow recognized new entries.
            if key in {"synthetic_ratios", "synthetic_counts", "prompt_map"}:
                if set(value) - set(CLASSES):
                    raise EvidenceError(f"{prefix}{key} contains unknown classes")
                result[key] = {**base[key], **value}
            else:
                result[key] = merged_config(base[key], value, f"{prefix}{key}.")
        else:
            result[key] = value
    return result


def config_checks(cfg, demo=False):
    issues = []
    def require(condition, message):
        if not condition:
            issues.append(message)
    for key in ("image_size", "classifier_epochs", "generator_steps", "sampling_steps", "diffusion_steps",
                "batch_frozen", "batch_unfrozen", "generator_batch", "candidate_multiplier"):
        require(type(cfg.get(key)) is int and cfg[key] > 0, f"{key} must be a positive integer")
    if type(cfg.get("sampling_steps")) is int and type(cfg.get("diffusion_steps")) is int:
        require(2 <= cfg["sampling_steps"] <= cfg["diffusion_steps"], "Invalid diffusion/sampling steps")
    for key in ("synthetic_ratios", "synthetic_counts"):
        value = cfg.get(key, {})
        require(isinstance(value, dict), f"{key} must be an object")
        if isinstance(value, dict):
            require(not (set(value) - {"zc", "ps", "zxst"}), f"{key} has unsupported generation targets")
            for cls, amount in value.items():
                require((type(amount) is int if key == "synthetic_counts" else finite_number(amount)) and amount >= 0,
                        f"Invalid {key}.{cls}")
    sd = cfg.get("sd", {})
    if isinstance(sd, dict):
        require(not (set(sd.get("train_targets", [])) - {"zc", "ps", "zxst"}), "sd.train_targets contains unsupported classes")
        require(not (set(sd.get("prompt_map", {})) - set(CLASSES)), "sd.prompt_map contains unknown classes")
    for key in ("loss_weights", "quality_weights"):
        require(isinstance(cfg.get(key), dict) and all(finite_number(v) and v >= 0 for v in cfg.get(key, {}).values()),
                f"{key} must contain finite nonnegative weights")
    confidence = cfg.get("filter", {}).get("confidence", [])
    require(isinstance(confidence, list) and len(confidence) == 2 and
            all(finite_number(v) for v in confidence) and 0 <= confidence[0] <= confidence[1] <= 1,
            "Invalid confidence interval")
    if not demo:
        expected = {"generator_backend": "sd15_controlnet", "structural_backend": "hed_unet",
                    "image_size": 512, "sampling_steps": 50, "mask_radius": 5, "mask_sigma": 2.0,
                    "mask_weight": 2.0, "ssim_weight": 0.5, "margin": 1.0, "diversity_sigma": 0.5,
                    "inside_edge_weight": 1.0, "confusion_threshold": 0.05, "strict_budget": True,
                    "classifier_optimizer": "adamw", "classifier_lr": 0.0001, "weight_decay": 0.05,
                    "classifier_epochs": 300, "batch_frozen": 16, "batch_unfrozen": 8}
        for key, value in expected.items():
            require(cfg.get(key) == value, f"Experiment setting {key} must equal {value!r}")
        require(cfg.get("synthetic_ratios") == {"zc": 0.2, "ps": 2.0, "zxst": 1.0},
                "Expected zc/ps/zxst ratios of 0.2/2.0/1.0")
        require(sd.get("guidance_scale") == 7.5, "Expected CFG scale 7.5")
        require(set(sd.get("train_targets", [])) == {"zc", "ps", "zxst"}, "Repair and fault generation require all three SD targets")
        require(cfg.get("loss_weights") == {"diff": 1.0, "def": 0.5, "bg": 1.0, "edge": 0.5,
                                            "skel": 0.5, "cls": 0.2, "div": 0.1},
                "Generator loss weights differ from the experiment profile")
        require(cfg.get("quality_weights") == {"cls": 0.30, "bg": 0.30, "str": 0.25, "div": 0.15, "art": 0.10},
                "Candidate quality weights differ from the experiment profile")
        require(cfg.get("filter") == {"confidence": [0.65, 0.85], "background": 0.90,
                                       "structure": 0.85, "diversity": 0.20, "quality": 0.75},
                "Filter thresholds differ from the experiment profile")
    return issues


def _route_inventory(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ROUTES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise EvidenceError("Cannot find a static ROUTES definition")


def _repair_sources(manifest):
    counts = {"ps": 0, "zxst": 0}
    for line in Path(manifest).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        label, g = row.get("label"), row.get("geometry", {})
        if row.get("split") != "train" or label not in counts:
            continue
        if (g.get("repair_roi") and g.get("repair_contours") and "repair_wire" in g
                and (label != "zxst" or g["repair_wire"])):
            counts[label] += 1
    return counts


def preflight(config, *, root=ROOT, demo=False, manifest=None, hash_images=False, run=None,
              seeds=None, methods=None, results=None, audit=None):
    root, config = Path(root), Path(config)
    checks, errors, warnings = [], [], []
    cfg, manifest_info, result_info, audit_info = None, None, None, None
    try:
        cfg = merged_config(read_json(root / "configs/paper.json"), read_json(config))
        issues = config_checks(cfg, demo)
        errors.extend(issues)
        checks.append({"check": "configuration", "status": "fail" if issues else "pass", "issues": issues})
        if cfg.get("generator_backend") == "sd15_controlnet" and not cfg.get("sd", {}).get("revision"):
            warnings.append("The external SD base-model revision is not pinned; record its resolved revision before a real experiment.")
    except (EvidenceError, TypeError, KeyError, ValueError) as exc:
        errors.append(str(exc))
        checks.append({"check": "configuration", "status": "fail", "detail": str(exc)})
    source_hashes = {}
    try:
        for path in sorted((root / "scdiffaug").glob("*.py")):
            ast.parse(path.read_text(encoding="utf-8"))
            source_hashes[path.relative_to(root).as_posix()] = sha256_file(path)
        routes = _route_inventory(root / "scdiffaug/routing.py")
        if any(not isinstance(v, (list, tuple)) or len(v) != 2 or any(c not in CLASSES for c in v) for v in routes.values()):
            raise EvidenceError("ROUTES contains an unknown class or malformed source/target")
        if cfg and (cfg.get("synthetic_ratios", {}).get("zc", 0) > 0 or cfg.get("synthetic_counts", {}).get("zc", 0) > 0):
            if not {("ps", "zc"), ("zxst", "zc")} <= {tuple(v) for v in routes.values()}:
                raise EvidenceError("A normal-class budget requires both broken-to-normal and loose-to-normal routes")
        if cfg and cfg.get("generator_backend") == "sd15_controlnet" and not (root / "scdiffaug/sd_backend.py").is_file():
            raise EvidenceError("Configured SD backend implementation is missing")
        checks.append({"check": "python_syntax_and_route_labels", "status": "pass", "route_count": len(routes)})
    except (OSError, SyntaxError, ValueError, TypeError) as exc:
        errors.append(str(exc))
        checks.append({"check": "python_syntax_and_route_labels", "status": "fail", "detail": str(exc)})
    if manifest:
        try:
            manifest_info = manifest_status(manifest, demo=demo, hash_images=hash_images)
            if cfg and (cfg.get("synthetic_ratios", {}).get("zc", 0) > 0 or cfg.get("synthetic_counts", {}).get("zc", 0) > 0):
                sources = _repair_sources(manifest)
                manifest_info["eligible_annotated_repair_sources"] = sources
                if not all(sources.values()):
                    raise EvidenceError("Normal generation requires annotated training repair_roi, repair_contours, repair_wire for both ps and zxst sources")
            checks.append({"check": "manifest", "status": "pass", "summary": manifest_info})
        except (EvidenceError, OSError, ValueError) as exc:
            errors.append(str(exc))
            checks.append({"check": "manifest", "status": "fail", "detail": str(exc)})
    else:
        checks.append({"check": "manifest", "status": "not_provided"})
    if run:
        try:
            if not seeds:
                raise EvidenceError("--run needs an explicit complete --seeds list")
            validated = validate_run(run, seeds, methods, demo=demo, manifest=manifest)
            result_info = {"requested_scope_complete": True, "seeds": validated["seeds"],
                           "methods": validated["methods"], "evaluation_identity_sha256": validated["fingerprint"]}
            if results:
                report = read_json(Path(results) / "results.json")
                if report.get("artifact_type") != "validated_prediction_report" or report.get("requested_scope_complete") is not True:
                    raise EvidenceError("Result package is not a complete exporter report")
                if (report.get("seeds") != validated["seeds"] or report.get("methods") != validated["methods"]
                        or report.get("evaluation_identity_sha256") != validated["fingerprint"]
                        or report.get("input_artifact_sha256") != validated["input_artifact_sha256"]):
                    raise EvidenceError("Exported results are stale or differ from the validated run")
                for name in ("per_seed_metrics.csv", "aggregate_metrics.csv", "paired_comparisons.csv", "class_counts.csv"):
                    if not (Path(results) / name).is_file():
                        raise EvidenceError(f"Missing exported result table: {name}")
                result_info["result_package_consistent"] = True
            checks.append({"check": "experiment_artifacts", "status": "pass", "summary": result_info})
        except (EvidenceError, OSError, ValueError, TypeError) as exc:
            errors.append(str(exc))
            checks.append({"check": "experiment_artifacts", "status": "fail", "detail": str(exc)})
    else:
        if results:
            errors.append("--results must be checked against its --run, not trusted as a standalone declaration")
        checks.append({"check": "experiment_artifacts", "status": "not_provided"})
    if audit:
        try:
            audit_info = read_json(audit)
            if audit_info.get("artifact_type") != "expert_audit_summary" or audit_info.get("audit_complete") is not True:
                raise EvidenceError("Expert audit summary is incomplete or has the wrong artifact type")
            checks.append({"check": "audit_summary", "status": "pass", "rows": audit_info.get("rows")})
        except (EvidenceError, OSError) as exc:
            errors.append(str(exc))
            checks.append({"check": "audit_summary", "status": "fail", "detail": str(exc)})
    else:
        checks.append({"check": "audit_summary", "status": "not_provided"})
    digest = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    return {
        "schema_version": 1, "artifact_type": "evidence_preflight", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "technical_preflight_passed": not errors, "paper_complete": False, "experimental_claims_verified": False,
        "experiment_evidence_status": "artifacts_consistent_not_independently_verified" if result_info else "not_verified",
        "configuration_profile": cfg.get("profile") if cfg else None,
        "configuration_sha256": sha256_file(config) if config.is_file() else None,
        "source_tree_sha256": digest, "source_file_sha256": source_hashes,
        "checks": checks, "errors": errors, "warnings": warnings,
        "scope": "Configuration, schema, split and supplied output consistency.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/paper.json")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--hash-images", action="store_true", help="Hash referenced files without image decoding; detects exact duplicate frames")
    p.add_argument("--run", type=Path)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--results", type=Path)
    p.add_argument("--audit-report", type=Path)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--out", type=Path, default=Path("evidence_status.json"))
    args = p.parse_args()
    report = preflight(args.config, demo=args.demo, manifest=args.manifest, hash_images=args.hash_images,
                       run=args.run, seeds=args.seeds, methods=args.methods, results=args.results, audit=args.audit_report)
    write_json(args.out, report)
    print(f"Preflight {'passed' if report['technical_preflight_passed'] else 'failed'}. Details in {args.out}")
    if report["errors"]:
        p.exit(2, "\n".join(report["errors"]) + "\n")


if __name__ == "__main__":
    main()
