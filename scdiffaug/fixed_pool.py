"""Train several classifier backbones on one immutable accepted synthetic pool.

The pool may come from SC-DiffAug or an externally implemented comparison
method. Every record must name its original training source and carry content
hashes. This validates provenance metadata; it cannot establish that a human
label is correct or that an externally supplied provenance claim is truthful.
"""

import copy
import hashlib
import json
import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import torch
import torchvision
from PIL import Image

from . import CLASSES
from .data import count_labels, write_json
from .experiment import BudgetError, aggregate_results, budget_matches, data_protocol, public_checkpoint
from .metrics import flat_metrics, group_statistics
from .routing import class_budgets
from .training import evaluate, fit_classifier


def load_fixed_pool(rows, manifest, cfg, expected_seed=None, protocol=None):
    """Read accepted training images, checking immutable content and source lineage."""
    manifest = Path(manifest).resolve()
    train = {row["id"]: row for row in rows if row["split"] == "train"}
    if not train:
        raise ValueError("A fixed pool requires original training sources")
    original_ids = {row["id"] for row in rows}
    heldout = [row for row in rows if row["split"] in {"val", "test"}]
    heldout_groups = {row["group"] for row in heldout}
    heldout_frames = {row["_hash"] for row in heldout}
    ids, fingerprints, records = set(), [], []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        prefix = f"{manifest.name}:{line_no}"
        rid = item.get("id")
        if not isinstance(rid, str) or not rid or rid in ids or rid in original_ids:
            raise ValueError(f"{prefix}: synthetic ID must be unique and separate from original IDs")
        ids.add(rid)
        if item.get("origin") != "synthetic" or item.get("split") != "train" or item.get("accepted") is not True:
            raise ValueError(f"{prefix}: expected an explicitly accepted synthetic training record")
        if item.get("label") not in CLASSES:
            raise ValueError(f"{prefix}: unknown class")
        source = train.get(item.get("source_id"))
        if source is None:
            raise ValueError(f"{prefix}: source_id must refer to an original training image")
        if source.get("origin", "real") not in {"real", "demo"}:
            raise ValueError(f"{prefix}: a synthetic image cannot be its own original source")
        if item.get("group") != source["group"]:
            raise ValueError(f"{prefix}: source group does not match synthetic lineage")
        if source["group"] in heldout_groups or source["_hash"] in heldout_frames:
            raise ValueError(f"{prefix}: source overlaps held-out groups or original frames")
        if item.get("source_frame_sha256") != source["_hash"] or item.get("source_box") != source["_box"]:
            raise ValueError(f"{prefix}: original source hash or crop box does not match")
        path = (manifest.parent / item["image"]).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if item.get("image_sha256") != digest:
            raise ValueError(f"{prefix}: synthetic image hash is absent or changed")
        if digest in heldout_frames:
            raise ValueError(f"{prefix}: synthetic content is a held-out original frame")
        with Image.open(path) as image:
            width, height = image.size
        if not width or not height:
            raise ValueError(f"{prefix}: empty image")
        records.append({**item, "_path": path, "_box": [0, 0, width, height], "_label": CLASSES.index(item["label"]), "_hash": digest})
        fingerprints.append({"id": rid, "label": item["label"], "image_sha256": digest, "source_id": item["source_id"], "source_frame_sha256": source["_hash"], "source_box": source["_box"], "group": source["group"]})
    requested = class_budgets(list(train.values()), cfg)
    met = budget_matches(records, requested)
    if not met and cfg.get("strict_budget", True):
        raise BudgetError(f"Fixed-pool class counts {count_labels(records)} do not meet {requested}")
    content_hash = hashlib.sha256(json.dumps(sorted(fingerprints, key=lambda x: x["id"]), sort_keys=True).encode()).hexdigest()
    info = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "pool_sha256": content_hash,
        "count": len(records), "per_class": count_labels(records),
        "requested_per_class": requested, "budget_met": met,
        "source_groups": sorted({record["group"] for record in records}),
        "records": fingerprints,
    }
    summary_path = manifest.parent / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        reported_seed = summary.get("seed")
        if expected_seed is not None and reported_seed is not None and reported_seed != expected_seed:
            raise ValueError(f"Pool generation seed {reported_seed} does not match classifier seed {expected_seed}")
        info["reported_generation_seed"] = reported_seed
        info["reported_generation_method"] = summary.get("method")
    else:
        info["reported_generation_seed"] = None
    provenance_path = manifest.parent / "generation_provenance.json"
    info["development_split_verified"] = False
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        protocol = protocol or data_protocol(rows)
        if provenance.get("source_split_sha256") != protocol["split_sha256"]:
            raise ValueError("Fixed-pool generation used a different locked development/test split")
        info["development_split_verified"] = True
        info["generation_provenance"] = provenance
    else:
        info["development_split_note"] = "Original-image lineage checked; full generator development split was not supplied"
    return records, info


def run_fixed_pool(rows, synthetic_manifest, cfg, device, seeds, output, backbones, method_label="G4"):
    """Fit B0 and an augmented comparator for every backbone on an identical pool.

    ``synthetic_manifest`` may be one path, conditional on a single generated
    pool, or a ``{seed: path}`` mapping from a prior multi-seed generation run.
    Every backbone within a seed receives precisely the same accepted pool.
    No generator, selection, or threshold tuning is executed here. Original
    training counts determine equal optimizer updates. ``method_label`` allows
    honest external baselines.
    """
    if not seeds or len(set(seeds)) != len(seeds) or not backbones or len(set(backbones)) != len(backbones):
        raise ValueError("Use nonempty unique seed and backbone lists")
    if not re.fullmatch(r"[A-Za-z0-9_+-]+", method_label) or method_label == "B0":
        raise ValueError("method_label must be a safe, distinct augmented-method name")
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]
    test = [row for row in rows if row["split"] == "test"]
    if not train or not val or not test:
        raise ValueError("Fixed-pool evaluation requires separate train, validation and test partitions")
    protocol = data_protocol(rows)
    if isinstance(synthetic_manifest, Mapping):
        manifests = {int(key): value for key, value in synthetic_manifest.items()}
        if len(manifests) != len(synthetic_manifest) or set(manifests) != set(seeds):
            raise ValueError("Provide exactly one synthetic manifest for each prespecified seed")
        strategy = "seed_matched_pools"
        pools = {seed: load_fixed_pool(rows, manifests[seed], cfg, expected_seed=seed, protocol=protocol) for seed in seeds}
    else:
        strategy = "single_fixed_pool"
        single = load_fixed_pool(rows, synthetic_manifest, cfg, protocol=protocol)
        pools = {seed: single for seed in seeds}
    pool_hashes = {str(seed): info["pool_sha256"] for seed, (_, info) in pools.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg["cpu_threads"])
    write_json(output / "data_protocol.json", protocol)
    write_json(output / "pool_index.json", {
        "strategy": strategy, "pool_sha256_by_seed": pool_hashes,
        **({"pool": single[1]} if strategy == "single_fixed_pool" else {"per_seed": {str(seed): info for seed, (_, info) in pools.items()}}),
    })
    write_json(output / "run.json", {
        "kind": "fixed_pool_classifiers", "config": cfg, "seeds": list(seeds),
        "backbones": list(backbones), "method_label": method_label,
        "pool_strategy": strategy, "pool_sha256_by_seed": pool_hashes,
        "generator_run": False, "same_accepted_pool_across_backbones_within_each_seed": True,
        "uncertainty_scope": "classifier variability conditional on one fixed synthetic pool" if strategy == "single_fixed_pool" else "classifier variability with user-supplied seed-matched pools; generator variability requires the source generation logs",
        "input_origins": sorted({row.get("origin", "real") for row in rows}),
        "source_split_sha256": protocol["split_sha256"],
        "device": str(device), "python": sys.version.split()[0],
        "torch": torch.__version__, "torchvision": torchvision.__version__,
    })
    for backbone in backbones:
        if not re.fullmatch(r"[A-Za-z0-9_+-]+", backbone):
            raise ValueError("Invalid backbone name")
        local_cfg = copy.deepcopy(cfg)
        local_cfg["backbone"] = backbone
        folder = output / backbone
        folder.mkdir()
        write_json(folder / "run.json", {
            "kind": "fixed_pool_classifiers", "config": local_cfg,
            "seeds": list(seeds), "methods": ["B0", method_label], "demo": False,
            "pool_strategy": strategy, "pool_sha256_by_seed": pool_hashes,
            "source_split_sha256": protocol["split_sha256"],
            "data_protocol_file": "../data_protocol.json",
            "device": str(device), "python": sys.version.split()[0],
            "torch": torch.__version__, "torchvision": torchvision.__version__,
        })
    methods = [f"{backbone}/{method}" for backbone in backbones for method in ("B0", method_label)]
    results = []
    try:
        for seed in seeds:
            selected, pool = pools[seed]
            seed_result = {}
            for backbone in backbones:
                if not re.fullmatch(r"[A-Za-z0-9_.+-]+", backbone):
                    raise ValueError("Invalid backbone name")
                local_cfg = copy.deepcopy(cfg)
                local_cfg["backbone"] = backbone
                for method in ("B0", method_label):
                    destination = output / backbone / f"seed-{seed}" / method
                    destination.mkdir(parents=True)
                    augmented = method != "B0"
                    training_rows = train + selected if augmented else train
                    started = time.perf_counter()
                    model, history = fit_classifier(training_rows, len(train), local_cfg, device, seed)
                    classifier_seconds = time.perf_counter() - started
                    report, predictions = evaluate(model, test, local_cfg, device)
                    ci = group_statistics(
                        [row["_label"] for row in test],
                        [prediction["probabilities"] for prediction in predictions],
                        [row["group"] for row in test], cfg["bootstrap_draws"], seed,
                    )
                    write_json(destination / "predictions.json", predictions)
                    write_json(destination / "metrics.json", {"partition": "real_test", "metrics": report, "group_bootstrap": ci})
                    summary = {
                        "seed": seed, "method": method, "backbone": backbone,
                        "partition": "real_test",
                        "budget_met": pool["budget_met"] if augmented else True,
                        "pool_sha256": pool["pool_sha256"] if augmented else None,
                        "classifier_updates": sum(epoch["updates"] for epoch in history),
                        "original_counts": count_labels(train), "augmented_counts": count_labels(training_rows),
                        "validation_counts": count_labels(val), "test_counts": count_labels(test),
                        "requested_additions": sum(pool["requested_per_class"].values()) if augmented else 0,
                        "per_class_requested": pool["requested_per_class"] if augmented else {label: 0 for label in CLASSES},
                        "per_class_accepted": count_labels(selected) if augmented else {label: 0 for label in CLASSES},
                        "accepted": len(selected) if augmented else 0,
                        "actual_synthetic_to_original": len(selected) / len(train) if augmented else 0,
                        "classifier_seconds": classifier_seconds,
                        "mAP": report["mAP"], "macro_F1": report["macro_F1"],
                        "source_split_sha256": protocol["split_sha256"],
                        "flat_metrics": flat_metrics(report), "classifier_history": history,
                    }
                    write_json(destination / "summary.json", summary)
                    if cfg["save_checkpoints"]:
                        public_checkpoint(destination / "classifier.pt", model, local_cfg, train + val)
                    seed_result[f"{backbone}/{method}"] = summary
                    del model
            updates = {summary["classifier_updates"] for summary in seed_result.values()}
            if len(updates) != 1:
                raise RuntimeError("Fixed-pool comparisons did not use equal classifier update counts")
            results.append(seed_result)
    except Exception as exc:
        aggregate = aggregate_results(results, methods, seeds)
        aggregate.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        write_json(output / "aggregate.json", aggregate)
        for backbone in backbones:
            local_results = [{method: row[f"{backbone}/{method}"] for method in ("B0", method_label) if f"{backbone}/{method}" in row} for row in results]
            local = aggregate_results(local_results, ["B0", method_label], seeds)
            local.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            write_json(output / backbone / "aggregate.json", local)
        raise
    aggregate = aggregate_results(results, methods, seeds)
    aggregate["pool_strategy"] = strategy
    aggregate["pool_sha256_by_seed"] = pool_hashes
    if strategy == "single_fixed_pool":
        aggregate["pool_sha256"] = single[1]["pool_sha256"]
    write_json(output / "aggregate.json", aggregate)
    for backbone in backbones:
        local_results = [{method: row[f"{backbone}/{method}"] for method in ("B0", method_label)} for row in results]
        local = aggregate_results(local_results, ["B0", method_label], seeds)
        local.update(pool_strategy=strategy, pool_sha256_by_seed=pool_hashes)
        write_json(output / backbone / "aggregate.json", local)
    return aggregate
