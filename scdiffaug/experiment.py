"""Train-only augmentation, auditable acceptance, and fixed-budget classifier experiments."""

import csv
import copy
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw

from . import CLASSES
from .baselines import fit_gan, gan_sample, rule_edit, standard_augment
from .data import as_image, count_labels, load_rows, read_image, write_json
from .diffusion import Diffusion
from .geometry import geometry
from .metrics import flat_metrics, group_statistics
from .models import Classifier, Denoiser, freeze, structural_model
from .routing import ROUTES, class_budgets, confusion, plan
from .selection import QualityFilter
from .training import batch_geo, evaluate, fit_classifier, fit_generator, fit_priors, seed_all

ROOT = Path(__file__).resolve().parents[1]
PAPER = json.loads((ROOT / "configs/paper.json").read_text(encoding="utf-8"))
METHODS = (
    "B0",
    "B1",
    "B2",
    "B3",
    "G0",
    "G1",
    "G2",
    "G3",
    "G4",
    "B3matched",
    "G4+B2",
    "G4independent",
    "G2independent",
    "G4classifierfree",
    "G2classifierfree",
    "cGAN",
    "SDControlNet",
)


def method_level(method):
    if method == "SDControlNet":
        return 2
    return int(method[1]) if method.startswith("G") else -1


def generator_group(method):
    if method == "SDControlNet":
        return method
    level = method_level(method)
    return f"G{min(level, 3)}" if level >= 0 else method


def method_generator_backend(method, cfg):
    if method_level(method) >= 0:
        return cfg.get("generator_backend", "pixel_unet")
    return {"cGAN": "conditional_patchgan_reference", "B3": "rule_based",
            "B3matched": "rule_based", "B1": "standard_augmentation"}.get(method)


def generator_settings(group, cfg):
    """Keep the new standard ControlNet comparator distinct from SC-DiffAug."""
    effective = copy.deepcopy(cfg)
    if group == "SDControlNet":
        if cfg.get("generator_backend") != "sd15_controlnet":
            raise ValueError("SDControlNet requires generator_backend='sd15_controlnet'")
        effective["loss_weights"] = {name: float(name == "diff") for name in cfg["loss_weights"]}
        effective["mask_weight"] = 0.0
        return effective, 2
    return effective, int(group[1])


class BudgetError(ValueError):
    """A pre-specified accepted-sample quota was not achieved."""


def budget_matches(records, budgets):
    counts = count_labels(records)
    return all(counts[label] == budgets.get(label, 0) for label in CLASSES)


def data_protocol(rows):
    """Portable split fingerprint: identity, label, group, crop and frame content."""
    identities = [
        {"id": row["id"], "label": row["label"], "group": row["group"],
         "split": row["split"], "frame_sha256": row["_hash"], "box": row.get("_box"),
         "geometry": row.get("geometry"),
         "edge_annotation_sha256": hashlib.sha256(Path(row["_edge_path"]).read_bytes()).hexdigest() if row.get("_edge_path") else None}
        for row in rows
    ]
    canonical = json.dumps(sorted(identities, key=lambda row: row["id"]), sort_keys=True, separators=(",", ":"))
    splits = {}
    for name in ("train", "val", "test"):
        selected = [row for row in rows if row["split"] == name]
        groups = sorted({row["group"] for row in selected})
        frames = sorted({row["_hash"] for row in selected})
        splits[name] = {"samples": len(selected), "class_counts": count_labels(selected),
                        "group_count": len(groups), "groups": groups,
                        "frame_count": len(frames), "frame_sha256": frames}
    return {"schema_version": 1, "split_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "fingerprint_scope": "sorted sample ID, label, acquisition group, split, original frame SHA256, crop box and geometry/edge annotations",
            "splits": splits}


def generation_provenance(output, protocol, method, cfg, fitting_seed, sampling_seed):
    write_json(output / "generation_provenance.json", {
        "schema_version": 1, "source_split_sha256": protocol["split_sha256"],
        "method": method, "fitting_run_seed": fitting_seed,
        "generator_training_rng_seed": fitting_seed + 2 if method_level(method) >= 0 or method == "cGAN" else None,
        "sampling_rng_seed": sampling_seed + 3,
        "generator_backend": method_generator_backend(method, cfg),
        "source_split_fingerprint_scope": protocol["fingerprint_scope"],
    })


def stored_record(path, source, label, rid, size, route=None):
    return {
        "id": rid,
        "image": str(path),
        "_path": path,
        "_box": [0, 0, size, size],
        "group": source["group"],
        "source_id": source["id"],
        "source_frame_sha256": source["_hash"],
        "source_box": source["_box"],
        "split": "train",
        "label": label,
        "_label": CLASSES.index(label),
        "origin": "synthetic",
        "accepted": True,
        "route": route,
    }


def write_manifest(output, records):
    with (output / "synthetic_train.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            row = {k: v for k, v in r.items() if not k.startswith("_")}
            row["image"] = r["_path"].relative_to(output).as_posix()
            row["image_sha256"] = hashlib.sha256(r["_path"].read_bytes()).hexdigest()
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def gallery_sample(x, candidate, geo, reference, description):
    n = 104
    mask = as_image(geo["mask"][0])
    prior = torch.cat([geo["contour"][0], geo["wire"][0], geo["soft"][0] * 0.35])
    src, gen = as_image(x[0]), as_image(candidate[0])
    box = mask.getbbox()
    tiles = [src, mask, as_image(prior), gen, src.crop(box), gen.crop(box), as_image(reference)]
    row = Image.new("RGB", (len(tiles) * n, n + 23), "white")
    draw = ImageDraw.Draw(row)
    draw.text((4, 3), description, fill="black")
    for i, tile in enumerate(tiles):
        row.paste(tile.convert("RGB").resize((n, n), Image.Resampling.NEAREST), (i * n, 23))
    return row


def save_gallery(path, rows):
    if not rows:
        return
    im = Image.new("RGB", (rows[0].width, 22 + sum(r.height for r in rows)), "white")
    draw = ImageDraw.Draw(im)
    for i, name in enumerate(
        [
            "Source",
            "Hard mask",
            "Contour / wire",
            "Candidate",
            "Source ROI",
            "Edited ROI",
            "Target reference",
        ]
    ):
        draw.text((4 + i * 104, 3), name, fill="black")
    y = 22
    for row in rows:
        im.paste(row, (0, y))
        y += row.height
    im.save(path)


def basic_augment(train, method, cfg, budget, out, rng):
    chosen = []
    pools = {k: [r for r in train if r["label"] == k] for k, n in budget.items() if n}
    if any(not pool for pool in pools.values()):
        raise ValueError(f"{method} needs real training crops for every requested target class")
    labels = [label for label, n in budget.items() for _ in range(n)]
    rng.shuffle(labels)
    for i, label in enumerate(labels):
        pool = pools[label]
        src = pool[rng.integers(len(pool))]
        x = read_image(src, cfg["image_size"])
        aug = standard_augment(x, cfg["image_size"])
        path = out / "images" / f"a{i:06d}.png"
        as_image(aug).save(path)
        chosen.append(stored_record(path, src, label, f"{method}-{i}", cfg["image_size"], method))
    return chosen, {
        "attempted": len(labels), "accepted": len(labels),
        "per_class_requested": budget, "per_class_accepted": count_labels(chosen),
        "per_path": {f"{method}:{label}": n for label, n in budget.items()},
    }


@torch.no_grad()
def synthesize(
    train, method, cfg, budget, out, device, rng, norm, rivals, baseline, detector, gen, diffusion,
    filter_classifier=None,
):
    level = method_level(method)
    matched = method == "B3matched"
    independent = method.endswith("independent")
    classifierfree = method.endswith("classifierfree")
    filtering = level == 4 or matched or independent or classifierfree
    guided = level >= 1 or matched
    pools, quotas, weights = plan(
        train, norm, rivals, budget, rng, level >= 3 or matched, cfg["route_floor"], guided,
        allow_missing=not cfg.get("strict_budget", True),
    )
    queue = [name for name, quota in quotas.items() for _ in range(quota)]
    rng.shuffle(queue)
    if independent and filter_classifier is None:
        raise ValueError("Independent filtering requires its separately trained classifier")
    selector = (
        QualityFilter(
            filter_classifier if independent else baseline, detector, cfg["quality_weights"],
            independent=independent, classifierfree=classifierfree,
        )
        if filtering
        else None
    )
    selected, previews, previewed = [], [], set()
    attempted, accepted = Counter(), Counter()
    refs = {k: next((r for r in train if r["label"] == k), None) for k in ("zc", "ps", "zxst")}
    all_reasons = Counter()
    audit_keys = [
        "image",
        "source_id",
        "group",
        "route",
        "target",
        "decision",
        "reasons",
        "paper_gate_reasons",
        "cls",
        "bg",
        "str",
        "div",
        "art",
        "quality",
        "expert_label",
        "expert_note",
    ]
    with (out / "audit.csv").open("w", newline="", encoding="utf-8") as stream:
        audit = csv.DictWriter(stream, fieldnames=audit_keys)
        audit.writeheader()
        # Retry a rejected slot, bounded independently for each route.
        while queue:
            next_queue = []
            for name in queue:
                if attempted[name] >= quotas[name] * cfg["candidate_multiplier"]:
                    continue
                pool = pools[name]
                src = pool[rng.integers(len(pool))]
                dst = ROUTES[name][1]
                target = CLASSES.index(dst)
                x = read_image(src, cfg["image_size"])[None].to(device)
                # Repair always needs the explicitly supplied normal target;
                # it must not become a random fault crop carrying a normal label.
                geo = batch_geo([geometry(src, dst, name, cfg, rng, generic=not guided and dst != "zc")], device)
                y = torch.tensor([target], device=device)
                if method in {"B3", "B3matched"}:
                    candidate, raw = rule_edit(x, geo, target, src, rng, matched, return_raw=True)
                elif method == "cGAN":
                    candidate, raw = gan_sample(gen, x, geo, y, return_raw=True)
                else:
                    candidate, raw = diffusion.sample(gen, x, y, geo, detector, level, cfg, return_raw=True)
                candidate = candidate.mul(255).round().div(255)
                attempted[name] += 1
                scores, reasons, paper_reasons = {}, [], []
                if selector is not None:
                    scores, feature = selector.score(x, candidate, geo, target, raw=raw)
                    reasons = selector.reasons(scores, cfg["filter"])
                    paper_reasons = selector.reasons(scores, PAPER["filter"])
                decision = "rejected" if reasons else "accepted"
                identifier = f"{name}-{attempted[name]:06d}"
                path = out / "images" / f"{identifier}.png"
                as_image(candidate[0]).save(path)
                audit.writerow(
                    {
                        "image": path.relative_to(out).as_posix(),
                        "source_id": src["id"],
                        "group": src["group"],
                        "route": name,
                        "target": dst,
                        "decision": decision,
                        "reasons": "|".join(reasons),
                        "paper_gate_reasons": "|".join(paper_reasons),
                        **scores,
                    }
                )
                if reasons:
                    all_reasons.update(reasons)
                    next_queue.append(name)
                else:
                    accepted[name] += 1
                    if selector is not None:
                        selector.remember(feature, target)
                    selected.append(stored_record(path, src, dst, identifier, cfg["image_size"], name))
                if (name, decision) not in previewed and refs[dst] is not None:
                    ref = read_image(refs[dst], cfg["image_size"])
                    previews.append(
                        gallery_sample(x, candidate, geo, ref, f"{name} | {decision} | {src['id']}")
                    )
                    previewed.add((name, decision))
            queue = next_queue
    save_gallery(out / "gallery.png", previews)
    counts = {
        name: {
            "quota": n,
            "attempted": attempted[name],
            "accepted": accepted[name],
            "priority": weights[name],
        }
        for name, n in quotas.items()
    }
    return selected, {
        "attempted": sum(attempted.values()),
        "accepted": len(selected),
        "per_class_requested": budget,
        "per_class_accepted": count_labels(selected),
        "per_path": counts,
        "rejection_reasons": dict(all_reasons),
    }


def public_checkpoint(path, model, cfg, development_rows):
    torch.save(
        {
            "model": model.state_dict(),
            "backbone": cfg["backbone"],
            "image_size": cfg["image_size"],
            "classes": list(CLASSES),
            "development_groups": sorted({str(r["group"]) for r in development_rows}),
            "development_frames": sorted({r["_hash"] for r in development_rows}),
        },
        path,
    )


def load_generator_checkpoint(cfg, device, checkpoint):
    backend = cfg.get("generator_backend", "pixel_unet")
    if backend == "sd15_controlnet":
        from .sd_backend import load_sd_generator

        return load_sd_generator(cfg, device, checkpoint=checkpoint)
    if backend != "pixel_unet":
        raise ValueError(f"Unknown generator backend {backend!r}")
    gen = Denoiser(cfg["unet_width"]).to(device)
    gen.load_state_dict(checkpoint)
    return freeze(gen), Diffusion(cfg, device)


def aggregate_results(results, methods, seeds):
    """Never select successful seeds separately for each comparison method.

    An incomplete run retains its diagnostic outputs but receives no aggregate
    paper statistics. Null metrics are also reported as incomplete, not averaged
    over a silently reduced set of seeds.
    """
    prespecified = list(seeds)
    complete = (
        len(results) == len(prespecified)
        and all(
            method in result and result[method].get("budget_met", False)
            and result[method].get("seed") == seed
            for result, seed in zip(results, prespecified)
            for method in methods
        )
    )
    payload = {"status": "complete" if complete else "incomplete", "prespecified_seeds": prespecified, "methods": {}}
    for method in methods:
        values = [result[method] for result in results if method in result]
        entry = {
            "seeds": [value["seed"] for value in values],
            "budget_met_by_seed": {str(value["seed"]): value["budget_met"] for value in values},
            "metrics": None,
        }
        if complete:
            keys = sorted({key for value in values for key in value["flat_metrics"]})
            if any(value["flat_metrics"].get(key) is None for value in values for key in keys):
                payload["status"] = "incomplete"
                entry["reason"] = "A requested metric is undefined for at least one prespecified seed"
            else:
                entry["metrics"] = {
                    key: {
                        "mean": float(np.mean([value["flat_metrics"][key] for value in values])),
                        "sd": float(np.std([value["flat_metrics"][key] for value in values], ddof=1)) if len(values) > 1 else None,
                        "n": len(values),
                    }
                    for key in keys
                }
        payload["methods"][method] = entry
    if payload["status"] != "complete":
        payload["reason"] = "No aggregate paper statistics: all methods must complete the same prespecified seed set and budgets"
        for entry in payload["methods"].values():
            entry["metrics"] = None
    return payload


def run_seed(rows, methods, cfg, device, seed, root, demo=False, protocol=None):
    if "SDControlNet" in methods:
        generator_settings("SDControlNet", cfg)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    if not train or not val or (not demo and not test):
        raise ValueError("Need train, val and test partitions (two-frame demo uses train/val only)")
    out = root / f"seed-{seed}"
    out.mkdir()
    protocol = protocol or data_protocol(rows)
    requested_by_class = class_budgets(train, cfg)
    start = time.perf_counter()
    baseline, history = fit_classifier(train, len(train), cfg, device, seed)
    baseline_training_seconds = time.perf_counter() - start
    val_report, val_predictions = evaluate(baseline, val, cfg, device)
    norm, rivals = confusion(val_report["counts"], cfg["confusion_threshold"])
    write_json(
        out / "baseline_validation.json",
        {
            "seed": seed,
            "metrics": val_report,
            "predictions": val_predictions,
            "history": history,
            "class_order": list(CLASSES),
            "normalized_confusion": norm.tolist(),
            "rivals": {
                k: [CLASSES[j] for j in np.flatnonzero(rivals[i])] for i, k in enumerate(CLASSES)
            },
            "seconds": time.perf_counter() - start,
        },
    )
    if cfg["save_checkpoints"]:
        public_checkpoint(out / "baseline.pt", baseline, cfg, train + val)
    filter_classifier = None
    filter_metadata = None
    if any(method.endswith("independent") for method in methods):
        filter_cfg = copy.deepcopy(cfg)
        filter_cfg["backbone"] = cfg.get("independent_filter_backbone", "convnext_tiny")
        filter_seed = seed + cfg.get("independent_filter_seed_offset", 1000)
        if filter_seed == seed:
            raise ValueError("The independent filter must use a distinct random seed")
        filter_classifier, filter_history = fit_classifier(train, len(train), filter_cfg, device, filter_seed)
        filter_metadata = {"backbone": filter_cfg["backbone"], "seed": filter_seed, "training_partition": "train", "history": filter_history}
        write_json(out / "independent_filter_training.json", filter_metadata)
        if cfg["save_checkpoints"]:
            public_checkpoint(out / "independent_filter.pt", filter_classifier, filter_cfg, train)
    need_detector = any(method_level(m) >= 2 or m == "B3matched" for m in methods)
    detector = None
    if need_detector:
        seed_all(seed + 1)
        detector, prior_loss = fit_priors(train, cfg, device, np.random.default_rng(seed + 1))
        write_json(
            out / "prior_training.json",
            {"loss": prior_loss, "from_checkpoint": bool(cfg["prior_checkpoint"])},
        )
        if cfg["save_checkpoints"]:
            torch.save(detector.state_dict(), out / "priors.pt")
    output = {}
    # Share a fitted generator across variants with identical generator objectives.
    groups = {}
    for method in methods:
        group = generator_group(method)
        groups.setdefault(group, []).append(method)
    for group, variants in groups.items():
        gen = diffusion = None
        seed_all(seed + 2)
        gen_rng = np.random.default_rng(seed + 2)
        t_gen = time.perf_counter()
        generator_cfg = cfg
        if group.startswith("G") or group == "SDControlNet":
            generator_cfg, generator_level = generator_settings(group, cfg)
            gen, diffusion, training = fit_generator(
                train, baseline, detector, rivals, generator_level, generator_cfg, device, gen_rng
            )
        elif group == "cGAN":
            gen, training = fit_gan(train, cfg, device, gen_rng)
        if gen is not None:
            write_json(
                out / f"{group}_training.json",
                {
                    "history": training, "seconds": time.perf_counter() - t_gen,
                    "generator_backend": method_generator_backend(group, cfg),
                    "effective_loss_weights": generator_cfg["loss_weights"] if group != "cGAN" else {"gan_reconstruction": cfg["gan_reconstruction_weight"]},
                    "effective_mask_weight": generator_cfg["mask_weight"] if group != "cGAN" else None,
                    "standard_controlnet_reference": group == "SDControlNet",
                    "specific_external_sota_equivalence_claimed": False,
                },
            )
            if cfg["save_checkpoints"]:
                torch.save(gen.state_dict(), out / f"{group}_generator.pt")
        for method in variants:
            dest = out / method
            dest.mkdir()
            seed_all(seed + 3)
            rng = np.random.default_rng(seed + 3)
            budgets = requested_by_class if method not in ("B0", "B2") else {label: 0 for label in requested_by_class}
            target = sum(budgets.values())
            selected, gen_stats = [], {"accepted": 0, "attempted": 0, "per_path": {}}
            t_aug = time.perf_counter()
            if target:
                (dest / "images").mkdir()
                if method == "B1":
                    selected, gen_stats = basic_augment(train, method, cfg, budgets, dest, rng)
                else:
                    selected, gen_stats = synthesize(
                        train,
                        method,
                        cfg,
                        budgets,
                        dest,
                        device,
                        rng,
                        norm,
                        rivals,
                        baseline,
                        detector,
                        gen,
                        diffusion,
                        filter_classifier=filter_classifier,
                    )
            write_manifest(dest, selected)
            if method not in {"B0", "B2"}:
                generation_provenance(dest, protocol, method, cfg, seed, seed)
            met = budget_matches(selected, budgets)
            if not met and cfg.get("strict_budget", True):
                write_json(dest / "summary.json", {
                    "method": method, "seed": seed, "status": "failed_budget", "budget_met": False,
                    "requested_additions": target, "per_class_requested": budgets,
                    "per_class_accepted": count_labels(selected), **gen_stats,
                })
                raise BudgetError(f"{method}, seed {seed}: accepted class counts {count_labels(selected)} do not meet {budgets}")
            merged = train + selected
            augmentation_seconds = time.perf_counter() - t_aug
            t_cls = time.perf_counter()
            if method == "B0":
                clf, final_history = baseline, history
            else:
                clf, final_history = fit_classifier(
                    merged, len(train), cfg, device, seed, weighted=method in {"B2", "G4+B2"}
                )
            classifier_seconds = time.perf_counter() - t_cls if method != "B0" else baseline_training_seconds
            if cfg["save_checkpoints"]:
                public_checkpoint(dest / "classifier.pt", clf, cfg, train + val)
            eval_rows = val if demo else test
            report, predictions = evaluate(clf, eval_rows, cfg, device)
            ci = group_statistics(
                [r["_label"] for r in eval_rows],
                [p["probabilities"] for p in predictions],
                [r["group"] for r in eval_rows],
                cfg["bootstrap_draws"],
                seed,
            )
            write_json(dest / "predictions.json", predictions)
            write_json(
                dest / "metrics.json",
                {
                    "partition": "demo_validation" if demo else "real_test",
                    "metrics": report,
                    "group_bootstrap": ci,
                },
            )
            summary = {
                "method": method,
                "seed": seed,
                "fitting_run_seed": seed,
                "sampling_rng_seed": seed + 3,
                "source_split_sha256": protocol["split_sha256"],
                "partition": "demo_validation" if demo else "real_test",
                "requested_additions": target,
                "budget_met": met,
                "per_class_requested": budgets,
                "per_class_accepted": count_labels(selected),
                **gen_stats,
                "original_counts": count_labels(train),
                "augmented_counts": count_labels(merged),
                "validation_counts": count_labels(val),
                "test_counts": count_labels(test),
                "actual_synthetic_to_original": len(selected) / len(train),
                "augmentation_seconds": augmentation_seconds,
                "classifier_seconds": classifier_seconds,
                "classifier_updates": sum(h["updates"] for h in final_history),
                "classifier_history": final_history,
                "mAP": report["mAP"],
                "macro_F1": report["macro_F1"],
                "flat_metrics": flat_metrics(report),
                "filter_classifier": filter_metadata if method.endswith("independent") else None,
                "classifier_free_filter": method.endswith("classifierfree"),
                "generator_backend": method_generator_backend(method, cfg),
                "standard_controlnet_reference": method == "SDControlNet",
                "specific_external_sota_equivalence_claimed": False,
            }
            write_json(dest / "summary.json", summary)
            output[method] = summary
            print(
                f"{method} seed={seed}: {len(selected)}/{target} additions, {summary['classifier_updates']} classifier updates",
                flush=True,
            )
            del clf
        del gen
    return output


def run(rows, methods, cfg, device, seeds, output, demo=False):
    if not seeds or len(set(seeds)) != len(seeds) or not methods or len(set(methods)) != len(methods):
        raise ValueError("Use nonempty, unique prespecified seed and method lists")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg["cpu_threads"])
    protocol = data_protocol(rows)
    write_json(output / "data_protocol.json", protocol)
    heldout = [r for r in rows if r["split"] in {"val", "test"}]
    write_json(
        output / "heldout_index.json",
        {
            "groups": sorted({r["group"] for r in heldout}),
            "frames": sorted({r["_hash"] for r in heldout}),
        },
    )
    write_json(
        output / "run.json",
        {
            "config": cfg,
            "seeds": seeds,
            "methods": methods,
            "demo": demo,
            "device": str(device),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "image_size": cfg["image_size"],
            "source_split_sha256": protocol["split_sha256"],
        },
    )
    results = []
    for seed in seeds:
        try:
            results.append(run_seed(rows, methods, cfg, device, seed, output, demo, protocol=protocol))
        except Exception as exc:
            aggregate = aggregate_results(results, methods, seeds)
            aggregate.update(status="failed", failed_seed=seed, error_type=type(exc).__name__, error=str(exc))
            write_json(output / "aggregate.json", aggregate)
            raise
    aggregate = aggregate_results(results, methods, seeds)
    aggregate["evidence_type"] = "workflow_demo" if demo else "locked_real_test_predictions"
    write_json(output / "aggregate.json", aggregate)


def regenerate(fitted, method, manifest, out, device, seed, ratio, paper_gates):
    spec = json.loads((fitted.parent / "run.json").read_text(encoding="utf-8"))
    cfg = spec["config"]
    if paper_gates:
        cfg["filter"] = PAPER["filter"]
    if ratio is not None and ratio <= 0:
        raise ValueError("The class-budget multiplier must be positive")
    if manifest is None and not spec["demo"]:
        raise ValueError("A real-data run needs its source manifest")
    rows = load_rows(manifest or ROOT / "examples/manifest.jsonl", demo=spec["demo"])
    protocol = data_protocol(rows)
    expected_split = spec.get("source_split_sha256")
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise ValueError("No training source rows")
    hold = json.loads((fitted.parent / "heldout_index.json").read_text(encoding="utf-8"))
    groups, frames = set(hold["groups"]), set(hold["frames"])
    if any(r["group"] in groups or r["_hash"] in frames for r in train):
        raise ValueError("A generation source overlaps a held-out group or frame from fitting")
    if expected_split is not None and protocol["split_sha256"] != expected_split:
        raise ValueError("Regeneration requires the original locked data split and source identities")
    torch.set_num_threads(cfg["cpu_threads"])

    def state(name):
        return torch.load(fitted / name, map_location=device, weights_only=True)

    val = json.loads((fitted / "baseline_validation.json").read_text(encoding="utf-8"))
    seed = val["seed"] if seed is None else seed
    norm, rivals = confusion(val["metrics"]["counts"], cfg["confusion_threshold"])
    cls_state = state("baseline.pt")
    baseline = Classifier(cls_state["backbone"]).to(device)
    baseline.load_state_dict(cls_state["model"])
    freeze(baseline)
    level = method_level(method)
    detector = None
    if level >= 2:
        detector = structural_model(cfg).to(device)
        detector.load_state_dict(state("priors.pt"))
        freeze(detector)
    if method == "SDControlNet":
        generator_settings(method, cfg)
    gen, diffusion = load_generator_checkpoint(cfg, device, state(f"{generator_group(method)}_generator.pt"))
    filter_classifier = None
    if method.endswith("independent"):
        filter_state = state("independent_filter.pt")
        filter_classifier = Classifier(filter_state["backbone"]).to(device)
        filter_classifier.load_state_dict(filter_state["model"])
        freeze(filter_classifier)
    seed_all(seed + 3)
    budget = class_budgets(train, cfg)
    if ratio is not None:
        budget = {label: int(round(count * ratio)) for label, count in budget.items()}
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    selected, stats = synthesize(
        train,
        method,
        cfg,
        budget,
        out,
        device,
        np.random.default_rng(seed + 3),
        norm,
        rivals,
        baseline,
        detector,
        gen,
        diffusion,
        filter_classifier=filter_classifier,
    )
    write_manifest(out, selected)
    generation_provenance(out, protocol, method, cfg, val["seed"], seed)
    write_json(
        out / "summary.json",
        {
            "method": method,
            "seed": seed,
            "fitting_run_seed": val["seed"],
            "sampling_rng_seed": seed + 3,
            "source_split_sha256": protocol["split_sha256"],
            "requested_additions": sum(budget.values()),
            "per_class_requested": budget,
            "per_class_accepted": count_labels(selected),
            "budget_met": budget_matches(selected, budget),
            "filter": cfg["filter"],
            **stats,
        },
    )
    if not budget_matches(selected, budget) and cfg.get("strict_budget", True):
        raise BudgetError(f"Accepted class counts {count_labels(selected)} do not meet {budget}")
    print(f"{len(selected)}/{sum(budget.values())} additions in {out.resolve()}")

