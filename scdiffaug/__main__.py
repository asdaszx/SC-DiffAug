"""Command line interfaces for the two-frame demo and real-data experiments."""

import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import CLASSES
from .data import assign_groups, load_rows, write_json
from .experiment import METHODS, PAPER, ROOT, regenerate, run
from .metrics import group_statistics
from .models import Classifier, freeze
from .training import evaluate


def apply_config(config, overrides):
    for key, value in overrides.items():
        if key not in config:
            raise ValueError(f"Unknown configuration key {key!r}")
        if key == "synthetic_counts":
            if not isinstance(value, dict) or any(k not in {"zc", "ps", "zxst"} for k in value):
                raise ValueError("synthetic_counts must map zc/ps/zxst to accepted counts")
            config[key] = dict(value)
        elif isinstance(config[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object")
            apply_config(config[key], value)
        else:
            config[key] = value


def load_config(demo=False, path=None):
    cfg = json.loads(json.dumps(PAPER))
    paths = ([ROOT / "configs/demo.json"] if demo else []) + ([Path(path)] if path else [])
    for file in paths:
        apply_config(cfg, json.loads(file.read_text(encoding="utf-8-sig")))
    return cfg


def validate(cfg):
    if cfg["classifier_optimizer"] not in {"adamw", "sgd"}:
        raise ValueError("classifier_optimizer must be adamw or sgd")
    if not math.isfinite(cfg["classifier_lr"]) or cfg["classifier_lr"] <= 0:
        raise ValueError("classifier_lr must be finite and positive")
    if not math.isfinite(cfg["weight_decay"]) or cfg["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if cfg["image_size"] < 32 or cfg["image_size"] % 4:
        raise ValueError("image_size must be >=32 and divisible by 4")
    if cfg["generator_backend"] not in {"sd15_controlnet", "pixel_unet"}:
        raise ValueError("Unknown generator_backend")
    if cfg["generator_backend"] == "sd15_controlnet" and cfg["image_size"] % 8:
        raise ValueError("Stable Diffusion image_size must be divisible by 8")
    if cfg["structural_backend"] not in {"hed_unet", "shared_hed_demo"}:
        raise ValueError("Unknown structural_backend")
    if type(cfg["strict_budget"]) is not bool:
        raise ValueError("strict_budget must be boolean")
    if any(type(v) is not int or v < 0 for v in cfg["synthetic_counts"].values()):
        raise ValueError("synthetic_counts must contain nonnegative integers")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in cfg["synthetic_ratios"].values()):
        raise ValueError("synthetic_ratios must contain finite nonnegative values")
    if (
        not 2 <= cfg["sampling_steps"] <= cfg["diffusion_steps"]
        or not 0 < cfg["beta_start"] < cfg["beta_end"] < 1
    ):
        raise ValueError("Invalid diffusion schedule or sampling step count")
    if (
        not 0 <= cfg["freeze_epochs"] <= cfg["classifier_epochs"]
        or not 0 <= cfg["sampling_eta"] <= 1
    ):
        raise ValueError("Invalid freeze epochs or DDIM eta")
    if not 0 < cfg["edit_strength"] <= 1:
        raise ValueError("edit_strength must be in (0,1]")
    positive = (
        "classifier_epochs",
        "batch_frozen",
        "batch_unfrozen",
        "generator_steps",
        "generator_batch",
        "unet_width",
        "prior_batch",
        "hed_width",
        "cpu_threads",
        "candidate_multiplier",
    )
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in positive):
        raise ValueError(
            "Step counts, batch sizes, widths and CPU threads must be positive integers"
        )
    if not cfg["prior_checkpoint"] and cfg["prior_steps"] < 1:
        raise ValueError("Supply trained priors or enable prior fitting")
    if (
        cfg["synthetic_ratio"] <= 0
        or cfg["route_floor"] <= 0
        or cfg["diversity_sigma"] <= 0
        or cfg["mask_radius"] < 0
        or cfg["mask_sigma"] < 0
    ):
        raise ValueError(
            "Invalid augmentation ratio, priority floor, diversity scale, or mask parameters"
        )
    if cfg["b2_loss"] not in ("focal", "weighted_ce"):
        raise ValueError("b2_loss must be focal or weighted_ce")
    if not 0 <= cfg["filter"]["confidence"][0] <= cfg["filter"]["confidence"][1] <= 1:
        raise ValueError("Confidence bounds must be ordered and in [0,1]")
    if min(cfg["loss_weights"].values()) < 0 or min(cfg["quality_weights"].values()) < 0:
        raise ValueError("Loss and score weights must be nonnegative")
    if sum(cfg["quality_weights"][k] for k in ("bg", "str", "div")) == 0:
        raise ValueError("Include a positive non-classifier quality weight")


def device_for(value):
    return (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if value == "auto"
        else torch.device(value)
    )


def destination(kind):
    return Path("runs") / f"{kind}-{datetime.now():%Y%m%d-%H%M%S-%f}"


def fit(args):
    demo = args.command == "demo"
    cfg = load_config(demo, args.config)
    if args.backbone:
        cfg["backbone"] = args.backbone
    if getattr(args, "generator_backend", None):
        cfg["generator_backend"] = args.generator_backend
    if args.paper_gates:
        cfg["filter"].update(PAPER["filter"])
    if args.confidence:
        cfg["filter"]["confidence"] = args.confidence
    validate(cfg)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        raise ValueError("List each seed and method once")
    if demo and not (ROOT / "examples/manifest.jsonl").exists():
        from tools.make_demo import make_demo
        make_demo()
    rows = load_rows(ROOT / "examples/manifest.jsonl" if demo else args.manifest, demo=demo)
    out = args.out or destination(args.command)
    run(rows, args.methods, cfg, device_for(args.device), args.seeds, out, demo)
    print(f"Results: {out.resolve()}")


def split(args):
    rows = load_rows(args.manifest, unassigned=True)
    partitions = assign_groups(rows, args.seed)
    args.out.parent.mkdir(exist_ok=True, parents=True)

    def relative_or_absolute(path):
        try:
            return Path(os.path.relpath(path, args.out.parent)).as_posix()
        except ValueError:  # Windows volumes can differ.
            return path.as_posix()

    lines = []
    for r in rows:
        item = {k: v for k, v in r.items() if not k.startswith("_")}
        item["split"] = partitions[r["group"]]
        item["image"] = relative_or_absolute(r["_path"])
        if r["_edge_path"]:
            item["edge_mask"] = relative_or_absolute(r["_edge_path"])
        lines.append(json.dumps(item, ensure_ascii=False) + "\n")
    with args.out.open("x", encoding="utf-8") as stream:
        stream.writelines(lines)
    print(f"Wrote {len(rows)} crops from {len(partitions)} groups to {args.out}")


def restore(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if state["classes"] != list(CLASSES):
        raise ValueError("Checkpoint class order is incompatible")
    model = Classifier(state["backbone"]).to(device)
    model.load_state_dict(state["model"])
    return freeze(model), state


def inference(args):
    device = device_for(args.device)
    model, state = restore(args.checkpoint, device)
    size = state["image_size"]
    if args.command == "predict":
        with Image.open(args.image) as im:
            if args.box:
                x1, y1, x2, y2 = args.box
                if not (0 <= x1 < x2 <= im.width and 0 <= y1 < y2 <= im.height):
                    raise ValueError("Requested box falls outside the image")
                im = im.crop(args.box)
            image = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].to(device).float() / 255
        with torch.no_grad():
            probs = model(x)[0].softmax(1)[0].tolist()
        print(json.dumps(dict(zip(CLASSES, probs)), indent=2))
        return
    rows = [r for r in load_rows(args.manifest) if r["split"] == "test"]
    if not rows:
        raise ValueError("No real test rows in manifest")
    groups = set(state["development_groups"])
    frames = set(state["development_frames"])
    if any(str(r["group"]) in groups or r["_hash"] in frames for r in rows):
        raise ValueError("Test data overlaps the checkpoint's training/validation groups or frames")
    cfg = {"image_size": size, "batch_unfrozen": args.batch}
    report, pred = evaluate(model, rows, cfg, device)
    ci = group_statistics(
        [r["_label"] for r in rows],
        [p["probabilities"] for p in pred],
        [r["group"] for r in rows],
        args.draws,
        args.seed,
    )
    out = args.out or destination("evaluate")
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "metrics.json",
        {"partition": "external_real_test", "metrics": report, "group_bootstrap": ci},
    )
    write_json(out / "predictions.json", pred)
    print(f"Results: {out.resolve()}")


def generate(args):
    regenerate(
        args.fitted,
        args.method,
        args.manifest,
        args.out or destination("generate"),
        device_for(args.device),
        args.seed,
        args.ratio,
        args.paper_gates,
    )


def compare(args):
    def read(path):
        values = json.loads((path / "predictions.json").read_text(encoding="utf-8"))
        ordered = sorted(values, key=lambda p: p["id"])
        return [(p["id"], p["label"], p["group"]) for p in ordered], np.array(
            [p["probabilities"] for p in ordered]
        )

    keys, a = read(args.a)
    other, b = read(args.b)
    if keys != other or len({k[0] for k in keys}) != len(keys):
        raise ValueError("Paired comparison needs identical unique crop IDs, labels and groups")
    result = group_statistics(
        [CLASSES.index(k[1]) for k in keys], a, [k[2] for k in keys], args.draws, args.seed, b
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Paired results: {args.out.resolve()}")


def fixed_pool(args):
    """Train only downstream classifiers on an already accepted immutable pool."""
    from .fixed_pool import run_fixed_pool

    cfg = load_config(path=args.config)
    validate(cfg)
    rows = load_rows(args.manifest)
    out = args.out or destination("fixed-pool")
    pools = args.synthetic_manifest if args.synthetic_manifest else {
        seed: args.pool_run / f"seed-{seed}" / args.pool_method / "synthetic_train.jsonl"
        for seed in args.seeds
    }
    run_fixed_pool(rows, pools, cfg, device_for(args.device),
                   args.seeds, out, args.backbones, method_label=args.method_label)
    print(f"Results: {out.resolve()}")


def main():
    p = argparse.ArgumentParser(prog="python -m scdiffaug", description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    for name in ("demo", "train"):
        q = subs.add_parser(name)
        if name == "train":
            q.add_argument("--manifest", type=Path, required=True)
        q.add_argument("--methods", nargs="+", choices=METHODS, default=["G4"])
        q.add_argument("--config", type=Path, help="JSON overrides of the selected profile")
        q.add_argument("--device", default="cpu" if name == "demo" else "auto")
        q.add_argument("--seeds", nargs="+", type=int, default=[17] if name == "demo" else [17, 29, 43, 71, 101])
        q.add_argument(
            "--backbone", choices=("tiny", "resnet50", "efficientnet_b0", "efficientnet_b3", "convnext_tiny", "swin_t")
        )
        q.add_argument("--generator-backend", choices=("pixel_unet", "sd15_controlnet"))
        q.add_argument("--confidence", nargs=2, metavar=("LOW", "HIGH"), type=float)
        q.add_argument(
            "--paper-gates",
            action="store_true",
            help="Use formal filter thresholds during the demo",
        )
        q.add_argument("--out", type=Path, help="New output directory")
        q.set_defaults(func=fit)
    q = subs.add_parser("split")
    q.add_argument("--manifest", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--seed", type=int, default=17)
    q.set_defaults(func=split)
    q = subs.add_parser("generate", help="Sample again using a fitted seed directory")
    q.add_argument("--fitted", type=Path, required=True)
    q.add_argument(
        "--method",
        choices=("G0", "G1", "G2", "G3", "G4", "G4independent", "G2independent", "G4classifierfree", "G2classifierfree", "SDControlNet"),
        default="G4",
    )
    q.add_argument("--manifest", type=Path)
    q.add_argument("--device", default="cpu")
    q.add_argument("--seed", type=int)
    q.add_argument("--ratio", type=float, help="Multiply each configured class budget; not a global synthetic/real ratio")
    q.add_argument("--paper-gates", action="store_true")
    q.add_argument("--out", type=Path)
    q.set_defaults(func=generate)
    for name in ("evaluate", "predict"):
        q = subs.add_parser(name)
        q.add_argument("--device", default="cpu")
        q.add_argument("--checkpoint", type=Path, required=True)
        if name == "evaluate":
            q.add_argument("--manifest", type=Path, required=True)
            q.add_argument("--batch", type=int, default=8)
            q.add_argument("--draws", type=int, default=500)
            q.add_argument("--seed", type=int, default=17)
            q.add_argument("--out", type=Path)
        else:
            q.add_argument("--image", type=Path, required=True)
            q.add_argument("--box", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
        q.set_defaults(func=inference)
    q = subs.add_parser("compare")
    q.add_argument("--a", type=Path, required=True)
    q.add_argument("--b", type=Path, required=True)
    q.add_argument("--draws", type=int, default=1000)
    q.add_argument("--seed", type=int, default=17)
    q.add_argument("--out", type=Path, required=True)
    q.set_defaults(func=compare)
    q = subs.add_parser("fixed-pool", help="Reuse one accepted pool across classifier backbones and seeds")
    q.add_argument("--manifest", type=Path, required=True)
    source = q.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic-manifest", type=Path, help="Hold one accepted pool fixed across all classifier seeds")
    source.add_argument("--pool-run", type=Path, help="Reuse the corresponding seed's accepted pool from a main run")
    q.add_argument("--pool-method", default="G4", help="Method directory within each --pool-run seed directory")
    q.add_argument("--config", type=Path)
    q.add_argument("--backbones", nargs="+", choices=("tiny", "resnet50", "efficientnet_b0", "efficientnet_b3", "convnext_tiny", "swin_t"),
                   default=["resnet50", "efficientnet_b3", "convnext_tiny", "swin_t"])
    q.add_argument("--method-label", default="G4", help="Name of the actual generating method; use a specific name for external baselines")
    q.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101])
    q.add_argument("--device", default="auto")
    q.add_argument("--out", type=Path)
    q.set_defaults(func=fixed_pool)
    args = p.parse_args()
    try:
        args.func(args)
    except (ValueError, FileExistsError) as exc:
        p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

