"""Manifest input, frame/group isolation, and crop loading."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import CLASSES


def load_rows(manifest, *, demo=False, unassigned=False):
    manifest = Path(manifest).resolve()
    rows, ids, file_splits, group_splits, content_splits = [], set(), {}, {}, {}
    file_hashes = {}
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        prefix = f"{manifest.name}:{line_no}"
        rid, label, group = row["id"], row["label"], row["group"]
        if (
            not isinstance(rid, str)
            or not rid
            or rid in ids
            or label not in CLASSES
            or not isinstance(group, str)
            or not group
        ):
            raise ValueError(f"{prefix}: invalid/duplicate id, label or group")
        ids.add(rid)
        origin = row.get("origin", "real")
        allowed = {"demo"} if demo else {"real"}
        if origin not in allowed:
            raise ValueError(f"{prefix}: expected original input with origin in {allowed}")
        split = row.get("split")
        if not unassigned and split not in {"train", "val", "test"}:
            raise ValueError(f"{prefix}: split must be train, val or test")
        path = (manifest.parent / row["image"]).resolve()
        if path not in file_hashes:
            with Image.open(path) as im:
                dims = im.size
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            file_hashes[path] = (digest.hexdigest(), dims)
        fingerprint, (w, h) = file_hashes[path]
        box = row.get("box", [0, 0, w, h])
        if (
            len(box) != 4
            or any(type(n) is not int for n in box)
            or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)
        ):
            raise ValueError(f"{prefix}: invalid pixel crop")
        # The same frame under a second group name would defeat group splitting.
        if file_splits.setdefault(fingerprint, group) != group:
            raise ValueError(f"{prefix}: one frame belongs to two groups")
        if not unassigned:
            if (
                group_splits.setdefault(group, split) != split
                or content_splits.setdefault(fingerprint, split) != split
            ):
                raise ValueError(f"{prefix}: frame or group crosses split boundaries")
        edge_path = (manifest.parent / row["edge_mask"]).resolve() if row.get("edge_mask") else None
        rows.append(
            {
                **row,
                "_path": path,
                "_box": box,
                "_label": CLASSES.index(label),
                "_hash": fingerprint,
                "_edge_path": edge_path,
            }
        )
    if not rows:
        raise ValueError("Empty input manifest")
    return rows


def assign_groups(rows, seed, ratios=(0.81, 0.10, 0.09)):
    """Greedy seeded assignment by group size, keeping at least one group per set."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    if len(groups) < 3:
        raise ValueError("A three-way independent split needs at least three groups")
    rng = np.random.default_rng(seed)
    ordered = list(groups)
    rng.shuffle(ordered)
    ordered.sort(key=lambda g: -len(groups[g]))
    target = np.array(ratios) * len(rows)
    counts = np.zeros(3)
    assignment = {}
    for i, group in enumerate(ordered):
        empty = np.flatnonzero(counts == 0)
        if len(ordered) - i == len(empty):
            index = int(empty[0])
        else:
            index = int(np.argmax(target - counts))
        counts[index] += len(groups[group])
        assignment[group] = ("train", "val", "test")[index]
    return assignment


def read_image(row, size):
    with Image.open(row["_path"]) as im:
        crop = im.convert("RGB").crop(row["_box"]).resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(crop)).permute(2, 0, 1).float().div_(255)


def as_image(tensor):
    a = tensor.detach().clamp(0, 1).mul(255).round().byte().cpu()
    if a.shape[0] == 1:
        return Image.fromarray(a[0].numpy(), "L")
    return Image.fromarray(a.permute(1, 2, 0).numpy(), "RGB")


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def count_labels(rows):
    return {label: sum(r["label"] == label for r in rows) for label in CLASSES}


def epoch_batches(n, batch, steps, rng):
    """Shuffled cycles across a fixed number of optimizer updates."""
    steps = steps or math.ceil(n / batch)
    order = []
    for _ in range(steps):
        while len(order) < batch:
            order.extend(rng.permutation(n).tolist())
        yield order[:batch]
        del order[:batch]

