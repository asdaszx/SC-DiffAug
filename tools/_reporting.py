"""Lightweight validation helpers. Importing this module never imports PyTorch."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

CLASSES = ("zc", "ps", "wh", "zxqs", "zxst")


class EvidenceError(ValueError):
    """An artifact is missing, inconsistent, or unsuitable for the requested report."""


def read_json(path):
    path = Path(path)
    if not path.is_file():
        raise EvidenceError(f"Missing required artifact: {path}")
    try:
        return json.loads(
            path.read_text(encoding="utf-8-sig"),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    except (ValueError, UnicodeError) as exc:
        raise EvidenceError(f"Invalid finite JSON in {path}: {exc}") from exc


def write_json(path, value):
    """Atomically replace a report; callers validate all inputs before writing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        f.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity_fingerprint(keys):
    """Fingerprint evaluation identities/labels/groups, not source image pixels."""
    payload = json.dumps(sorted([list(k) for k in keys]), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def count_map(value, name):
    if not isinstance(value, dict) or set(value) != set(CLASSES):
        raise EvidenceError(f"{name} must provide exactly the five class counts {CLASSES}")
    if any(type(v) is not int or v < 0 for v in value.values()):
        raise EvidenceError(f"{name} counts must be nonnegative integers")
    return value


def load_predictions(path):
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise EvidenceError(f"{path}: expected nonempty prediction records")
    seen, parsed = set(), []
    for row in rows:
        if not isinstance(row, dict):
            raise EvidenceError(f"{path}: prediction must be an object")
        rid, label, group = (row.get(k) for k in ("id", "label", "group"))
        if not isinstance(rid, str) or not rid or rid in seen:
            raise EvidenceError(f"{path}: empty, duplicate, or invalid prediction id")
        if label not in CLASSES or not isinstance(group, str) or not group:
            raise EvidenceError(f"{path}: unknown label or empty group")
        seen.add(rid)
        try:
            prob = np.asarray(row["probabilities"], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise EvidenceError(f"{path}: invalid probabilities for {rid}") from exc
        if (prob.shape != (5,) or not np.isfinite(prob).all() or
                (prob < 0).any() or (prob > 1).any() or not np.isclose(prob.sum(), 1, atol=1e-5)):
            raise EvidenceError(f"{path}: probabilities for {rid} must be five finite values summing to 1")
        parsed.append(((rid, label, group), prob))
    parsed.sort(key=lambda item: item[0][0])
    keys = [item[0] for item in parsed]
    return keys, np.array([CLASSES.index(k[1]) for k in keys]), np.stack([p for _, p in parsed])


def manifest_status(path, *, demo=False, hash_images=False):
    """Validate metadata and optionally file hashes, without decoding private images."""
    path = Path(path).resolve()
    if not path.is_file():
        raise EvidenceError(f"Missing manifest: {path}")
    ids, groups, frames, hashes, keys = set(), {}, {}, {}, []
    counts = {split: {c: 0 for c in CLASSES} for split in ("train", "val", "test")}
    group_sets = {split: set() for split in counts}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            rid, label, group, split = (row[k] for k in ("id", "label", "group", "split"))
            image = row["image"]
        except (ValueError, KeyError, TypeError) as exc:
            raise EvidenceError(f"Manifest line {number}: missing/invalid fields") from exc
        if not isinstance(rid, str) or not rid or rid in ids:
            raise EvidenceError(f"Manifest line {number}: duplicate/invalid id")
        if label not in CLASSES or split not in counts or not isinstance(group, str) or not group:
            raise EvidenceError(f"Manifest line {number}: unknown class/split or invalid group")
        if row.get("origin", "real") != ("demo" if demo else "real"):
            raise EvidenceError(f"Manifest line {number}: origin is inconsistent with the requested mode")
        if not isinstance(image, str) or not image:
            raise EvidenceError(f"Manifest line {number}: invalid image path")
        ids.add(rid)
        if groups.setdefault(group, split) != split:
            raise EvidenceError(f"Manifest line {number}: acquisition group crosses split boundaries")
        image_path = (path.parent / image).resolve()
        frame_key = image_path.as_posix()
        if hash_images:
            if not image_path.is_file():
                raise EvidenceError(f"Manifest line {number}: source image is missing")
            if frame_key not in hashes:
                hashes[frame_key] = sha256_file(image_path)
            frame_key = hashes[frame_key]
        if frames.setdefault(frame_key, (group, split)) != (group, split):
            raise EvidenceError(f"Manifest line {number}: identical frame crosses groups or splits")
        box = row.get("box")
        if box is not None and (not isinstance(box, list) or len(box) != 4 or
                any(type(x) is not int for x in box) or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])):
            raise EvidenceError(f"Manifest line {number}: box must be valid integer pixel coordinates")
        geometry = row.get("geometry", {})
        if not isinstance(geometry, dict):
            raise EvidenceError(f"Manifest line {number}: geometry must be an object")
        for name in ("wire", "wire_guide", "wire_target", "wire_roi", "break_roi", "repair_wire", "repair_roi"):
            if name in geometry and geometry[name]:
                points = np.asarray(geometry[name], dtype=float)
                if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
                        or (points < 0).any() or (points > 1).any()):
                    raise EvidenceError(f"Manifest line {number}: {name} needs crop-relative [0,1] coordinates")
        for name in ("contours", "break_target", "repair_contours"):
            if name in geometry:
                if not isinstance(geometry[name], list):
                    raise EvidenceError(f"Manifest line {number}: {name} must be a list of polygons")
                for polygon in geometry[name]:
                    points = np.asarray(polygon, dtype=float)
                    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                            or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any()):
                        raise EvidenceError(f"Manifest line {number}: invalid crop-relative {name} polygon")
        counts[split][label] += 1
        group_sets[split].add(group)
        if split == ("val" if demo else "test"):
            keys.append((rid, label, group))
    if not ids:
        raise EvidenceError("Manifest is empty")
    needed = ("train", "val") if demo else ("train", "val", "test")
    if any(not group_sets[s] for s in needed):
        raise EvidenceError(f"Manifest requires nonempty {needed} partitions")
    return {
        "rows": len(ids), "counts": counts,
        "groups_per_split": {s: len(g) for s, g in group_sets.items()},
        "group_ids_disjoint": True, "frame_hashes_checked": hash_images,
        "unique_frames": len(frames), "manifest_sha256": sha256_file(path),
        "evaluation_identity_sha256": identity_fingerprint(keys),
        "evaluation_identity_scope": "sample ID, target class and acquisition group",
    }


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
