"""Create unfilled expert-audit templates or summarize actual two-rater observations."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._reporting import CLASSES, EvidenceError, sha256_file, write_json

CRITERIA = ("label_correct", "structure_plausible")
RATING_COLUMNS = tuple(f"rater{r}_{criterion}" for criterion in CRITERIA for r in (1, 2))
COLUMNS = ("record_type", "image_id", "target_class", "candidate_ref", *RATING_COLUMNS,
           "adjudicated_label_correct", "adjudicated_structure_plausible", "notes")


def binary(value, location):
    value = "" if value is None else str(value).strip()
    if value == "":
        return None
    if value not in {"0", "1"}:
        raise EvidenceError(f"{location}: use 0, 1, or blank; do not enter confidence scores")
    return int(value)


def agreement(first, second):
    pairs = [(a, b) for a, b in zip(first, second) if a is not None and b is not None]
    if not pairs:
        return {"paired_count": 0, "observed_agreement": None, "expected_agreement": None,
                "cohen_kappa": None, "kappa_undefined_reason": "No complete rater pairs"}
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    p1, p2 = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    expected = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {"paired_count": n, "observed_agreement": observed, "expected_agreement": expected,
            "cohen_kappa": kappa,
            "kappa_undefined_reason": None if kappa is not None else "Both raters use one identical category exclusively"}


def _criterion(rows, criterion):
    first, second, adjudicated = [], [], []
    for number, row in enumerate(rows, 2):
        actual = row["record_type"] == "observation"
        ratings = [binary(row.get(f"rater{r}_{criterion}"), f"row {number}, rater{r}_{criterion}") for r in (1, 2)]
        first.append(ratings[0] if actual else None)
        second.append(ratings[1] if actual else None)
        value = binary(row.get(f"adjudicated_{criterion}"), f"row {number}, adjudicated_{criterion}")
        adjudicated.append(value if actual else None)
    out = agreement(first, second)
    for r, values in enumerate((first, second), 1):
        observed = [v for v in values if v is not None]
        out[f"rater{r}"] = {"rated": len(observed), "missing": len(rows) - len(observed),
                            "positive": sum(observed),
                            "positive_rate": sum(observed) / len(observed) if observed else None}
    paired = [(a, b) for a, b in zip(first, second) if a is not None and b is not None]
    out["both_raters_positive"] = sum(a == b == 1 for a, b in paired)
    out["both_raters_positive_rate"] = out["both_raters_positive"] / len(paired) if paired else None
    out["disagreements"] = sum(a != b for a, b in paired)
    rated = [v for v in adjudicated if v is not None]
    out["adjudicated"] = {"rated": len(rated), "missing": len(rows) - len(rated),
                          "positive": sum(rated), "positive_rate": sum(rated) / len(rated) if rated else None}
    return out


def summarize(path, expected_counts=None):
    path = Path(path)
    if not path.is_file():
        raise EvidenceError(f"Missing audit observations: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"record_type", "image_id", "target_class", *RATING_COLUMNS}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise EvidenceError("Audit CSV is missing required identity, type, or two-rater columns")
        rows = list(reader)
    ids = set()
    for row in rows:
        if row.get("record_type") not in {"template", "observation"}:
            raise EvidenceError("Each audit row must identify record_type=template or observation")
        rid = row.get("image_id")
        if not rid or rid in ids:
            raise EvidenceError("Each audit image requires a unique nonempty image_id")
        if row.get("target_class") not in CLASSES:
            raise EvidenceError("Unknown target_class in audit observations")
        ids.add(rid)
    counts = {c: sum(r["target_class"] == c for r in rows) for c in CLASSES}
    criteria = {criterion: _criterion(rows, criterion) for criterion in CRITERIA}
    template_rows = sum(r["record_type"] == "template" for r in rows)
    missing = sum(info[f"rater{r}"]["missing"] for info in criteria.values() for r in (1, 2))
    expected_counts = expected_counts or {}
    if any(c not in CLASSES or type(v) is not int or v < 1 for c, v in expected_counts.items()):
        raise EvidenceError("Expected class counts must be positive integers for recognized classes")
    mismatch = {c: {"expected": n, "observed": counts[c]} for c, n in expected_counts.items() if counts[c] != n}
    complete = bool(rows) and not template_rows and missing == 0 and not mismatch
    return {
        "schema_version": 1, "artifact_type": "expert_audit_summary", "input_sha256": sha256_file(path),
        "status": "observations_complete" if complete else "incomplete",
        "audit_complete": complete, "paper_complete": False, "experimental_claims_verified": False,
        "rows": len(rows), "observation_rows": len(rows) - template_rows, "template_rows": template_rows,
        "missing_required_ratings": missing, "class_counts": counts, "expected_count_mismatches": mismatch,
        "rate_conventions": "Per-rater rates use that rater's observed ratings; joint acceptance requires both raters to mark 1. Adjudication is reported separately and never imputed.",
        "criteria": criteria,
        "per_class": {c: {criterion: _criterion([r for r in rows if r["target_class"] == c], criterion)
                          for criterion in CRITERIA} for c in CLASSES if counts[c]},
        "rating_source": "Two independent binary ratings per criterion, with optional adjudication.",
    }


def parse_counts(tokens):
    counts = {}
    for token in tokens:
        try:
            cls, raw = token.split("=", 1)
            count = int(raw)
        except (ValueError, AttributeError) as exc:
            raise EvidenceError("Counts must use CLASS=POSITIVE_INTEGER") from exc
        if cls in counts or cls not in CLASSES or count < 1:
            raise EvidenceError("Counts need unique recognized classes and positive integers")
        counts[cls] = count
    return counts


def _candidate_pool(paths, classes):
    """Resolve every source and deduplicate identical encoded images across runs."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    resolved = sorted({Path(path).resolve() for path in paths})
    unique, sources, accepted_records = {}, [], 0
    file_hashes = {}
    for path in resolved:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"image", "target", "decision"} <= set(reader.fieldnames or []):
                raise EvidenceError(f"{path}: candidate audit.csv needs image, target, and decision")
            for row_number, row in enumerate(reader, 2):
                if row["decision"] != "accepted" or row["target"] not in classes:
                    continue
                if not row["image"]:
                    raise EvidenceError(f"{path}:{row_number}: accepted candidate has no image reference")
                image = (path.parent / row["image"]).resolve()
                if not image.is_file():
                    raise EvidenceError(f"{path}:{row_number}: candidate image is missing: {image}")
                if image not in file_hashes:
                    file_hashes[image] = sha256_file(image)
                digest = file_hashes[image]
                source = {"audit_csv": str(path), "csv_row": row_number,
                          "image_path": str(image), "source_record": row}
                if digest in unique:
                    if unique[digest]["target"] != row["target"]:
                        raise EvidenceError("Identical candidate image has conflicting target labels in the source logs")
                    unique[digest]["source_records"].append(source)
                else:
                    unique[digest] = {"target": row["target"], "image_sha256": digest,
                                      "image_path": str(image), "source_records": [source]}
                accepted_records += 1
        sources.append({"audit_csv": str(path), "sha256": sha256_file(path)})
    pool = [unique[key] for key in sorted(unique)]
    return pool, sources, accepted_records - len(pool)


def make_template(out, candidates=None, per_class=0, classes=("ps", "zxst"), seed=17,
                  *, counts=None, mapping_out=None):
    out = Path(out)
    if out.exists():
        raise EvidenceError("Template destination already exists; choose a new file")
    if per_class < 0 or not classes or any(c not in CLASSES for c in classes) or len(set(classes)) != len(classes):
        raise EvidenceError("Invalid audit sampling classes or per-class count")
    if counts is not None:
        if per_class:
            raise EvidenceError("Use --counts or --per-class, not both")
        if (not counts or any(c not in CLASSES or type(n) is not int or n < 1 for c, n in counts.items())):
            raise EvidenceError("Counts need recognized classes and positive integers")
        classes = tuple(sorted(counts))
    selected, private_mapping = [], None
    if candidates:
        mapping_out = Path(mapping_out) if mapping_out else out.with_name(out.stem + "_private_mapping.json")
        if mapping_out.resolve() == out.resolve() or mapping_out.exists():
            raise EvidenceError("Private mapping needs a separate new destination")
        pool, sources, duplicates = _candidate_pool(candidates, classes)
        rng = random.Random(seed)
        available, requested = {}, {}
        for cls in sorted(classes):
            subset = [r for r in pool if r["target"] == cls]
            available[cls] = len(subset)
            target_count = counts[cls] if counts is not None else (per_class or len(subset))
            requested[cls] = target_count
            if len(subset) < target_count:
                raise EvidenceError(f"Only {len(subset)} unique accepted {cls} candidates; cannot sample {target_count} without replacement")
            selected.extend(rng.sample(subset, target_count))
        rng.shuffle(selected)
        private_mapping = {
            "schema_version": 1, "artifact_type": "private_audit_sample_mapping",
            "do_not_share_with_raters": True, "audit_complete": False,
            "selection": {"seed": seed, "sampling": "stratified without replacement, then shuffled",
                          "deduplication": "SHA-256 of encoded candidate image files; not perceptual near-duplicate detection",
                          "duplicate_records_removed": duplicates, "available_unique_per_class": available,
                          "requested_per_class": requested},
            "blinding": {"hidden": ["method", "generation route", "source run/seed", "acceptance scores", "original paths"],
                         "target_class_visible": True,
                         "target_visibility_reason": "Binary label_correct assesses consistency with the disclosed intended class; this is not target-label-blind diagnosis."},
            "candidate_csv_sources": sources,
            "images": [{"image_id": f"audit-{index:06d}", **candidate}
                       for index, candidate in enumerate(selected, 1)],
        }
    elif per_class or counts is not None or mapping_out is not None:
        raise EvidenceError("Sampling counts need a candidate audit.csv; no image identities are invented")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for index, candidate in enumerate(selected, 1):
            writer.writerow({"record_type": "template", "image_id": f"audit-{index:06d}",
                             "target_class": candidate["target"], "candidate_ref": ""})
    if private_mapping is not None:
        try:
            mapping_out.parent.mkdir(parents=True, exist_ok=True)
            with mapping_out.open("x", encoding="utf-8") as stream:
                json.dump(private_mapping, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
        except OSError:
            # Do not leave a blind sample that has lost its image lookup mapping.
            out.unlink(missing_ok=True)
            raise
    return len(selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    template = subs.add_parser("template", help="Create blank ratings; this is not an audit result")
    template.add_argument("--out", type=Path, required=True)
    template.add_argument("--candidates", type=Path, nargs="+", help="One or more source audit.csv files")
    template.add_argument("--per-class", type=int, default=0, help="0 keeps all eligible accepted candidates")
    template.add_argument("--counts", nargs="+", metavar="CLASS=COUNT", help="Exact class-stratified counts, sampled without replacement")
    template.add_argument("--classes", nargs="+", default=["ps", "zxst"])
    template.add_argument("--seed", type=int, default=17)
    template.add_argument("--mapping-out", type=Path, help="Private coordinator-only mapping; defaults beside the blind CSV")
    summary = subs.add_parser("summarize")
    summary.add_argument("--input", type=Path, required=True)
    summary.add_argument("--out", type=Path, required=True)
    summary.add_argument("--expected-per-class", nargs="*", default=[], metavar="CLASS=COUNT")
    args = p.parse_args()
    try:
        if args.command == "template":
            counts = parse_counts(args.counts) if args.counts is not None else None
            n = make_template(args.out, args.candidates, args.per_class, args.classes, args.seed,
                              counts=counts, mapping_out=args.mapping_out)
            print(f"Created unfilled template with {n} candidate rows; no audit observations were created.")
            if args.candidates:
                mapping = args.mapping_out or args.out.with_name(args.out.stem + "_private_mapping.json")
                print(f"Coordinator-only image mapping: {mapping}; do not give it to raters or publish it.")
        else:
            expected = parse_counts(args.expected_per_class)
            report = summarize(args.input, expected)
            write_json(args.out, report)
            if not report["audit_complete"]:
                p.exit(2, f"INCOMPLETE: {report['rows']} rows; {report['missing_required_ratings']} missing ratings; report saved.\n")
            print(f"Saved the two-rater summary to {args.out}")
    except (EvidenceError, OSError, ValueError) as exc:
        p.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
