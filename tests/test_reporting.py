"""NumPy-only reporting tests using temporary synthetic fixtures."""

import csv
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from scdiffaug import CLASSES
from scdiffaug.metrics import metrics
from tools._reporting import EvidenceError, manifest_status, read_json, write_json
from tools.audit_labels import COLUMNS, make_template, summarize
from tools.export_results import build_report, validate_run, write_report
from tools.preflight import ROOT, config_checks, preflight
from tools.prepare_release import prepare


def fixture_run(folder, seeds=(17, 29), methods=("B0", "G4"), demo=False):
    """Exercise file validation with artificial predictions, not measured outcomes."""
    folder.mkdir()
    write_json(folder / "run.json", {
        "config": {"profile": "test_fixture_only", "prior_checkpoint": "/private/checkpoint.pt"},
        "seeds": list(seeds), "methods": list(methods), "demo": demo,
    })
    y = np.tile(np.arange(5), 2)
    probabilities = np.eye(5)[y] * 0.8 + 0.04
    partition = "demo_validation" if demo else "real_test"
    records = [{"id": f"private-image-{i:03d}", "group": f"private-tower-{i // 5}",
                "label": CLASSES[int(label)], "probabilities": p.tolist()}
               for i, (label, p) in enumerate(zip(y, probabilities))]
    report = metrics(y, probabilities)
    for seed in seeds:
        for method in methods:
            dest = folder / f"seed-{seed}" / method
            dest.mkdir(parents=True)
            added = 0 if method == "B0" else 6
            original = {c: 10 for c in CLASSES}
            augmented = {c: original[c] + (2 if added and c in {"zc", "ps", "zxst"} else 0) for c in CLASSES}
            summary = {"seed": seed, "method": method, "partition": partition,
                       "requested_additions": added, "accepted": added, "budget_met": True,
                       "original_counts": original, "augmented_counts": augmented,
                       "validation_counts": {c: 2 for c in CLASSES}, "test_counts": {c: 2 for c in CLASSES},
                       "classifier_updates": 2, "mAP": report["mAP"], "macro_F1": report["macro_F1"]}
            write_json(dest / "summary.json", summary)
            write_json(dest / "metrics.json", {"partition": partition, "metrics": report})
            write_json(dest / "predictions.json", records)
    return folder


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = fixture_run(self.root / "run")

    def tearDown(self):
        self.temporary.cleanup()

    def alter(self, relative, function):
        path = self.run / relative
        obj = read_json(path)
        function(obj)
        write_json(path, obj)

    def test_full_per_class_reporting_and_paired_statistics(self):
        checked = validate_run(self.run, [17, 29])
        report = build_report(checked, "B0", draws=8, stats_seed=7)
        self.assertFalse(report["paper_complete"])
        self.assertFalse(report["experimental_claims_verified"])
        self.assertTrue(report["requested_scope_complete"])
        self.assertEqual(report["aggregate"]["G4"]["metrics"]["mAP"]["mean"], 1)
        self.assertEqual(report["aggregate"]["G4"]["metrics"]["mAP"]["sd"], 0)
        for cls in CLASSES:
            for metric in ("ap", "precision", "recall", "f1"):
                self.assertIn(f"{cls}.{metric}", report["per_seed"]["G4"]["17"]["metrics"])
        paired = report["paired_comparisons"]["G4"]["across_seeds"]
        self.assertEqual(paired["paired_permutation_p"]["mAP"], 1)
        self.assertEqual(paired["paired_bootstrap_p"]["mAP"], 1)
        self.assertEqual(paired["intervals"]["mAP"]["ci95"], [0, 0])
        out = self.root / "report"
        write_report(report, out)
        self.assertEqual(len(list(out.glob("*.csv"))), 4)

    def test_explicit_seed_subset_is_rejected(self):
        with self.assertRaisesRegex(EvidenceError, "complete seed set"):
            validate_run(self.run, [17])

    def test_missing_seed_is_not_silently_dropped(self):
        shutil.rmtree(self.run / "seed-29")
        with self.assertRaisesRegex(EvidenceError, "Missing required"):
            validate_run(self.run, [17, 29])

    def test_unmet_budget_is_error(self):
        self.alter("seed-29/G4/summary.json", lambda r: r.update(accepted=5, budget_met=False))
        with self.assertRaisesRegex(EvidenceError, "budget was not met"):
            validate_run(self.run, [17, 29])

    def test_unequal_target_class_budget_is_error(self):
        def change(r):
            r["augmented_counts"]["zc"] -= 1
            r["augmented_counts"]["ps"] += 1
        self.alter("seed-29/G4/summary.json", change)
        with self.assertRaisesRegex(EvidenceError, "unequal accepted counts per target class"):
            validate_run(self.run, [17, 29])

    def test_partition_and_demo_are_explicit(self):
        self.alter("seed-17/G4/metrics.json", lambda r: r.update(partition="demo_validation"))
        with self.assertRaisesRegex(EvidenceError, "partition=real_test"):
            validate_run(self.run, [17, 29])
        other = fixture_run(self.root / "demo", seeds=(17,), demo=True)
        with self.assertRaisesRegex(EvidenceError, "mode mismatch"):
            validate_run(other, [17])
        report = build_report(validate_run(other, [17], demo=True), "B0", draws=0, demo=True)
        self.assertEqual(report["mode"], "demo_smoke_artifacts")
        self.assertFalse(report["paper_complete"])

    def test_identity_alignment_and_fingerprint(self):
        self.alter("seed-29/G4/predictions.json", lambda r: r[0].update(group="other-tower"))
        with self.assertRaisesRegex(EvidenceError, "fingerprint differs"):
            validate_run(self.run, [17, 29])

    def test_stale_stored_metrics_are_rejected(self):
        self.alter("seed-17/G4/metrics.json", lambda r: r["metrics"].update(mAP=0.5))
        with self.assertRaisesRegex(EvidenceError, "differs from prediction-derived"):
            validate_run(self.run, [17, 29])

    def test_invalid_probabilities_are_rejected(self):
        self.alter("seed-17/G4/predictions.json", lambda r: r[0].update(probabilities=[1, 1, 1, 1, 1]))
        with self.assertRaisesRegex(EvidenceError, "summing to 1"):
            validate_run(self.run, [17, 29])

    def test_numerical_release_removes_private_identifiers_and_is_replayable(self):
        report_dir = self.root / "reports"
        report = build_report(validate_run(self.run, [17, 29]), "B0", draws=3)
        write_report(report, report_dir)
        archive = self.root / "evidence.zip"
        prepare(self.run, report_dir, archive)
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            self.assertFalse(any(n.endswith((".png", ".jpg", ".pt")) for n in names))
            content = "\n".join(z.read(n).decode("utf-8") for n in names)
            self.assertNotIn("private-image-", content)
            self.assertNotIn("private-tower-", content)
            self.assertNotIn("/private/", content)
            z.extractall(self.root / "public")
        validated = validate_run(self.root / "public/run", [17, 29])
        public_report = read_json(self.root / "public/reports/results.json")
        self.assertEqual(public_report["input_artifact_sha256"], validated["input_artifact_sha256"])
        self.assertEqual(public_report["evaluation_identity_sha256"], validated["fingerprint"])


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def observations(self, missing=False):
        path = self.root / "observations.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for i, (a, b) in enumerate(zip([1, 1, 0, 0], [1, 0, 1, 0])):
                writer.writerow({"record_type": "observation", "image_id": f"test{i}", "target_class": "ps",
                                 "rater1_label_correct": a, "rater2_label_correct": "" if missing and i == 0 else b,
                                 "rater1_structure_plausible": 1, "rater2_structure_plausible": 1})
        return path

    def test_empty_template_never_counts_as_completed_audit(self):
        path = self.root / "template.csv"
        make_template(path)
        report = summarize(path)
        self.assertFalse(report["audit_complete"])
        self.assertEqual(report["rows"], 0)
        self.assertIsNone(report["criteria"]["label_correct"]["cohen_kappa"])

    def test_observed_rates_kappa_and_degenerate_agreement(self):
        report = summarize(self.observations(), {"ps": 4})
        self.assertTrue(report["audit_complete"])
        self.assertEqual(report["criteria"]["label_correct"]["cohen_kappa"], 0)
        self.assertEqual(report["criteria"]["label_correct"]["both_raters_positive_rate"], 0.25)
        self.assertIsNone(report["criteria"]["structure_plausible"]["cohen_kappa"])

    def test_missing_rating_is_counted_and_incomplete(self):
        report = summarize(self.observations(missing=True))
        self.assertFalse(report["audit_complete"])
        self.assertEqual(report["missing_required_ratings"], 1)
        self.assertEqual(report["criteria"]["label_correct"]["paired_count"], 3)

    def test_expected_sample_count_is_not_fabricated(self):
        report = summarize(self.observations(), {"ps": 100})
        self.assertFalse(report["audit_complete"])
        self.assertEqual(report["expected_count_mismatches"]["ps"]["observed"], 4)

    def candidate_csv(self, directory, items):
        """Encoded-byte fixtures only; the sampler hashes but does not decode them."""
        directory.mkdir(parents=True)
        path = directory / "audit.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "target", "decision", "route", "quality"])
            writer.writeheader()
            for i, (target, identity) in enumerate(items):
                image = directory / f"candidate-{i}.png"
                image.write_bytes(f"artificial encoded fixture {identity}".encode())
                writer.writerow({"image": image.name, "target": target, "decision": "accepted",
                                 "route": "secret-route", "quality": 0.75})
        return path

    def test_stratified_audit_sample_reproducible_and_separately_blinded(self):
        first = self.candidate_csv(self.root / "seed-17/G4", [
            ("ps", "ps-0"), ("ps", "ps-1"), ("zxst", "zxst-0"), ("zxst", "zxst-1")])
        second = self.candidate_csv(self.root / "seed-29/G4", [
            ("ps", "ps-2"), ("ps", "ps-3"), ("zxst", "zxst-2"), ("zxst", "zxst-3"),
            ("ps", "ps-0")])  # An encoded-image duplicate under a different path.
        a, b = self.root / "blind_a.csv", self.root / "blind_b.csv"
        self.assertEqual(make_template(a, [first, second], seed=17, counts={"ps": 2, "zxst": 2}), 4)
        self.assertEqual(make_template(b, [second, first], seed=17, counts={"zxst": 2, "ps": 2}), 4)
        self.assertEqual(a.read_text(), b.read_text())
        mapping_a = read_json(self.root / "blind_a_private_mapping.json")
        mapping_b = read_json(self.root / "blind_b_private_mapping.json")
        identities = [r["image_sha256"] for r in mapping_a["images"]]
        self.assertEqual(identities, [r["image_sha256"] for r in mapping_b["images"]])
        self.assertEqual(len(set(identities)), 4)
        self.assertEqual(mapping_a["selection"]["duplicate_records_removed"], 1)
        self.assertEqual(mapping_a["selection"]["available_unique_per_class"], {"ps": 4, "zxst": 4})
        self.assertTrue(mapping_a["blinding"]["target_class_visible"])
        with a.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(not r["candidate_ref"] for r in rows))
        self.assertEqual(sum(r["target_class"] == "ps" for r in rows), 2)
        self.assertNotIn("secret-route", a.read_text())
        self.assertNotIn("seed-17", a.read_text())
        self.assertFalse(summarize(a)["audit_complete"])

    def test_audit_sample_shortage_fails_without_duplicate_padding_or_output(self):
        candidate = self.candidate_csv(self.root / "source", [
            ("ps", "same-image"), ("ps", "same-image"), ("ps", "same-image")])
        out = self.root / "blind.csv"
        with self.assertRaisesRegex(EvidenceError, "Only 1 unique accepted ps"):
            make_template(out, candidate, seed=17, counts={"ps": 2})
        self.assertFalse(out.exists())
        self.assertFalse((self.root / "blind_private_mapping.json").exists())


class PreflightTests(unittest.TestCase):
    def test_default_preflight_never_verifies_experiments(self):
        report = preflight(ROOT / "configs/paper.json")
        self.assertFalse(report["paper_complete"])
        self.assertFalse(report["experimental_claims_verified"])
        self.assertEqual(report["experiment_evidence_status"], "not_verified")

    def test_unrecognized_generation_class_rejected(self):
        cfg = read_json(ROOT / "configs/paper.json")
        cfg["synthetic_ratios"]["unknown"] = 1
        self.assertTrue(any("unsupported generation targets" in x for x in config_checks(cfg)))

    def test_manifest_frame_hashes_detect_cross_group_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.png").write_bytes(b"same synthetic fixture bytes")
            (root / "b.png").write_bytes(b"same synthetic fixture bytes")
            rows = [{"id": "a", "image": "a.png", "group": "tower-a", "label": "zc", "split": "train"},
                    {"id": "b", "image": "b.png", "group": "tower-b", "label": "ps", "split": "test"}]
            path = root / "input.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(EvidenceError, "identical frame crosses"):
                manifest_status(path, hash_images=True)


if __name__ == "__main__":
    unittest.main()
