"""Budget, split, independent-filter and fixed-pool tests with generated fixtures."""

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from scdiffaug import CLASSES
from scdiffaug.__main__ import load_config
from scdiffaug.experiment import aggregate_results, data_protocol, generator_group, generator_settings, method_level, run_seed, synthesize
from scdiffaug.fixed_pool import load_fixed_pool, run_fixed_pool
from scdiffaug.metrics import metrics
from scdiffaug.routing import ROUTES, class_budgets, confusion, plan


def annotation_rows():
    polygon = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    line = [[0.2, 0.5], [0.5, 0.6], [0.8, 0.5]]
    return [
        {
            "id": label, "label": label, "group": "training", "split": "train",
            "geometry": {"contours": [polygon], "break_roi": polygon, "wire": line,
                         "wire_guide": line, "repair_roi": polygon,
                         "repair_contours": [polygon], "repair_wire": line},
        }
        for label in CLASSES
    ]


def fixture_pool(root):
    rng = np.random.default_rng(8)
    originals = []
    for partition in ("train", "val", "test"):
        for index, label in enumerate(CLASSES):
            path = root / f"{partition}-{label}.png"
            Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(path)
            originals.append({
                "id": f"{partition}-{label}", "label": label, "_label": index,
                "group": f"test-{index % 2}" if partition == "test" else partition,
                "split": partition, "origin": "demo",
                "_path": path, "_box": [0, 0, 32, 32],
                "_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    accepted = []
    for label in ("zc", "ps", "zxst"):
        source = next(row for row in originals if row["id"] == f"train-{label}")
        path = root / f"accepted-{label}.png"
        Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(path)
        accepted.append({
            "id": f"accepted-{label}", "image": path.name, "label": label,
            "group": source["group"], "source_id": source["id"],
            "source_frame_sha256": source["_hash"], "source_box": source["_box"],
            "split": "train", "origin": "synthetic", "accepted": True,
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    manifest = root / "accepted.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in accepted))
    return originals, accepted, manifest


class ExperimentControls(unittest.TestCase):
    def config(self):
        cfg = load_config(demo=True)
        cfg.update(
            synthetic_ratios={}, synthetic_counts={"zc": 1, "ps": 1, "zxst": 1},
            strict_budget=True, image_size=32, backbone="tiny", imagenet_init=False,
            classifier_epochs=1, freeze_epochs=0, classifier_steps_per_epoch=1,
            bootstrap_draws=0, cpu_threads=1, save_checkpoints=False,
        )
        return cfg

    def test_ratios_use_original_class_counts_with_absolute_override(self):
        rows = [{"label": label} for label, count in (("zc", 10), ("ps", 3), ("zxst", 7)) for _ in range(count)]
        cfg = load_config()
        cfg["synthetic_counts"] = {"ps": 8}
        self.assertEqual(class_budgets(rows, cfg), {"zc": 2, "ps": 8, "zxst": 7})

    def test_confusion_changes_routes_but_never_target_class_budgets(self):
        rows = annotation_rows()
        matrix = np.eye(5) * 30
        matrix[0, 1] = 70
        norm, rivals = confusion(matrix, 0.05)
        budget = {"zc": 12, "ps": 27, "zxst": 19}
        for aware in (False, True):
            _, quotas, _ = plan(rows, norm, rivals, budget, np.random.default_rng(7), aware, 0.05)
            totals = Counter()
            for route, count in quotas.items():
                totals[ROUTES[route][1]] += count
            self.assertEqual(dict(totals), budget)
            self.assertEqual(len(quotas), 7)

    def test_normal_repair_requires_explicit_normal_targets(self):
        rows = annotation_rows()
        for row in rows:
            row["geometry"].pop("repair_contours")
        norm, rivals = confusion(np.eye(5), 0.05)
        with self.assertRaisesRegex(ValueError, "repair_contours"):
            plan(rows, norm, rivals, {"zc": 2}, np.random.default_rng(7), True, 0.05)

    def test_standard_controlnet_has_diffusion_only_loss_and_no_confusion_or_filter(self):
        cfg = self.config()
        with self.assertRaisesRegex(ValueError, "sd15_controlnet"):
            generator_settings("SDControlNet", cfg)
        cfg["generator_backend"] = "sd15_controlnet"
        original_weights = copy.deepcopy(cfg["loss_weights"])
        effective, level = generator_settings("SDControlNet", cfg)
        self.assertEqual(level, 2)
        self.assertEqual(method_level("SDControlNet"), 2)
        self.assertEqual(generator_group("SDControlNet"), "SDControlNet")
        self.assertEqual(effective["loss_weights"]["diff"], 1)
        self.assertEqual(effective["mask_weight"], 0)
        self.assertTrue(all(value == 0 for key, value in effective["loss_weights"].items() if key != "diff"))
        self.assertEqual(cfg["loss_weights"], original_weights)
        with tempfile.TemporaryDirectory() as td, \
             patch("scdiffaug.experiment.plan", return_value=({}, {}, {})) as routing, \
             patch("scdiffaug.experiment.QualityFilter") as selector:
            synthesize([], "SDControlNet", cfg, {"zc": 0, "ps": 0, "zxst": 0}, Path(td),
                       "cpu", np.random.default_rng(7), np.eye(5), np.zeros((5, 5), dtype=bool),
                       None, None, None, None)
        self.assertFalse(routing.call_args.args[5])
        self.assertTrue(routing.call_args.args[7])
        selector.assert_not_called()

    def test_aggregate_never_drops_a_failed_seed_or_averages_class_standard_deviations(self):
        def result(seed, score, met=True):
            return {"seed": seed, "budget_met": met, "flat_metrics": {"mAP": score, "ps.ap": score + 0.1}}
        rows = [{"B0": result(1, 0.2), "G4": result(1, 0.5)},
                {"B0": result(2, 0.4), "G4": result(2, 0.9)}]
        report = aggregate_results(rows, ["B0", "G4"], [1, 2])
        self.assertAlmostEqual(report["methods"]["G4"]["metrics"]["mAP"]["sd"], np.std([0.5, 0.9], ddof=1))
        self.assertIn("ps.ap", report["methods"]["G4"]["metrics"])
        rows[1]["G4"]["budget_met"] = False
        report = aggregate_results(rows, ["B0", "G4"], [1, 2])
        self.assertEqual(report["status"], "incomplete")
        self.assertTrue(all(row["metrics"] is None for row in report["methods"].values()))

    def test_independent_filter_is_fitted_on_real_training_only_with_a_different_seed(self):
        cfg = self.config()
        cfg.update(synthetic_counts={"zc": 0, "ps": 0, "zxst": 0},
                   independent_filter_backbone="convnext_tiny", independent_filter_seed_offset=1000)
        report = metrics(np.arange(5), np.eye(5))
        records = []
        for partition in ("train", "val", "test"):
            records += [{"id": f"{partition}-{label}", "label": label, "_label": index,
                         "split": partition, "group": partition, "_hash": partition}
                        for index, label in enumerate(CLASSES)]
        predictions = [{"id": str(i), "label": label, "group": "test", "probabilities": np.eye(5)[i].tolist()} for i, label in enumerate(CLASSES)]
        with tempfile.TemporaryDirectory() as td, \
             patch("scdiffaug.experiment.fit_classifier", return_value=(torch.nn.Linear(1, 1), [{"updates": 1}])) as fitting, \
             patch("scdiffaug.experiment.fit_priors", return_value=(None, [])), \
             patch("scdiffaug.experiment.fit_generator", return_value=(None, None, [])), \
             patch("scdiffaug.experiment.evaluate", return_value=(report, predictions)):
            run_seed(records, ["G4independent"], cfg, "cpu", 7, Path(td))
        independent = fitting.call_args_list[1]
        self.assertEqual(independent.args[2]["backbone"], "convnext_tiny")
        self.assertEqual(independent.args[4], 1007)
        self.assertTrue(all(row["split"] == "train" for row in independent.args[0]))

    def test_fixed_pool_refuses_heldout_sources_and_modified_images(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows, accepted, manifest = fixture_pool(root)
            pool, info = load_fixed_pool(rows, manifest, self.config())
            self.assertEqual(len(pool), 3)
            self.assertTrue(info["budget_met"])
            bad = copy.deepcopy(accepted)
            bad[0]["source_id"] = "test-zc"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in bad))
            with self.assertRaisesRegex(ValueError, "original training"):
                load_fixed_pool(rows, manifest, self.config())
            manifest.write_text("".join(json.dumps(row) + "\n" for row in accepted))
            Image.new("RGB", (32, 32)).save(root / accepted[0]["image"])
            with self.assertRaisesRegex(ValueError, "hash"):
                load_fixed_pool(rows, manifest, self.config())

    def test_fixed_pool_rejects_a_changed_generator_development_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows, _, manifest = fixture_pool(root)
            protocol = data_protocol(rows)
            (root / "generation_provenance.json").write_text(json.dumps({"source_split_sha256": protocol["split_sha256"]}))
            _, info = load_fixed_pool(rows, manifest, self.config())
            self.assertTrue(info["development_split_verified"])
            changed = copy.deepcopy(rows)
            # Leave every accepted source untouched, but alter another held-out
            # acquisition group: the old image-only source checks would miss it.
            changed[-1]["group"] = "changed-test-group"
            with self.assertRaisesRegex(ValueError, "different locked"):
                load_fixed_pool(changed, manifest, self.config())

    def test_fixed_pool_reuses_the_hash_and_equal_steps_across_all_prespecified_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows, _, manifest = fixture_pool(root)
            result = run_fixed_pool(rows, manifest, self.config(), "cpu", [3, 5], root / "run", ["tiny"], method_label="ExternalGAN")
            self.assertEqual(result["status"], "complete")
            hashes, updates = set(), set()
            for seed in (3, 5):
                for method in ("B0", "ExternalGAN"):
                    summary = json.loads((root / "run" / "tiny" / f"seed-{seed}" / method / "summary.json").read_text())
                    updates.add(summary["classifier_updates"])
                    if method != "B0":
                        hashes.add(summary["pool_sha256"])
            self.assertEqual(updates, {1})
            self.assertEqual(hashes, {result["pool_sha256"]})
            from tools.export_results import validate_run

            checked = validate_run(root / "run" / "tiny", [3, 5])
            self.assertEqual(checked["methods"], ["B0", "ExternalGAN"])
            self.assertEqual(len(set(checked["groups"])), 2)

    def test_fixed_pool_accepts_seed_matched_generation_pools_and_checks_reported_seed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            one, two = root / "one", root / "two"
            one.mkdir()
            two.mkdir()
            rows, _, manifest_one = fixture_pool(one)
            _, accepted_two, manifest_two = fixture_pool(two)
            changed = two / accepted_two[0]["image"]
            Image.new("RGB", (32, 32), color="blue").save(changed)
            accepted_two[0]["image_sha256"] = hashlib.sha256(changed.read_bytes()).hexdigest()
            manifest_two.write_text("".join(json.dumps(row) + "\n" for row in accepted_two))
            (one / "summary.json").write_text(json.dumps({"seed": 3, "method": "G4"}))
            (two / "summary.json").write_text(json.dumps({"seed": 5, "method": "G4"}))
            result = run_fixed_pool(rows, {3: manifest_one, 5: manifest_two}, self.config(), "cpu", [3, 5], root / "run", ["tiny"])
            self.assertEqual(result["pool_strategy"], "seed_matched_pools")
            self.assertNotEqual(result["pool_sha256_by_seed"]["3"], result["pool_sha256_by_seed"]["5"])
            for seed in (3, 5):
                summary = json.loads((root / "run" / "tiny" / f"seed-{seed}" / "G4" / "summary.json").read_text())
                self.assertEqual(summary["pool_sha256"], result["pool_sha256_by_seed"][str(seed)])
            with self.assertRaisesRegex(ValueError, "generation seed"):
                load_fixed_pool(rows, manifest_one, self.config(), expected_seed=5)


if __name__ == "__main__":
    unittest.main()
