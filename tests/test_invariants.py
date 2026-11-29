"""Small regression tests for isolation, formula conventions, and rejection behavior."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scdiffaug import BROKEN, CLASSES, LOOSE
from scdiffaug.__main__ import load_config
from scdiffaug.data import assign_groups, load_rows, read_image
from scdiffaug.diffusion import Diffusion, diversity_loss, margin_loss, region_l1, ssim
from scdiffaug.experiment import ROOT
from scdiffaug.geometry import geometry
from scdiffaug.metrics import group_statistics, metrics
from scdiffaug.models import Classifier, Denoiser, StructuralDetector, freeze
from scdiffaug.routing import confusion, plan
from scdiffaug.selection import QualityFilter, wire_alignment
from scdiffaug.training import batch_geo


class Inputs(unittest.TestCase):
    def setUp(self):
        if not (ROOT / "examples/manifest.jsonl").exists():
            from tools.make_demo import make_demo
            make_demo()
        self.rows = load_rows(ROOT / "examples/manifest.jsonl", demo=True)
        self.cfg = load_config(demo=True)
        self.rng = np.random.default_rng(4)

    def test_frame_and_group_isolation(self):
        records = [{k: v for k, v in r.items() if not k.startswith("_")} for r in self.rows]
        for row in records:
            row["image"] = str(ROOT / "examples" / row["image"])
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "rows.jsonl"

            def save(rows):
                tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            records[1]["split"] = "test"
            save(records)
            with self.assertRaisesRegex(ValueError, "crosses split"):
                load_rows(tmp, demo=True)
            records[1]["split"], records[1]["group"] = "train", "second-name"
            save(records)
            with self.assertRaisesRegex(ValueError, "two groups"):
                load_rows(tmp, demo=True)
            records[1].update(group=records[0]["group"], origin="synthetic")
            save(records)
            with self.assertRaisesRegex(ValueError, "original input"):
                load_rows(tmp, demo=True)

    def test_group_split(self):
        rows = [{"group": f"tower{i}"} for i in range(11) for _ in range(i + 1)]
        split = assign_groups(rows, 7)
        self.assertEqual(set(split.values()), {"train", "val", "test"})
        self.assertEqual(split, assign_groups(rows, 7))
        with self.assertRaises(ValueError):
            assign_groups(self.rows, 7)

    def test_target_geometry_and_anchors(self):
        source = self.rows[0]
        a = geometry(source, "ps", "observed", self.cfg, self.rng)
        b = geometry(source, "ps", "normal_break", self.cfg, self.rng)
        self.assertGreater(float((a["contour"] - b["contour"]).abs().sum()), 0)
        self.assertTrue(((b["soft"] >= 0) & (b["soft"] <= 1)).all())
        self.assertTrue(((b["soft"] > 0) & (b["soft"] < 1)).any())
        self.assertTrue((b["soft"] == 0).any())
        missing = self.rows[3]
        g = geometry(missing, "zxst", "missing_loose", self.cfg, self.rng)
        anchors = np.array(missing["geometry"]["wire_guide"])[[0, -1]]
        np.testing.assert_allclose(g["points"][[0, -1]], anchors, atol=1e-6)
        self.assertGreater(g["wire"].sum(), 0)
        self.assertEqual(float((g["wire"] * (1 - g["mask"])).sum()), 0)

    def test_route_budget_and_orientation(self):
        counts = np.eye(5) * 20
        counts[BROKEN, 0] = 40
        norm, rivals = confusion(counts, 0.2)
        self.assertTrue(rivals[0, BROKEN] and rivals[BROKEN, 0])
        self.assertFalse(rivals[LOOSE, 0])
        pools, quotas, weights = plan(self.rows[:5], norm, rivals, 500, self.rng, True, 0.05)
        self.assertEqual(len(pools), 5)  # legacy integer budget excludes normal repairs
        self.assertEqual(sum(quotas.values()), 500)
        self.assertGreater(quotas["normal_break"], quotas["normal_loose"])
        self.assertGreater(weights["normal_break"], weights["normal_loose"])


class Formulae(unittest.TestCase):
    def test_diffusion_and_segmentation_losses(self):
        torch.set_num_threads(2)
        cfg = load_config(demo=True)
        process = Diffusion(cfg, "cpu")
        x = torch.rand(2, 3, 32, 32)
        noise = torch.randn_like(x)
        t = torch.tensor([3, 29])
        noisy = process.add_noise(x, t, noise)
        torch.testing.assert_close(process.clean(noisy, t, noise), x, atol=1e-6, rtol=1e-5)
        full = torch.ones_like(x[:, :1])
        torch.testing.assert_close(region_l1(x + 0.2, x, full), torch.full((2,), 0.2))
        self.assertAlmostEqual(float(ssim(x, x)), 1, places=5)
        self.assertEqual(float(diversity_loss(torch.ones(1, 5), 1)), 0)
        self.assertAlmostEqual(float(diversity_loss(torch.eye(2), 1)), np.exp(-2), places=6)
        logits = torch.tensor([[2.0, 3.0, 1.0, 0.0, 0.0]])
        rivals = torch.zeros(5, 5, dtype=torch.bool)
        self.assertEqual(float(margin_loss(logits, torch.tensor([0]), rivals, 0.5)), 0)
        rivals[0, 1] = True
        self.assertAlmostEqual(float(margin_loss(logits, torch.tensor([0]), rivals, 0.5)), 2.25)

    def test_full_objective_gradients_and_sampling_support(self):
        torch.manual_seed(9)
        torch.set_num_threads(2)
        rows = load_rows(ROOT / "examples/manifest.jsonl", demo=True)
        cfg = load_config(demo=True)
        cfg["sampling_steps"] = 3
        x = torch.stack([read_image(rows[i], 64) for i in (BROKEN, LOOSE)])
        rng = np.random.default_rng(5)
        geo = batch_geo(
            [geometry(rows[i], CLASSES[i], "observed", cfg, rng) for i in (BROKEN, LOOSE)], "cpu"
        )
        y = torch.tensor([BROKEN, LOOSE])
        model = Denoiser(cfg["unet_width"])
        baseline = freeze(Classifier("tiny"))
        priors = freeze(StructuralDetector(4))
        process = Diffusion(cfg, "cpu")
        loss, terms = process.objective(
            model, x, y, geo, baseline, priors, ~torch.eye(5, dtype=torch.bool), 3, cfg
        )
        self.assertEqual(set(terms), set(cfg["loss_weights"]))
        loss.backward()
        self.assertGreater(float(model.stem.weight.grad.abs().sum()), 0)
        self.assertTrue(
            all(p.grad is None for p in list(priors.parameters()) + list(baseline.parameters()))
        )
        self.assertTrue(all(np.isfinite(v) for v in terms.values()))
        _, terms = process.objective(
            model,
            x,
            torch.full_like(y, BROKEN),
            geo,
            baseline,
            priors,
            ~torch.eye(5, dtype=torch.bool),
            3,
            cfg,
        )
        self.assertEqual(terms["skel"], 0)
        for eta, strength in ((0.0, 0.45), (1.0, 1.0)):
            cfg.update(sampling_eta=eta, edit_strength=strength)
            result = process.sample(model, x, y, geo, priors, 3, cfg)
            outside = (geo["soft"] == 0).expand_as(x)
            self.assertTrue(torch.equal(result[outside], x[outside]))
            self.assertGreater(float(((result - x).abs() * geo["mask"]).sum()), 0)

    def test_quality_threshold_boundaries(self):
        cfg = load_config()
        scores = dict(
            cls=0.65, bg=0.90, str=0.85, div=0.20, art=0, quality=cfg["filter"]["quality"] + 0.01
        )
        self.assertEqual(QualityFilter.reasons(scores, cfg["filter"]), [])
        scores["cls"] = 0.85
        self.assertEqual(QualityFilter.reasons(scores, cfg["filter"]), [])
        scores["quality"] = cfg["filter"]["quality"]
        self.assertEqual(QualityFilter.reasons(scores, cfg["filter"]), ["quality"])
        scores.update(cls=0.1, div=0)
        self.assertEqual(
            set(QualityFilter.reasons(scores, cfg["filter"])),
            {"confidence", "diversity", "quality"},
        )
        scores["cls"] = None
        self.assertNotIn("confidence", QualityFilter.reasons(scores, cfg["filter"]))

    def test_background_before_blending_and_same_class_diversity(self):
        source = torch.zeros(1, 3, 8, 8)
        mask = torch.zeros_like(source[:, :1])
        geo = {"soft": mask, "mask": mask, "contour": mask, "wire": mask}
        def classifier(_):
            return torch.zeros(1, 5), torch.tensor([[0., 1.]])

        selector = QualityFilter(classifier, lambda _: (mask, mask), load_config()["quality_weights"])
        selector.remember(torch.tensor([[1., 0.]]), BROKEN)
        raw = torch.full_like(source, 0.25)
        broken, _ = selector.score(source, source, geo, BROKEN, raw=raw)
        normal, _ = selector.score(source, source, geo, CLASSES.index("zc"), raw=raw)
        self.assertAlmostEqual(broken["bg"], 0.75)
        self.assertAlmostEqual(broken["div"], np.sqrt(2) / 2)
        self.assertEqual(normal["div"], 1.0)

    def test_wire_alignment_needs_observed_response(self):
        p = np.column_stack((np.linspace(0.1, 0.9, 32), np.full(32, 0.5)))
        absent = np.zeros((65, 65))
        present = absent.copy()
        present[32, :] = 1
        self.assertEqual(wire_alignment(absent, p), 0)
        self.assertGreater(wire_alignment(present, p), 0.9)

    def test_tied_ap_missing_classes_and_paired_intervals(self):
        y = np.tile(np.arange(5), 3)
        prob = np.eye(5)[y]
        perfect = metrics(y, prob)
        self.assertEqual(perfect["mAP"], 1)
        self.assertEqual(perfect["macro_F1"], 1)
        tied = metrics(y, np.full((len(y), 5), 0.2))
        self.assertAlmostEqual(tied["per_class"]["zc"]["ap"], 0.2)
        self.assertEqual(len(tied["per_class"]["zc"]["pr"]["threshold"]), 1)
        absent = metrics([0, 0], np.full((2, 5), 0.2))
        self.assertIsNone(absent["mAP"])
        self.assertIsNone(absent["per_class"]["ps"]["ap"])
        result = group_statistics(y, prob, np.repeat(["a", "b", "c"], 5), 16, 17, prob.copy())
        self.assertEqual(result["intervals"]["mAP"]["ci95"], [0, 0])
        self.assertEqual(result["paired_permutation_p"]["mAP"], 1)
        self.assertEqual(result["paired_bootstrap_p"]["mAP"], 1)



    def test_independent_method_registration(self):
        from scdiffaug.experiment import METHODS, method_level

        self.assertIn("G4independent", METHODS)
        self.assertIn("G2independent", METHODS)
        self.assertEqual(method_level("G4independent"), 4)
        self.assertEqual(method_level("G2independent"), 2)


if __name__ == "__main__":
    unittest.main()

