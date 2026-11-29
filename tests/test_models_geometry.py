"""Behavior checks for separate differentiable priors and explicit repair targets."""
import copy
import unittest

import numpy as np
import torch

from scdiffaug.__main__ import load_config
from scdiffaug.data import load_rows, read_image
from scdiffaug.experiment import ROOT
from scdiffaug.geometry import geometry
from scdiffaug.models import Classifier, HEDWireUNet, freeze
from scdiffaug.baselines import rule_edit
from scdiffaug.training import batch_geo


class RepairAndPriors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.make_demo import make_demo
        make_demo()
        torch.set_num_threads(2)

    def test_frozen_separate_priors_pass_input_gradients(self):
        model = freeze(HEDWireUNet(4, 4))
        edge_ids = {id(p) for p in model.edge.parameters()}
        wire_ids = {id(p) for p in model.wire.parameters()}
        self.assertFalse(edge_ids & wire_ids)
        rgb = torch.rand(1, 3, 32, 32, requires_grad=True)
        edge, wire = model(rgb)
        (edge.mean() + wire.mean()).backward()
        self.assertEqual(edge.shape, (1, 1, 32, 32))
        self.assertTrue(torch.isfinite(rgb.grad).all())
        self.assertGreater(float(rgb.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_repair_requires_healthy_annotation_and_preserves_outside(self):
        cfg = load_config(demo=True)
        rows = load_rows(ROOT / "examples/manifest.jsonl", demo=True)
        for index, route in ((1, "broken_normal"), (4, "loose_normal")):
            row = rows[index]
            rng = np.random.default_rng(12)
            g = geometry(row, "zc", route, cfg, rng)
            x = read_image(row, cfg["image_size"])[None]
            geo = batch_geo([g], "cpu")
            candidate = rule_edit(x, geo, 0, row, rng, True)
            outside = (geo["soft"] == 0).expand_as(x)
            torch.testing.assert_close(candidate[outside], x[outside], rtol=0, atol=0)
            self.assertTrue(torch.isfinite(candidate).all())
            self.assertGreater(float((candidate - x).abs().sum()), 0)
            bad = copy.deepcopy(row)
            del bad["geometry"]["repair_contours"]
            with self.assertRaisesRegex(ValueError, "repair"):
                geometry(bad, "zc", route, cfg, rng)

    def test_efficientnet_b3_is_actual_b3_and_emits_five_logits(self):
        model = Classifier("efficientnet_b3").eval()
        with torch.no_grad():
            logits, features = model(torch.rand(1, 3, 64, 64))
        self.assertEqual(model.head.in_features, 1536)
        self.assertEqual(logits.shape, (1, 5))
        self.assertEqual(features.shape, (1, 1536))


if __name__ == "__main__":
    unittest.main()
