"""Integration tests using synthetic test fixtures to exercise the real-data interface."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scdiffaug.__main__ import compare, inference, load_config, split
from scdiffaug.data import load_rows
from scdiffaug.experiment import ROOT, regenerate, run


class Pipeline(unittest.TestCase):
    def test_training_export_replay_and_external_evaluation(self):
        if not (ROOT / "examples/manifest.jsonl").exists():
            from tools.make_demo import make_demo
            make_demo()
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            layout = [
                json.loads(x) for x in (ROOT / "examples/manifest.jsonl").read_text().splitlines()
            ][:5]
            rows = []
            rng = np.random.default_rng(3)
            for idx, partition in enumerate(("train", "val", "test", "test")):
                filename = f"fixture-{idx}.png"
                pixels = rng.integers(0, 255, (112, 560, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(root / filename)
                for exemplar in layout:
                    r = {
                        **exemplar,
                        "id": f"{idx}-{exemplar['label']}",
                        "group": f"fixture-group-{idx}",
                        "image": filename,
                        "split": partition,
                    }
                    del r[
                        "origin"
                    ]  # exercise the real-input schema with synthetic test pixels
                    rows.append(r)

            def write_manifest(path, values):
                path.write_text("".join(json.dumps(r) + "\n" for r in values), encoding="utf-8")

            mf = root / "fixture.jsonl"
            write_manifest(mf, rows)
            cfg = load_config(demo=True)
            cfg.update(
                image_size=32,
                prior_steps=1,
                generator_steps=1,
                sampling_steps=2,
                classifier_epochs=1,
                freeze_epochs=0,
                classifier_steps_per_epoch=2,
                bootstrap_draws=4,
            )
            fitted = root / "models"
            device = torch.device("cpu")
            run(load_rows(mf), ["B0", "G4"], cfg, device, [7], fitted)
            seed = fitted / "seed-7"
            full = seed / "G4"
            saved = json.loads((full / "summary.json").read_text())
            self.assertEqual(saved["accepted"], 7)
            self.assertEqual(saved["classifier_updates"], 2)
            self.assertEqual(sum(saved["test_counts"].values()), 10)
            added = [
                json.loads(x) for x in (full / "synthetic_train.jsonl").read_text().splitlines()
            ]
            self.assertTrue(
                all(r["split"] == "train" and r["group"] == "fixture-group-0" for r in added)
            )
            with (full / "audit.csv").open(newline="") as stream:
                self.assertEqual(len({r["route"] for r in csv.DictReader(stream)}), 7)
            replay = root / "replay"
            regenerate(seed, "G4", mf, replay, device, None, None, False)

            def fingerprints(directory):
                return {
                    p.name: hashlib.sha256(p.read_bytes()).digest()
                    for p in (directory / "images").glob("*.png")
                }

            self.assertEqual(fingerprints(replay), fingerprints(full))
            external = root / "eval"
            args = Namespace(
                command="evaluate",
                device="cpu",
                checkpoint=full / "classifier.pt",
                manifest=mf,
                batch=4,
                draws=3,
                seed=7,
                out=external,
            )
            inference(args)
            info = json.loads((external / "metrics.json").read_text())
            self.assertEqual(info["group_bootstrap"]["groups"], 2)
            self.assertEqual(
                info["metrics"], json.loads((full / "metrics.json").read_text())["metrics"]
            )
            compare(Namespace(a=external, b=full, draws=3, seed=7, out=root / "paired.json"))
            self.assertEqual(
                json.loads((root / "paired.json").read_text())["delta_A_minus_B"]["mAP"], 0
            )
            risk = root / "bad.jsonl"
            write_manifest(risk, [{**r, "split": "test"} for r in rows if r["split"] == "train"])
            args.manifest = risk
            with self.assertRaisesRegex(ValueError, "overlaps"):
                inference(args)
            write_manifest(risk, [{**r, "split": "train"} for r in rows if r["split"] == "val"])
            with self.assertRaisesRegex(ValueError, "held-out"):
                regenerate(seed, "G4", risk, root / "bad-replay", device, None, None, False)
            split_file = root / "nested" / "split.jsonl"
            split(Namespace(manifest=mf, seed=7, out=split_file))
            reassigned = load_rows(split_file)
            self.assertEqual(len(reassigned), len(rows))
            self.assertEqual(set(r["split"] for r in reassigned), {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()

