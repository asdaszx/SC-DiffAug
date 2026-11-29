"""Annotation-subset eligibility is separate from generation/repair routing."""

import copy
import unittest

from scdiffaug.training import generator_training_rows


SQUARE = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
WIRE = [[0.25, 0.3], [0.45, 0.4], [0.75, 0.35]]


def row(label, suffix, geometry=None):
    result = {"id": f"{label}_{suffix}", "label": label, "split": "train", "origin": "real"}
    if geometry is not None:
        result["geometry"] = copy.deepcopy(geometry)
    return result


def annotated_rows():
    return [
        row("zc", "valid", {"contours": [SQUARE], "normal_roi": SQUARE, "wire": []}),
        row("ps", "valid", {"contours": [SQUARE], "break_roi": SQUARE}),
        row("zxst", "valid", {"contours": [SQUARE], "wire": WIRE}),
    ]


class GeneratorTrainingRows(unittest.TestCase):
    def test_local_variants_select_observed_annotation_subset_and_record_counts(self):
        rows = annotated_rows() + [
            row("zc", "no_wire", {"contours": [SQUARE], "normal_roi": SQUARE}),
            row("ps", "unannotated"),
            row("zxst", "guide_only", {"contours": [SQUARE], "wire_guide": WIRE, "wire_target": WIRE}),
        ]
        for level in (1, 2, 3, 4):
            with self.subTest(level=level):
                selected, summary = generator_training_rows(rows, ["zc", "ps", "zxst"], level)
                self.assertEqual([r["id"] for r in selected], [r["id"] for r in annotated_rows()])
                self.assertEqual(summary["policy"], "annotated_observed_subset")
                self.assertEqual(summary["selected_total"], 3)
                self.assertEqual(summary["excluded_total"], 3)
                for counts in summary["per_class"].values():
                    self.assertEqual((counts["available"], counts["selected"], counts["excluded"]), (2, 1, 1))
                    self.assertEqual(sum(counts["exclusion_reasons"].values()), 1)

    def test_g0_accepts_real_target_images_without_annotations(self):
        rows = [row(name, "unannotated") for name in ("zc", "ps", "zxst")]
        selected, summary = generator_training_rows(rows, ["zc", "ps", "zxst"], 0)
        self.assertEqual(selected, rows)
        self.assertEqual(summary["policy"], "all_real_target_images")
        self.assertEqual(summary["excluded_total"], 0)

    def test_every_enabled_class_needs_eligible_observed_examples(self):
        rows = annotated_rows()[:2] + [row("zxst", "repair_only", {
            "contours": [SQUARE], "repair_wire": WIRE, "repair_contours": [SQUARE]})]
        with self.assertRaisesRegex(ValueError, "target classes.*zxst"):
            generator_training_rows(rows, ["zc", "ps", "zxst"], 2)
        with self.assertRaisesRegex(ValueError, "target classes.*zxst"):
            generator_training_rows(rows[:2], ["zc", "ps", "zxst"], 0)

    def test_normal_roi_alternatives_allow_explicit_absent_wire(self):
        for key in ("normal_roi", "break_roi", "wire_roi"):
            with self.subTest(key=key):
                record = row("zc", key, {"contours": [SQUARE], key: SQUARE, "wire": []})
                selected, _ = generator_training_rows([record], ["zc"], 1)
                self.assertEqual(selected, [record])

    def test_invalid_geometry_is_excluded_and_nontraining_inputs_are_rejected(self):
        bad = row("ps", "invalid", {"contours": [SQUARE], "break_roi": [[0.5, 0.5]] * 3})
        selected, summary = generator_training_rows([annotated_rows()[1], bad], ["ps"], 1)
        self.assertEqual(len(selected), 1)
        self.assertEqual(summary["per_class"]["ps"]["excluded"], 1)
        for key, value in (("split", "test"), ("origin", "synthetic")):
            invalid = row("ps", "wrong_source")
            invalid[key] = value
            with self.assertRaisesRegex(ValueError, "original training images"):
                generator_training_rows([invalid], ["ps"], 0)


if __name__ == "__main__":
    unittest.main()
