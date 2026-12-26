"""Unit and integration tests for the pre-labeling evaluation pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from run_pipeline import run_all
from src.dashboard import generate_dashboard, render_dashboard_html
from src.io_utils import (
    DataValidationError,
    ImmutabilityError,
    PipelineError,
    compute_directory_manifest,
    make_labelme_shape,
    validate_labelme_doc,
    verify_manifest,
    write_json,
)
from src.metrics import compute_dataset_metrics, compute_shape_iou, evaluate_image
from src.prelabel import build_provider
from src.sample_data import generate_sample_data


class TestGeometryIoU(unittest.TestCase):
    def test_identical_rectangles(self) -> None:
        a = make_labelme_shape("box", "rectangle", [[10, 10], [50, 50]])
        b = make_labelme_shape("box", "rectangle", [[10, 10], [50, 50]])
        self.assertAlmostEqual(compute_shape_iou(a, b), 1.0, places=6)

    def test_reversed_rectangle_corners(self) -> None:
        a = make_labelme_shape("box", "rectangle", [[50, 50], [10, 10]])
        b = make_labelme_shape("box", "rectangle", [[10, 50], [50, 10]])
        self.assertAlmostEqual(compute_shape_iou(a, b), 1.0, places=6)

    def test_partial_overlap_rectangles(self) -> None:
        a = make_labelme_shape("box", "rectangle", [[0, 0], [10, 10]])
        b = make_labelme_shape("box", "rectangle", [[5, 0], [15, 10]])
        # intersection = 50, union = 100 + 100 - 50 = 150 -> 1/3
        self.assertAlmostEqual(compute_shape_iou(a, b), 1.0 / 3.0, places=6)

    def test_disjoint_and_zero_area_rectangles(self) -> None:
        a = make_labelme_shape("box", "rectangle", [[0, 0], [10, 10]])
        b = make_labelme_shape("box", "rectangle", [[20, 20], [30, 30]])
        zero = make_labelme_shape("box", "rectangle", [[5, 5], [5, 5]])
        self.assertEqual(compute_shape_iou(a, b), 0.0)
        self.assertEqual(compute_shape_iou(zero, zero), 0.0)

    def test_polygon_and_mixed_iou(self) -> None:
        poly_a = make_labelme_shape("tray", "polygon", [[0, 0], [100, 0], [100, 100], [0, 100]])
        poly_b = make_labelme_shape("tray", "polygon", [[50, 0], [150, 0], [150, 100], [50, 100]])
        rect_b = make_labelme_shape("tray", "rectangle", [[50, 0], [150, 100]])
        self.assertAlmostEqual(compute_shape_iou(poly_a, poly_a), 1.0, places=4)
        self.assertAlmostEqual(compute_shape_iou(poly_a, poly_b), 1.0 / 3.0, delta=0.02)
        self.assertAlmostEqual(compute_shape_iou(poly_a, rect_b), 1.0 / 3.0, delta=0.02)


class TestEvaluationMetrics(unittest.TestCase):
    def test_outcomes_acceptance_and_relabel(self) -> None:
        ai_shapes = [
            make_labelme_shape("box", "rectangle", [[0, 0], [100, 100]]),      # accepted
            make_labelme_shape("cup", "rectangle", [[200, 0], [300, 100]]),    # edited (~0.67 IoU)
            make_labelme_shape("bottle", "rectangle", [[0, 200], [100, 300]]), # relabeled to cup
            make_labelme_shape("box", "rectangle", [[400, 400], [450, 450]]),  # rejected FP
        ]
        human_shapes = [
            make_labelme_shape("box", "rectangle", [[0, 0], [100, 100]]),
            make_labelme_shape("cup", "rectangle", [[220, 0], [320, 100]]),
            make_labelme_shape("cup", "rectangle", [[0, 200], [100, 300]]),
            make_labelme_shape("tray", "rectangle", [[300, 300], [360, 360]]), # added FN
        ]
        res = evaluate_image(
            "test.png",
            ai_shapes,
            human_shapes,
            iou_threshold=0.5,
            accept_iou_threshold=0.9,
            baseline_sec=100.0,
            corrected_sec=40.0,
        )
        self.assertEqual(res["accepted"], 1)
        self.assertEqual(res["edited"], 1)
        self.assertEqual(res["relabeled"], 1)
        self.assertEqual(res["rejected"], 1)
        self.assertEqual(res["added"], 1)
        self.assertAlmostEqual(res["acceptance_rate"], 0.25, places=4)
        self.assertAlmostEqual(res["match_rate"], 0.5, places=4)
        self.assertAlmostEqual(res["time_saved_sec"], 60.0, places=2)
        self.assertAlmostEqual(res["time_saved_pct"], 60.0, places=2)

    def test_empty_shapes_and_negative_time_saved(self) -> None:
        res = evaluate_image("empty.png", [], [], baseline_sec=20.0, corrected_sec=25.0)
        self.assertIsNone(res["acceptance_rate"])
        self.assertIsNone(res["mean_iou"])
        self.assertAlmostEqual(res["time_saved_sec"], -5.0, places=2)
        self.assertAlmostEqual(res["time_saved_pct"], -25.0, places=2)

    def test_unsupported_shape_and_zero_baseline_warnings(self) -> None:
        warnings: list[str] = []
        ai_shapes = [make_labelme_shape("dot", "point", [[10, 10]])]
        hu_shapes = [make_labelme_shape("box", "rectangle", [[0, 0], [10, 10]])]
        res = evaluate_image(
            "warn.png",
            ai_shapes,
            hu_shapes,
            baseline_sec=0.0,
            corrected_sec=12.0,
            warnings=warnings,
        )
        self.assertEqual(res["total_ai_shapes"], 0)
        self.assertEqual(res["added"], 1)
        self.assertIsNone(res["time_saved_pct"])
        self.assertTrue(any("unsupported shape_type 'point'" in w for w in warnings))
        self.assertTrue(any("<= 0s" in w for w in warnings))


class TestValidationAndErrors(unittest.TestCase):
    def test_invalid_labelme_documents_raise(self) -> None:
        with self.assertRaises(DataValidationError):
            validate_labelme_doc({}, Path("bad.json"))
        with self.assertRaises(DataValidationError):
            validate_labelme_doc(
                {"shapes": "oops", "imagePath": "a.png", "imageWidth": 100, "imageHeight": 100},
                Path("bad.json"),
            )
        with self.assertRaises(DataValidationError):
            validate_labelme_doc(
                {
                    "shapes": [{"label": "box", "shape_type": "rectangle", "points": [["x", 1]]}],
                    "imagePath": "a.png",
                    "imageWidth": 100,
                    "imageHeight": 100,
                },
                Path("bad.json"),
            )

    def test_unknown_provider_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PipelineError):
                build_provider("nonexistent_model", Path(tmp))

    def test_corrupt_json_and_missing_baseline_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pre = root / "pre"
            cor = root / "cor"
            pre.mkdir()
            cor.mkdir()
            (pre / "img1.json").write_text("{not valid json", encoding="utf-8")
            (cor / "img1.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(DataValidationError):
                compute_dataset_metrics(pre, cor, root / "base.json", root / "times.json")

            valid_doc = {
                "shapes": [make_labelme_shape("box", "rectangle", [[0, 0], [10, 10]])],
                "imagePath": "../raw/img1.png",
                "imageWidth": 100,
                "imageHeight": 100,
            }
            write_json(pre / "img1.json", valid_doc)
            write_json(cor / "img1.json", valid_doc)
            write_json(root / "base.json", {"images": {}})
            write_json(root / "times.json", {"source": "interactive", "images": {"img1.png": 10.0}})
            metrics = compute_dataset_metrics(pre, cor, root / "base.json", root / "times.json")
            self.assertIsNone(metrics["summary"]["total_time_saved_sec"])
            self.assertTrue(any("missing manual baseline" in w for w in metrics["warnings"]))

    def test_dashboard_escapes_html(self) -> None:
        metrics = {
            "thresholds": {"iou_threshold": 0.5, "accept_iou_threshold": 0.9},
            "timing_source": "simulated",
            "summary": {
                "images_evaluated": 1,
                "images_with_timing": 1,
                "total_ai_shapes": 1,
                "total_human_shapes": 1,
                "accepted": 1,
                "edited": 0,
                "relabeled": 0,
                "rejected": 0,
                "added": 0,
                "acceptance_rate": 1.0,
                "match_rate": 1.0,
                "mean_iou": 1.0,
                "mean_geo_iou_including_relabels": 1.0,
                "total_baseline_sec": 50.0,
                "total_corrected_sec": 10.0,
                "total_time_saved_sec": 40.0,
                "time_saved_pct": 80.0,
            },
            "per_image": [
                {
                    "image": "<script>alert(1)</script>.png",
                    "total_ai_shapes": 1,
                    "total_human_shapes": 1,
                    "accepted": 1,
                    "edited": 0,
                    "relabeled": 0,
                    "rejected": 0,
                    "added": 0,
                    "acceptance_rate": 1.0,
                    "match_rate": 1.0,
                    "mean_iou": 1.0,
                    "baseline_sec": 50.0,
                    "corrected_sec": 10.0,
                    "time_saved_sec": 40.0,
                    "time_saved_pct": 80.0,
                }
            ],
            "warnings": ["<img src=x onerror=alert(1)>"],
        }
        rendered = render_dashboard_html(metrics)
        self.assertNotIn("<script>alert(1)</script>", rendered)
        self.assertNotIn("<img src=x", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)


class TestEndToEndAndImmutability(unittest.TestCase):
    def test_full_sample_pipeline_preserves_raw_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            reports_dir = root / "reports"

            generate_sample_data(data_dir)
            raw_dir = data_dir / "raw"
            before_hashes = compute_directory_manifest(raw_dir)

            metrics = run_all(data_dir=data_dir, reports_dir=reports_dir, interactive=False)
            after_hashes = compute_directory_manifest(raw_dir)
            self.assertEqual(before_hashes, after_hashes)

            self.assertTrue((reports_dir / "metrics.json").exists())
            self.assertTrue((reports_dir / "metrics.csv").exists())
            dashboard_file = reports_dir / "dashboard.html"
            self.assertTrue(dashboard_file.exists())

            s = metrics["summary"]
            self.assertEqual(s["images_evaluated"], 6)
            self.assertGreater(s["accepted"], 0)
            self.assertGreater(s["edited"], 0)
            self.assertGreater(s["relabeled"], 0)
            self.assertGreater(s["rejected"], 0)
            self.assertGreater(s["added"], 0)
            self.assertGreater(s["time_saved_pct"], 0.0)

            html_text = dashboard_file.read_text(encoding="utf-8")
            self.assertIn("Sample / Simulated Data", html_text)
            self.assertIn("<svg", html_text)

            # Regenerating sample data without force must refuse
            with self.assertRaises(PipelineError):
                generate_sample_data(data_dir, force=False)

            # Tampering with a raw file must fail manifest verification
            sample_img = raw_dir / "scene_01.png"
            sample_img.write_bytes(sample_img.read_bytes() + b"tampered")
            with self.assertRaises(ImmutabilityError):
                verify_manifest(raw_dir)


if __name__ == "__main__":
    unittest.main()
