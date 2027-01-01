"""Unit and integration tests for mask / segmentation pre-labeling support."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from run_pipeline import main as pipeline_main
from run_pipeline import run_all
from src.annotate import simulate_human_corrections
from src.dashboard import render_dashboard_html
from src.io_utils import (
    DataValidationError,
    ImmutabilityError,
    PipelineError,
    compute_directory_manifest,
    load_json,
    make_labelme_doc,
    make_labelme_shape,
    sha256_file,
    validate_labelme_doc,
    verify_manifest,
    write_json,
)
from src.metrics import (
    compute_dataset_metrics,
    compute_shape_iou,
    write_metrics_reports,
)
from src.prelabel import (
    MockSegmentationProvider,
    MockVisionProvider,
    build_provider,
    prelabel_directory,
)
from src.segmentation import (
    aggregate_semantic_metrics,
    b64_to_mask_image,
    compute_mask_shape_iou,
    compute_semantic_metrics,
    decode_mask_shape,
    make_mask_shape_from_polygon,
    mask_image_to_b64,
    shift_mask_shape,
)
from src.segmentation_data import (
    generate_segmentation_sample_data,
    main as seg_data_main,
)


def _solid_mask_shape(label: str, width: int, height: int, origin: tuple[int, int], value: int = 255):
    """Create a solid mask shape for deterministic pixel-level tests."""
    img = Image.new("L", (width, height), value)
    b64 = mask_image_to_b64(img)
    ox, oy = origin
    return make_labelme_shape(
        label,
        "mask",
        [[ox, oy], [ox + width - 1, oy + height - 1]],
        "",
        mask=b64,
    )


def _doc_with_shapes(image_path: str, width: int, height: int, shapes: list[dict]) -> dict:
    return make_labelme_doc(image_path, width, height, shapes)


class TestMaskGeometry(unittest.TestCase):
    def test_mask_roundtrip_and_validation(self) -> None:
        shape = _solid_mask_shape("road", 5, 4, (10, 20))
        validate_labelme_doc(_doc_with_shapes("img.png", 100, 100, [shape]), "img.json")
        img, ox, oy = decode_mask_shape(shape)
        self.assertEqual(img.size, (5, 4))
        self.assertEqual((ox, oy), (10, 20))
        self.assertEqual(img.getpixel((2, 2)), 255)

    def test_labelme_binary_mask_values_are_thresholded(self) -> None:
        # LabelMe itself stores bool masks as 0/1 uint8 PNGs
        binary = Image.new("L", (3, 2), 0)
        binary.putpixel((1, 0), 1)
        binary.putpixel((2, 1), 1)
        buf = io.BytesIO()
        binary.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        shape = make_labelme_shape("x", "mask", [[0, 0], [2, 1]], mask=b64)
        decoded = b64_to_mask_image(b64)
        self.assertEqual(decoded.getpixel((0, 0)), 0)
        self.assertEqual(decoded.getpixel((1, 0)), 255)
        self.assertEqual(decoded.getpixel((2, 1)), 255)
        self.assertEqual(compute_shape_iou(shape, shape), 1.0)

    def test_polygon_vs_equivalent_mask_is_one(self) -> None:
        points = [[10, 10], [80, 12], [70, 60], [15, 50]]
        polygon = make_labelme_shape("car", "polygon", points)
        mask_shape = make_mask_shape_from_polygon("car", points)
        self.assertEqual(mask_shape["shape_type"], "mask")
        self.assertEqual(len(mask_shape["points"]), 2)
        iou = compute_shape_iou(polygon, mask_shape)
        self.assertAlmostEqual(iou, 1.0, places=6)
        self.assertAlmostEqual(compute_shape_iou(mask_shape, polygon), 1.0, places=6)

    def test_shifted_mask_iou_matches_analytic_value(self) -> None:
        base = _solid_mask_shape("box", 20, 10, (0, 0))
        shifted = shift_mask_shape(base, 3, 2)
        self.assertEqual(decode_mask_shape(shifted)[0].size, (23, 12))
        expected = (17 * 8) / float(20 * 10 * 2 - 17 * 8)
        self.assertAlmostEqual(compute_shape_iou(base, shifted), expected, places=6)
        # Negative shift moves the frame origin and yields the same IoU
        neg_shifted = shift_mask_shape(base, -3, -2)
        _, ox, oy = decode_mask_shape(neg_shifted)
        self.assertEqual((ox, oy), (-3, -2))
        self.assertAlmostEqual(compute_shape_iou(base, neg_shifted), expected, places=6)

    def test_disjoint_and_offset_masks(self) -> None:
        a = _solid_mask_shape("a", 4, 4, (0, 0))
        b = _solid_mask_shape("a", 4, 4, (4, 0))
        self.assertEqual(compute_shape_iou(a, b), 0.0)
        # One-pixel overlap between two 4x4 squares at origins (0,0) and (3,3)
        c = _solid_mask_shape("a", 4, 4, (3, 3))
        self.assertAlmostEqual(compute_shape_iou(a, c), 1.0 / 31.0, places=6)

    def test_mask_iou_against_rectangle_and_partial_overlap(self) -> None:
        rect = make_labelme_shape("r", "rectangle", [[10, 10], [20, 20]])
        # Mask covering a 11x11 frame fully (rectangle convention includes both corners)
        mask_shape = _solid_mask_shape("r", 11, 11, (10, 10))
        self.assertAlmostEqual(compute_shape_iou(rect, mask_shape), 1.0, places=6)

    def test_large_mask_uses_scaled_raster_without_crashing(self) -> None:
        big = _solid_mask_shape("huge", 3000, 8, (0, 0))
        self.assertAlmostEqual(compute_shape_iou(big, big), 1.0, places=6)

    def test_invalid_mask_documents_raise_validation_errors(self) -> None:
        valid = _solid_mask_shape("a", 2, 2, (0, 0))
        base_doc = _doc_with_shapes("img.png", 10, 10, [valid])

        bad_points = json.loads(json.dumps(base_doc))
        bad_points["shapes"][0]["points"] = [[0, 0], [1, 1], [2, 2]]
        with self.assertRaises(DataValidationError):
            validate_labelme_doc(bad_points, "bad_points.json")

        missing_mask = json.loads(json.dumps(base_doc))
        missing_mask["shapes"][0]["mask"] = None
        with self.assertRaises(DataValidationError):
            validate_labelme_doc(missing_mask, "missing_mask.json")

        empty_mask = json.loads(json.dumps(base_doc))
        empty_mask["shapes"][0]["mask"] = "   "
        with self.assertRaises(DataValidationError):
            validate_labelme_doc(empty_mask, "empty_mask.json")

        bad_b64 = json.loads(json.dumps(base_doc))
        bad_b64["shapes"][0]["mask"] = "!!!not-base64!!!"
        with self.assertRaises(DataValidationError):
            validate_labelme_doc(bad_b64, "bad_b64.json")

        bad_png = json.loads(json.dumps(base_doc))
        bad_png["shapes"][0]["mask"] = base64.b64encode(b"not a png").decode("ascii")
        with self.assertRaises(DataValidationError):
            validate_labelme_doc(bad_png, "bad_png.json")

        with self.assertRaises(DataValidationError):
            decode_mask_shape({"shape_type": "mask", "points": [[0, 0], [1, 1]], "mask": "%%%"})

    def test_mask_shape_must_have_two_frame_points_in_metrics(self) -> None:
        bad_shape = _solid_mask_shape("a", 2, 2, (0, 0))
        bad_shape["points"] = [[0, 0], [1, 1], [2, 2]]
        with self.assertRaises(DataValidationError):
            compute_mask_shape_iou(bad_shape, bad_shape)

    def test_unsupported_shape_type_still_raises(self) -> None:
        point = make_labelme_shape("p", "point", [[1, 1]])
        mask_shape = _solid_mask_shape("a", 2, 2, (0, 0))
        with self.assertRaises(DataValidationError):
            compute_shape_iou(point, mask_shape)


class TestSemanticMetrics(unittest.TestCase):
    def test_exact_known_confusion_metrics(self) -> None:
        # 8x4 canvas; class a occupies cols 0-2, class b is isolated at cols 4-5.
        human = [
            _solid_mask_shape("a", 2, 4, (0, 0)),
            _solid_mask_shape("b", 2, 2, (4, 0)),
        ]
        ai = [
            _solid_mask_shape("a", 2, 4, (1, 0)),
            _solid_mask_shape("b", 2, 2, (4, 2)),
        ]
        metrics = compute_semantic_metrics(ai, human, 8, 4)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 16 / 32, places=4)
        self.assertEqual(metrics["pixels_total"], 32)
        self.assertEqual(metrics["pixels_correct"], 16)
        self.assertAlmostEqual(metrics["mean_iou"], (1 / 3) / 2, places=3)
        self.assertAlmostEqual(metrics["mean_dice"], 0.25, places=4)
        self.assertAlmostEqual(metrics["frequency_weighted_iou"], (1 / 3) * 8 / 12, places=3)

        by_label = {row["label"]: row for row in metrics["per_class"]}
        self.assertEqual(set(by_label), {"a", "b"})
        self.assertAlmostEqual(by_label["a"]["iou"], 1 / 3, places=4)
        self.assertAlmostEqual(by_label["a"]["dice"], 0.5, places=4)
        self.assertAlmostEqual(by_label["a"]["precision"], 0.5, places=4)
        self.assertAlmostEqual(by_label["a"]["recall"], 0.5, places=4)
        self.assertEqual(by_label["a"]["gt_pixels"], 8)
        self.assertEqual(by_label["a"]["pred_pixels"], 8)
        self.assertAlmostEqual(by_label["b"]["iou"], 0.0, places=4)
        self.assertAlmostEqual(by_label["b"]["dice"], 0.0, places=4)
        self.assertEqual(by_label["b"]["gt_pixels"], 4)
        self.assertEqual(by_label["b"]["pred_pixels"], 4)

    def test_empty_predictions_and_empty_ground_truth(self) -> None:
        human = [_solid_mask_shape("a", 2, 2, (0, 0))]
        metrics = compute_semantic_metrics([], human, 4, 4)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 12 / 16, places=4)
        self.assertAlmostEqual(metrics["mean_iou"], 0.0, places=4)
        self.assertAlmostEqual(metrics["mean_dice"], 0.0, places=4)
        row = metrics["per_class"][0]
        self.assertEqual(row["label"], "a")
        self.assertEqual(row["precision"], 0.0)
        self.assertEqual(row["recall"], 0.0)

        both_empty = compute_semantic_metrics([], [], 4, 4)
        self.assertEqual(both_empty["pixel_accuracy"], 1.0)
        self.assertIsNone(both_empty["mean_iou"])
        self.assertIsNone(both_empty["mean_dice"])
        self.assertIsNone(both_empty["frequency_weighted_iou"])
        self.assertEqual(both_empty["per_class"], [])

    def test_polygon_and_rectangle_shapes_in_semantic_map(self) -> None:
        human = [
            make_labelme_shape("road", "rectangle", [[0, 2], [3, 3]]),
            make_labelme_shape("car", "polygon", [[0, 0], [1, 0], [1, 1], [0, 1]]),
        ]
        ai = json.loads(json.dumps(human))
        metrics = compute_semantic_metrics(ai, human, 4, 4)
        self.assertEqual(metrics["pixel_accuracy"], 1.0)
        self.assertEqual(metrics["mean_iou"], 1.0)
        self.assertEqual(metrics["mean_dice"], 1.0)
        self.assertEqual({row["label"] for row in metrics["per_class"]}, {"road", "car"})

    def test_unsupported_shapes_ignored_and_bad_dimensions_raise(self) -> None:
        point = make_labelme_shape("dot", "point", [[1, 1]])
        human = [_solid_mask_shape("a", 2, 2, (0, 0)), point]
        metrics = compute_semantic_metrics(human, human, 4, 4)
        self.assertEqual(metrics["mean_iou"], 1.0)
        with self.assertRaises(DataValidationError):
            compute_semantic_metrics([], [], 0, 4)

    def test_mask_partially_outside_canvas_is_clipped(self) -> None:
        # Mask origin negative: only the 2x2 in-bounds part should count.
        shape = _solid_mask_shape("a", 4, 4, (-2, -2))
        metrics = compute_semantic_metrics([shape], [shape], 4, 4)
        row = metrics["per_class"][0]
        self.assertEqual(row["gt_pixels"], 4)
        self.assertEqual(row["iou"], 1.0)

    def test_aggregate_semantic_metrics(self) -> None:
        human1 = [
            _solid_mask_shape("a", 2, 4, (0, 0)),
            _solid_mask_shape("b", 2, 2, (4, 0)),
        ]
        ai1 = [
            _solid_mask_shape("a", 2, 4, (1, 0)),
            _solid_mask_shape("b", 2, 2, (4, 2)),
        ]
        block1 = compute_semantic_metrics(ai1, human1, 8, 4)

        identical = _solid_mask_shape("a", 4, 4, (0, 0))
        block2 = compute_semantic_metrics([identical], [identical], 4, 4)

        agg = aggregate_semantic_metrics([block1, block2])
        self.assertEqual(agg["images"], 2)
        self.assertEqual(agg["pixels_total"], 48)
        self.assertEqual(agg["pixels_correct"], 32)
        self.assertAlmostEqual(agg["pixel_accuracy"], 32 / 48, places=4)
        by_label = {row["label"]: row for row in agg["per_class"]}
        self.assertAlmostEqual(by_label["a"]["iou"], 20 / 28, places=4)
        self.assertAlmostEqual(by_label["a"]["dice"], 40 / 48, places=4)
        self.assertEqual(by_label["a"]["gt_pixels"], 24)
        self.assertEqual(by_label["a"]["pred_pixels"], 24)
        self.assertAlmostEqual(by_label["b"]["iou"], 0.0, places=4)
        self.assertAlmostEqual(agg["mean_iou"], ((20 / 28) + 0.0) / 2, places=3)
        self.assertAlmostEqual(agg["mean_dice"], ((40 / 48) + 0.0) / 2, places=3)
        self.assertAlmostEqual(
            agg["frequency_weighted_iou"], (20 / 28) * 24 / 28, places=3
        )

        empty = aggregate_semantic_metrics([])
        self.assertEqual(empty["images"], 0)
        self.assertIsNone(empty["pixel_accuracy"])
        self.assertIsNone(empty["mean_iou"])
        self.assertIsNone(empty["mean_dice"])


class TestSegmentationSampleData(unittest.TestCase):
    def test_generate_segmentation_sample_data_and_immutability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "seg"
            result = generate_segmentation_sample_data(data_dir, force=False)
            self.assertEqual(result["images_created"], 4)
            raw_dir = data_dir / "raw"
            for idx in range(1, 5):
                self.assertTrue((raw_dir / f"seg_0{idx}.png").is_file())
            verify_manifest(raw_dir)

            truth = load_json(data_dir / "sample_meta" / "segmentation_truth.json")
            self.assertEqual(truth["task"], "segmentation")
            self.assertEqual(len(truth["images"]), 4)
            shape_types = set()
            for filename, meta in truth["images"].items():
                for obj in meta["objects"]:
                    shape_types.add(obj["shape_type"])
                    shape = make_labelme_shape(
                        obj["label"],
                        obj["shape_type"],
                        obj["points"],
                        "truth",
                        mask=obj.get("mask") if obj["shape_type"] == "mask" else None,
                    )
                    doc = _doc_with_shapes(filename, meta["width"], meta["height"], [shape])
                    validate_labelme_doc(doc, f"{filename}.json")
            self.assertEqual(shape_types, {"polygon", "mask"})

            # Refuses to overwrite existing raw data without force
            with self.assertRaises(PipelineError):
                generate_segmentation_sample_data(data_dir, force=False)

            # Tampering with a raw image must fail manifest verification
            img = raw_dir / "seg_01.png"
            img.write_bytes(img.read_bytes() + b"tampered")
            with self.assertRaises(ImmutabilityError):
                verify_manifest(raw_dir)

            # force=True regenerates and restores a valid manifest
            generate_segmentation_sample_data(data_dir, force=True)
            verify_manifest(raw_dir)

    def test_segmentation_data_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "segdata"
            rc = seg_data_main(["--data-dir", str(data_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((data_dir / "raw" / "seg_04.png").is_file())
            self.assertTrue((data_dir / "sample_meta" / "segmentation_truth.json").is_file())


class TestSegmentationProvidersAndCorrection(unittest.TestCase):
    def _prepared_data(self, tmp: str) -> Path:
        data_dir = Path(tmp) / "seg"
        generate_segmentation_sample_data(data_dir, force=False)
        return data_dir

    def test_provider_selection_and_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepared_data(tmp)
            provider = build_provider("mock", data_dir, task="segmentation")
            self.assertIsInstance(provider, MockSegmentationProvider)
            self.assertEqual(provider.name, "mock-seg")
            self.assertIsInstance(build_provider("mock-seg", data_dir), MockSegmentationProvider)
            write_json(data_dir / "sample_meta" / "synthetic_truth.json", {"images": {}})
            self.assertIsInstance(build_provider("mock", data_dir), MockVisionProvider)
            with self.assertRaises(PipelineError):
                build_provider("does-not-exist", data_dir, task="segmentation")

            shapes_a = provider.predict(data_dir / "raw" / "seg_01.png", 640, 480)
            shapes_b = provider.predict(data_dir / "raw" / "seg_01.png", 640, 480)
            self.assertEqual(shapes_a, shapes_b)  # deterministic
            self.assertEqual(len(shapes_a), 4)
            self.assertEqual([s["label"] for s in shapes_a], ["road", "tree", "car", "person"])
            self.assertEqual([s["shape_type"] for s in shapes_a], ["polygon", "mask", "polygon", "polygon"])

            seg_03_shapes = provider.predict(data_dir / "raw" / "seg_03.png", 640, 480)
            self.assertEqual(len(seg_03_shapes), 6)  # 5 truth objects + 1 hallucinated mask
            self.assertEqual(sum(1 for s in seg_03_shapes if s["shape_type"] == "mask"), 3)
            self.assertTrue(any(s["description"] == "mock:false_positive" for s in seg_03_shapes))

            with self.assertRaises(PipelineError):
                provider.predict(data_dir / "raw" / "unknown.png", 10, 10)

    def test_prelabel_segmentation_directory_validates_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepared_data(tmp)
            provider = build_provider("mock", data_dir, task="segmentation")
            out_dir = data_dir / "prelabeled"
            result = prelabel_directory(data_dir / "raw", out_dir, provider)
            self.assertEqual(result["images_processed"], 4)
            self.assertEqual(result["shapes_predicted"], 17)
            for json_path in sorted(out_dir.glob("*.json")):
                doc = validate_labelme_doc(load_json(json_path), json_path.name)
                self.assertEqual(doc["imageWidth"], 640)
                self.assertEqual(doc["imageHeight"], 480)

    def test_simulate_human_preserves_masks_and_prelabels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepared_data(tmp)
            provider = build_provider("mock", data_dir, task="segmentation")
            prelabeled_dir = data_dir / "prelabeled"
            prelabel_directory(data_dir / "raw", prelabeled_dir, provider)
            pre_hashes = {
                p.name: sha256_file(p) for p in sorted(prelabeled_dir.glob("*.json"))
            }
            corrected_dir = data_dir / "corrected"
            result = simulate_human_corrections(
                raw_dir=data_dir / "raw",
                prelabeled_dir=prelabeled_dir,
                corrected_dir=corrected_dir,
                truth_path=data_dir / "sample_meta" / "segmentation_truth.json",
                overwrite=True,
            )
            self.assertEqual(result["images_corrected"], 4)
            for name, digest in pre_hashes.items():
                self.assertEqual(sha256_file(prelabeled_dir / name), digest)

            corrected_02 = validate_labelme_doc(
                load_json(corrected_dir / "seg_02.json"), "seg_02.json"
            )
            self.assertEqual(len(corrected_02["shapes"]), 4)
            masks = [s for s in corrected_02["shapes"] if s["shape_type"] == "mask"]
            self.assertEqual(len(masks), 1)
            self.assertTrue(masks[0]["mask"])
            # imagePath points back to raw image relative to corrected dir
            self.assertTrue((corrected_dir / corrected_02["imagePath"]).resolve().is_file())

            times = load_json(corrected_dir / "correction_times.json")
            self.assertEqual(set(times["images"]), {"seg_01.png", "seg_02.png", "seg_03.png", "seg_04.png"})
            self.assertTrue(all(v > 0 for v in times["images"].values()))


class TestSegmentationEndToEnd(unittest.TestCase):
    def test_run_all_segmentation_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "seg"
            reports_dir = Path(tmp) / "reports"
            metrics = run_all(
                data_dir=data_dir,
                reports_dir=reports_dir,
                task="segmentation",
            )
            s = metrics["summary"]
            self.assertEqual(s["images_evaluated"], 4)
            self.assertEqual(s["total_ai_shapes"], 17)
            self.assertEqual(s["total_human_shapes"], 17)
            for key in ("accepted", "edited", "relabeled", "rejected", "added"):
                self.assertGreater(s[key], 0, f"expected non-zero {key}")
            self.assertTrue(0.0 < s["acceptance_rate"] < 1.0)
            self.assertTrue(0.0 < s["mean_iou"] <= 1.0)
            self.assertGreater(s["total_time_saved_sec"], 0)

            seg = metrics["segmentation_summary"]
            self.assertEqual(seg["images"], 4)
            self.assertTrue(0.0 < seg["mean_iou"] < 1.0)
            self.assertTrue(0.0 < seg["mean_dice"] < 1.0)
            self.assertTrue(0.8 < seg["pixel_accuracy"] < 1.0)
            self.assertEqual({row["label"] for row in seg["per_class"]}, {"road", "tree", "car", "person"})
            for row in metrics["per_image"]:
                self.assertIn("segmentation", row)
                self.assertIn("mean_iou", row["segmentation"])
                self.assertIn("mean_dice", row["segmentation"])
                self.assertIn("per_class", row["segmentation"])

            verify_manifest(data_dir / "raw")
            json_path = reports_dir / "metrics.json"
            csv_path = reports_dir / "metrics.csv"
            dash_path = reports_dir / "dashboard.html"
            self.assertTrue(json_path.is_file())
            self.assertTrue(csv_path.is_file())
            self.assertTrue(dash_path.is_file())
            csv_text = csv_path.read_text(encoding="utf-8")
            self.assertIn("seg_miou", csv_text.splitlines()[0])
            self.assertIn("seg_mean_dice", csv_text.splitlines()[0])
            # 4 image rows + header
            self.assertEqual(len(csv_text.strip().splitlines()), 5)

            html_text = dash_path.read_text(encoding="utf-8")
            for needle in (
                "Semantic mIoU",
                "Mean Dice (F1)",
                "Pixel Accuracy",
                "Semantic Segmentation by Class",
                "Segmentation + Instance",
                "Seg mIoU",
                "Mask IoU",
                "road",
            ):
                self.assertIn(needle, html_text)
            self.assertIn("<svg", html_text)

            # Re-running reuses immutable sample data and produces the same metrics
            metrics_again = run_all(data_dir=data_dir, reports_dir=reports_dir, task="segmentation")
            self.assertEqual(metrics_again["summary"], metrics["summary"])
            self.assertEqual(metrics_again["segmentation_summary"], metrics["segmentation_summary"])
            verify_manifest(data_dir / "raw")

    def test_invalid_task_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PipelineError):
                run_all(Path(tmp) / "d", Path(tmp) / "r", task="classification")

    def test_metrics_without_segmentation_flag_stays_backward_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "seg"
            reports_dir = Path(tmp) / "reports"
            run_all(data_dir=data_dir, reports_dir=reports_dir, task="segmentation")
            detection_style = compute_dataset_metrics(
                prelabeled_dir=data_dir / "prelabeled",
                corrected_dir=data_dir / "corrected",
                baseline_path=data_dir / "raw" / "manual_baseline.json",
                correction_times_path=data_dir / "corrected" / "correction_times.json",
            )
            self.assertNotIn("segmentation_summary", detection_style)
            self.assertNotIn("task", detection_style)
            self.assertTrue(all("segmentation" not in row for row in detection_style["per_image"]))
            # Mask shapes still get numeric mask IoU without segmentation flag
            self.assertTrue(all(row["total_ai_shapes"] > 0 for row in detection_style["per_image"]))

            jp, cp = write_metrics_reports(detection_style, Path(tmp) / "plain_reports")
            header = cp.read_text(encoding="utf-8").splitlines()[0]
            self.assertNotIn("seg_miou", header)
            self.assertTrue(jp.is_file())

    def test_cli_segmentation_and_both_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "seg"
            reports_dir = Path(tmp) / "reports"
            rc = pipeline_main(
                ["--task", "segmentation", "--data-dir", str(data_dir), "--reports-dir", str(reports_dir)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((reports_dir / "metrics.json").is_file())
            self.assertTrue((reports_dir / "dashboard.html").is_file())

            rc_again = pipeline_main(
                ["--task", "segmentation", "--data-dir", str(data_dir), "--reports-dir", str(reports_dir)]
            )
            self.assertEqual(rc_again, 0)

            both_root = Path(tmp) / "both"
            rc_both = pipeline_main(
                [
                    "--task",
                    "both",
                    "--data-dir",
                    str(both_root / "data"),
                    "--reports-dir",
                    str(both_root / "reports"),
                ]
            )
            self.assertEqual(rc_both, 0)
            self.assertTrue((both_root / "reports" / "metrics.json").is_file())
            self.assertTrue((both_root / "reports" / "dashboard.html").is_file())
            self.assertTrue((both_root / "reports" / "segmentation" / "metrics.json").is_file())
            self.assertTrue((both_root / "reports" / "segmentation" / "dashboard.html").is_file())
            seg_metrics = load_json(both_root / "reports" / "segmentation" / "metrics.json")
            self.assertIn("segmentation_summary", seg_metrics)

    def test_dashboard_escapes_segmentation_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "seg"
            reports_dir = Path(tmp) / "reports"
            metrics = run_all(data_dir=data_dir, reports_dir=reports_dir, task="segmentation")
            metrics["segmentation_summary"]["per_class"][0]["label"] = '<script>alert("x")</script>'
            metrics["warnings"] = ["<img src=x onerror=alert(1)>"]
            rendered = render_dashboard_html(metrics)
            self.assertIn("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;", rendered)
            self.assertIn("&lt;img src=x onerror=alert(1)&gt;", rendered)
            self.assertNotIn('<script>alert("x")</script>', rendered)
            self.assertNotIn("<img src=x onerror=alert(1)>", rendered)


class TestDetectionRegressionWithSegmentationCode(unittest.TestCase):
    def test_detection_pipeline_unchanged_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            reports_dir = Path(tmp) / "reports"
            metrics = run_all(data_dir=data_dir, reports_dir=reports_dir)
            self.assertNotIn("segmentation_summary", metrics)
            s = metrics["summary"]
            self.assertEqual(s["images_evaluated"], 6)
            self.assertEqual(s["total_ai_shapes"], 21)
            self.assertEqual(s["accepted"], 12)
            self.assertEqual(s["edited"], 6)
            self.assertEqual(s["relabeled"], 1)
            self.assertEqual(s["rejected"], 2)
            self.assertEqual(s["added"], 2)
            self.assertEqual(s["total_baseline_sec"], 455.0)
            self.assertAlmostEqual(s["total_time_saved_sec"], 299.5, places=1)
            dash = (reports_dir / "dashboard.html").read_text(encoding="utf-8")
            self.assertNotIn("Semantic mIoU", dash)
            self.assertIn("Acceptance Rate", dash)


if __name__ == "__main__":
    unittest.main()
