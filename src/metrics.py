"""Evaluation metrics comparing AI pre-labels against human LabelMe corrections.

Computes:
- Shape-level IoU (exact continuous area for rectangle-vs-rectangle; bounding-box
  clipped Pillow rasterization for polygons)
- Acceptance rate (AI shapes accepted unchanged at IoU >= accept_iou_threshold)
- Match rate (AI shapes kept with same label at IoU >= iou_threshold)
- Relabeled, rejected (false positive), and added (missed object) counts
- Time saved against the manual baseline (`baseline_sec - corrected_sec`)

Writes `reports/metrics.json` and `reports/metrics.csv`.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from .io_utils import (
    SUPPORTED_SHAPE_TYPES,
    DataValidationError,
    PipelineError,
    load_json,
    validate_labelme_doc,
    write_json,
)
from .segmentation import (
    aggregate_semantic_metrics,
    compute_mask_shape_iou,
    compute_semantic_metrics,
)

DEFAULT_IOU_THRESHOLD = 0.50
DEFAULT_ACCEPT_IOU_THRESHOLD = 0.90
MAX_RASTER_SIDE = 2048
CORRECTION_TIMES_FILENAME = "correction_times.json"


def _normalize_rect(points: list[list[float]]) -> tuple[float, float, float, float]:
    """Convert a 2-point (or multi-point) rectangle into (min_x, min_y, max_x, max_y)."""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _rect_iou(
    rect_a: tuple[float, float, float, float],
    rect_b: tuple[float, float, float, float],
) -> float:
    """Compute exact continuous IoU between two axis-aligned rectangles."""
    ax1, ay1, ax2, ay2 = rect_a
    bx1, by1, bx2, by2 = rect_b
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 and area_b <= 0.0:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _shape_to_polygon_points(shape: dict[str, Any]) -> list[tuple[float, float]]:
    """Convert a rectangle or polygon shape into a list of (x, y) polygon vertices."""
    shape_type = shape["shape_type"]
    pts = [(float(p[0]), float(p[1])) for p in shape["points"]]
    if shape_type == "rectangle":
        x1, y1, x2, y2 = _normalize_rect(shape["points"])
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    if shape_type == "polygon":
        return pts
    raise DataValidationError(f"Unsupported shape_type '{shape_type}'.")


def _polygon_iou(
    poly_a: list[tuple[float, float]],
    poly_b: list[tuple[float, float]],
) -> float:
    """Compute rasterized IoU between two polygons on a local union bounding box."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0

    all_x = [p[0] for p in poly_a] + [p[0] for p in poly_b]
    all_y = [p[1] for p in poly_a] + [p[1] for p in poly_b]
    min_x = math.floor(min(all_x))
    min_y = math.floor(min(all_y))
    max_x = math.ceil(max(all_x))
    max_y = math.ceil(max(all_y))

    width = max_x - min_x + 1
    height = max_y - min_y + 1
    if width <= 0 or height <= 0:
        return 0.0

    scale = 1.0
    longest = max(width, height)
    if longest > MAX_RASTER_SIDE:
        scale = MAX_RASTER_SIDE / float(longest)
        width = max(1, int(math.ceil(width * scale)))
        height = max(1, int(math.ceil(height * scale)))

    def shift(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [((x - min_x) * scale, (y - min_y) * scale) for x, y in poly]

    mask_a = Image.new("L", (width, height), 0)
    mask_b = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask_a).polygon(shift(poly_a), fill=255, outline=255)
    ImageDraw.Draw(mask_b).polygon(shift(poly_b), fill=255, outline=255)

    inter = ImageChops.darker(mask_a, mask_b).tobytes().count(255)
    union = ImageChops.lighter(mask_a, mask_b).tobytes().count(255)
    if union == 0:
        return 0.0
    return inter / float(union)


def compute_shape_iou(shape_a: dict[str, Any], shape_b: dict[str, Any]) -> float:
    """Compute IoU between two LabelMe shapes (rectangle, polygon, and/or mask)."""
    type_a = shape_a["shape_type"]
    type_b = shape_b["shape_type"]
    if type_a not in SUPPORTED_SHAPE_TYPES or type_b not in SUPPORTED_SHAPE_TYPES:
        raise DataValidationError(f"Unsupported shape types: '{type_a}' vs '{type_b}'.")

    if type_a == "mask" or type_b == "mask":
        return compute_mask_shape_iou(shape_a, shape_b)

    if type_a == "rectangle" and type_b == "rectangle":
        return _rect_iou(_normalize_rect(shape_a["points"]), _normalize_rect(shape_b["points"]))

    return _polygon_iou(_shape_to_polygon_points(shape_a), _shape_to_polygon_points(shape_b))


def _filter_supported_shapes(
    shapes: list[dict[str, Any]],
    source_label: str,
    image_name: str,
    warnings: list[str],
) -> list[dict[str, Any]]:
    """Keep supported shapes with enough vertices; record warnings for skipped ones."""
    valid: list[dict[str, Any]] = []
    for idx, shape in enumerate(shapes):
        stype = shape["shape_type"]
        pts = shape["points"]
        if stype not in SUPPORTED_SHAPE_TYPES:
            warnings.append(
                f"{image_name} ({source_label}): skipped shape[{idx}] with unsupported shape_type '{stype}'."
            )
            continue
        if stype == "rectangle" and len(pts) < 2:
            warnings.append(
                f"{image_name} ({source_label}): skipped rectangle shape[{idx}] with fewer than 2 points."
            )
            continue
        if stype == "polygon" and len(pts) < 3:
            warnings.append(
                f"{image_name} ({source_label}): skipped polygon shape[{idx}] with fewer than 3 points."
            )
            continue
        if stype == "mask" and len(pts) != 2:
            warnings.append(
                f"{image_name} ({source_label}): skipped mask shape[{idx}] with {len(pts)} points (expected 2)."
            )
            continue
        valid.append(shape)
    return valid


def _greedy_match(
    ai_shapes: list[dict[str, Any]],
    human_shapes: list[dict[str, Any]],
    ai_indices: set[int],
    human_indices: set[int],
    same_label: bool,
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Greedily match highest-IoU shape pairs meeting `iou_threshold`."""
    candidates: list[tuple[float, int, int]] = []
    for ai_idx in ai_indices:
        ai_shape = ai_shapes[ai_idx]
        for hu_idx in human_indices:
            hu_shape = human_shapes[hu_idx]
            labels_equal = ai_shape["label"] == hu_shape["label"]
            if same_label != labels_equal:
                continue
            iou = compute_shape_iou(ai_shape, hu_shape)
            if iou >= iou_threshold:
                candidates.append((iou, ai_idx, hu_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matches: list[tuple[int, int, float]] = []
    for iou, ai_idx, hu_idx in candidates:
        if ai_idx in ai_indices and hu_idx in human_indices:
            matches.append((ai_idx, hu_idx, iou))
            ai_indices.remove(ai_idx)
            human_indices.remove(hu_idx)
    return matches


def evaluate_image(
    image_name: str,
    ai_shapes_raw: list[dict[str, Any]],
    human_shapes_raw: list[dict[str, Any]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    accept_iou_threshold: float = DEFAULT_ACCEPT_IOU_THRESHOLD,
    baseline_sec: float | None = None,
    corrected_sec: float | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Compare AI vs human shapes for a single image and compute metrics."""
    warn_list = warnings if warnings is not None else []
    ai_shapes = _filter_supported_shapes(ai_shapes_raw, "ai", image_name, warn_list)
    human_shapes = _filter_supported_shapes(human_shapes_raw, "human", image_name, warn_list)

    unmatched_ai = set(range(len(ai_shapes)))
    unmatched_human = set(range(len(human_shapes)))

    same_label_matches = _greedy_match(
        ai_shapes, human_shapes, unmatched_ai, unmatched_human, same_label=True, iou_threshold=iou_threshold
    )
    relabel_matches = _greedy_match(
        ai_shapes, human_shapes, unmatched_ai, unmatched_human, same_label=False, iou_threshold=iou_threshold
    )

    accepted = 0
    edited = 0
    shape_details: list[dict[str, Any]] = []
    same_label_ious: list[float] = []

    for ai_idx, hu_idx, iou in same_label_matches:
        outcome = "accepted" if iou >= accept_iou_threshold else "edited"
        if outcome == "accepted":
            accepted += 1
        else:
            edited += 1
        same_label_ious.append(iou)
        shape_details.append(
            {
                "outcome": outcome,
                "ai_label": ai_shapes[ai_idx]["label"],
                "human_label": human_shapes[hu_idx]["label"],
                "shape_type": human_shapes[hu_idx]["shape_type"],
                "iou": round(iou, 4),
            }
        )

    for ai_idx, hu_idx, iou in relabel_matches:
        shape_details.append(
            {
                "outcome": "relabeled",
                "ai_label": ai_shapes[ai_idx]["label"],
                "human_label": human_shapes[hu_idx]["label"],
                "shape_type": human_shapes[hu_idx]["shape_type"],
                "iou": round(iou, 4),
            }
        )

    for ai_idx in sorted(unmatched_ai):
        shape_details.append(
            {
                "outcome": "rejected",
                "ai_label": ai_shapes[ai_idx]["label"],
                "human_label": None,
                "shape_type": ai_shapes[ai_idx]["shape_type"],
                "iou": 0.0,
            }
        )

    for hu_idx in sorted(unmatched_human):
        shape_details.append(
            {
                "outcome": "added",
                "ai_label": None,
                "human_label": human_shapes[hu_idx]["label"],
                "shape_type": human_shapes[hu_idx]["shape_type"],
                "iou": 0.0,
            }
        )

    total_ai = len(ai_shapes)
    total_human = len(human_shapes)
    relabeled = len(relabel_matches)
    rejected = len(unmatched_ai)
    added = len(unmatched_human)

    acceptance_rate = (accepted / total_ai) if total_ai > 0 else None
    match_rate = ((accepted + edited) / total_ai) if total_ai > 0 else None
    mean_iou = (sum(same_label_ious) / len(same_label_ious)) if same_label_ious else None

    time_saved_sec: float | None = None
    time_saved_pct: float | None = None
    if baseline_sec is not None and corrected_sec is not None:
        time_saved_sec = baseline_sec - corrected_sec
        if baseline_sec > 0:
            time_saved_pct = (time_saved_sec / baseline_sec) * 100.0
        else:
            warn_list.append(
                f"{image_name}: manual baseline time is <= 0s ({baseline_sec}); skipping percentage saved."
            )

    return {
        "image": image_name,
        "total_ai_shapes": total_ai,
        "total_human_shapes": total_human,
        "accepted": accepted,
        "edited": edited,
        "relabeled": relabeled,
        "rejected": rejected,
        "added": added,
        "acceptance_rate": round(acceptance_rate, 4) if acceptance_rate is not None else None,
        "match_rate": round(match_rate, 4) if match_rate is not None else None,
        "mean_iou": round(mean_iou, 4) if mean_iou is not None else None,
        "baseline_sec": round(baseline_sec, 2) if baseline_sec is not None else None,
        "corrected_sec": round(corrected_sec, 2) if corrected_sec is not None else None,
        "time_saved_sec": round(time_saved_sec, 2) if time_saved_sec is not None else None,
        "time_saved_pct": round(time_saved_pct, 2) if time_saved_pct is not None else None,
        "shapes": shape_details,
    }


def _load_timing_map(path: Path, warnings: list[str], label: str) -> tuple[dict[str, float], str]:
    """Load an optional timing JSON file (`{'images': {filename: seconds}}`)."""
    if not path.exists():
        warnings.append(f"Timing file not found ({label}): {path}")
        return {}, "missing"

    payload = load_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), dict):
        raise DataValidationError(f"{path}: expected JSON object with an 'images' mapping.")

    source = str(payload.get("source", label))
    result: dict[str, float] = {}
    for name, value in payload["images"].items():
        if not isinstance(value, (int, float)) or value < 0:
            warnings.append(f"{path}: invalid timing for '{name}' ({value!r}); ignoring entry.")
            continue
        result[str(name)] = float(value)
    return result, source


def compute_dataset_metrics(
    prelabeled_dir: Path,
    corrected_dir: Path,
    baseline_path: Path,
    correction_times_path: Path,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    accept_iou_threshold: float = DEFAULT_ACCEPT_IOU_THRESHOLD,
    include_segmentation: bool = False,
) -> dict[str, Any]:
    """Evaluate all paired AI and human LabelMe JSONs across the dataset.

    When ``include_segmentation=True``, also computes pixel-level semantic
    segmentation metrics (pixel accuracy, mIoU, mean Dice, per-class stats)
    from polygon / rectangle / mask shapes and stores them per image and in
    the dataset-level ``segmentation_summary`` block.
    """
    if not (0.0 < iou_threshold <= 1.0):
        raise PipelineError(f"iou_threshold must be in (0, 1], got {iou_threshold}.")
    if not (0.0 < accept_iou_threshold <= 1.0):
        raise PipelineError(f"accept_iou_threshold must be in (0, 1], got {accept_iou_threshold}.")
    if accept_iou_threshold < iou_threshold:
        raise PipelineError("accept_iou_threshold must be >= iou_threshold.")

    if not prelabeled_dir.exists():
        raise PipelineError(f"Prelabeled directory not found: {prelabeled_dir}")
    if not corrected_dir.exists():
        raise PipelineError(f"Corrected directory not found: {corrected_dir}")

    ai_files = {p.stem: p for p in prelabeled_dir.glob("*.json") if p.is_file()}
    hu_files = {
        p.stem: p
        for p in corrected_dir.glob("*.json")
        if p.is_file() and p.name != CORRECTION_TIMES_FILENAME
    }

    if not ai_files:
        raise PipelineError(f"No AI pre-label JSON files found in {prelabeled_dir}")
    if not hu_files:
        raise PipelineError(f"No human-corrected JSON files found in {corrected_dir}")

    warnings: list[str] = []
    baseline_times, _ = _load_timing_map(baseline_path, warnings, "baseline")
    correction_times, timing_source = _load_timing_map(correction_times_path, warnings, "correction")

    common_stems = sorted(set(ai_files) & set(hu_files))
    for stem in sorted(set(ai_files) - set(hu_files)):
        warnings.append(f"{stem}.json: present in prelabeled/ but missing in corrected/; skipped.")
    for stem in sorted(set(hu_files) - set(ai_files)):
        warnings.append(f"{stem}.json: present in corrected/ but missing in prelabeled/; skipped.")

    if not common_stems:
        raise PipelineError("No matching JSON filenames found between prelabeled/ and corrected/.")

    per_image: list[dict[str, Any]] = []
    segmentation_blocks: list[dict[str, Any]] = []
    all_matched_ious: list[float] = []
    all_geo_ious: list[float] = []
    paired_baseline_total = 0.0
    paired_corrected_total = 0.0
    paired_timing_count = 0

    totals = {
        "total_ai_shapes": 0,
        "total_human_shapes": 0,
        "accepted": 0,
        "edited": 0,
        "relabeled": 0,
        "rejected": 0,
        "added": 0,
    }

    for stem in common_stems:
        ai_doc = validate_labelme_doc(load_json(ai_files[stem]), ai_files[stem])
        hu_doc = validate_labelme_doc(load_json(hu_files[stem]), hu_files[stem])
        image_name = Path(hu_doc["imagePath"]).name

        base_sec = baseline_times.get(image_name)
        corr_sec = correction_times.get(image_name)
        if base_sec is None:
            warnings.append(f"{image_name}: missing manual baseline time; excluded from time-saved total.")
        if corr_sec is None:
            warnings.append(f"{image_name}: missing human correction time; excluded from time-saved total.")

        if base_sec is not None and corr_sec is not None:
            paired_baseline_total += base_sec
            paired_corrected_total += corr_sec
            paired_timing_count += 1

        img_metrics = evaluate_image(
            image_name=image_name,
            ai_shapes_raw=ai_doc["shapes"],
            human_shapes_raw=hu_doc["shapes"],
            iou_threshold=iou_threshold,
            accept_iou_threshold=accept_iou_threshold,
            baseline_sec=base_sec,
            corrected_sec=corr_sec,
            warnings=warnings,
        )
        if include_segmentation:
            ai_w, ai_h = int(ai_doc["imageWidth"]), int(ai_doc["imageHeight"])
            hu_w, hu_h = int(hu_doc["imageWidth"]), int(hu_doc["imageHeight"])
            if (ai_w, ai_h) != (hu_w, hu_h):
                warnings.append(
                    f"{image_name}: AI image size {ai_w}x{ai_h} differs from human "
                    f"{hu_w}x{hu_h}; using human dimensions for segmentation metrics."
                )
            seg_block = compute_semantic_metrics(
                ai_shapes=ai_doc["shapes"],
                human_shapes=hu_doc["shapes"],
                width=hu_w,
                height=hu_h,
            )
            img_metrics["segmentation"] = seg_block
            segmentation_blocks.append(seg_block)
        per_image.append(img_metrics)

        for key in totals:
            totals[key] += img_metrics[key]
        for shape in img_metrics["shapes"]:
            if shape["outcome"] in {"accepted", "edited"}:
                all_matched_ious.append(shape["iou"])
                all_geo_ious.append(shape["iou"])
            elif shape["outcome"] == "relabeled":
                all_geo_ious.append(shape["iou"])

    total_ai = totals["total_ai_shapes"]
    acceptance_rate = (totals["accepted"] / total_ai) if total_ai > 0 else None
    match_rate = ((totals["accepted"] + totals["edited"]) / total_ai) if total_ai > 0 else None
    mean_iou = (sum(all_matched_ious) / len(all_matched_ious)) if all_matched_ious else None
    mean_geo_iou = (sum(all_geo_ious) / len(all_geo_ious)) if all_geo_ious else None

    total_time_saved_sec: float | None = None
    time_saved_pct: float | None = None
    if paired_timing_count > 0:
        total_time_saved_sec = paired_baseline_total - paired_corrected_total
        if paired_baseline_total > 0:
            time_saved_pct = (total_time_saved_sec / paired_baseline_total) * 100.0

    result: dict[str, Any] = {
        "thresholds": {
            "iou_threshold": iou_threshold,
            "accept_iou_threshold": accept_iou_threshold,
        },
        "timing_source": timing_source,
        "summary": {
            "images_evaluated": len(per_image),
            "images_with_timing": paired_timing_count,
            **totals,
            "acceptance_rate": round(acceptance_rate, 4) if acceptance_rate is not None else None,
            "match_rate": round(match_rate, 4) if match_rate is not None else None,
            "mean_iou": round(mean_iou, 4) if mean_iou is not None else None,
            "mean_geo_iou_including_relabels": round(mean_geo_iou, 4) if mean_geo_iou is not None else None,
            "total_baseline_sec": round(paired_baseline_total, 2) if paired_timing_count > 0 else None,
            "total_corrected_sec": round(paired_corrected_total, 2) if paired_timing_count > 0 else None,
            "total_time_saved_sec": round(total_time_saved_sec, 2) if total_time_saved_sec is not None else None,
            "time_saved_pct": round(time_saved_pct, 2) if time_saved_pct is not None else None,
        },
        "per_image": per_image,
        "warnings": warnings,
    }
    if include_segmentation:
        result["task"] = "segmentation"
        result["segmentation_summary"] = aggregate_semantic_metrics(segmentation_blocks)
    return result


def write_metrics_reports(metrics: dict[str, Any], reports_dir: Path) -> tuple[Path, Path]:
    """Write metrics.json and metrics.csv into `reports_dir`."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "metrics.json"
    csv_path = reports_dir / "metrics.csv"
    write_json(json_path, metrics)

    has_segmentation = any(isinstance(row.get("segmentation"), dict) for row in metrics["per_image"])
    fieldnames = [
        "image",
        "total_ai_shapes",
        "total_human_shapes",
        "accepted",
        "edited",
        "relabeled",
        "rejected",
        "added",
        "acceptance_rate",
        "match_rate",
        "mean_iou",
        "baseline_sec",
        "corrected_sec",
        "time_saved_sec",
        "time_saved_pct",
    ]
    if has_segmentation:
        fieldnames.extend(["seg_miou", "seg_mean_dice", "seg_pixel_accuracy"])
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics["per_image"]:
            csv_row = {key: row.get(key) for key in fieldnames if key in row or not key.startswith("seg_")}
            seg = row.get("segmentation")
            if has_segmentation:
                if isinstance(seg, dict):
                    csv_row["seg_miou"] = seg.get("mean_iou")
                    csv_row["seg_mean_dice"] = seg.get("mean_dice")
                    csv_row["seg_pixel_accuracy"] = seg.get("pixel_accuracy")
                else:
                    csv_row["seg_miou"] = None
                    csv_row["seg_mean_dice"] = None
                    csv_row["seg_pixel_accuracy"] = None
            writer.writerow(csv_row)

    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute AI vs human annotation metrics.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"), help="Reports output directory.")
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--accept-iou-threshold", type=float, default=DEFAULT_ACCEPT_IOU_THRESHOLD)
    parser.add_argument(
        "--task",
        choices=("detection", "segmentation"),
        default="detection",
        help="Evaluation task; 'segmentation' also computes pixel-level semantic metrics.",
    )
    args = parser.parse_args(argv)

    metrics = compute_dataset_metrics(
        prelabeled_dir=args.data_dir / "prelabeled",
        corrected_dir=args.data_dir / "corrected",
        baseline_path=args.data_dir / "raw" / "manual_baseline.json",
        correction_times_path=args.data_dir / "corrected" / CORRECTION_TIMES_FILENAME,
        iou_threshold=args.iou_threshold,
        accept_iou_threshold=args.accept_iou_threshold,
        include_segmentation=(args.task == "segmentation"),
    )
    json_path, csv_path = write_metrics_reports(metrics, args.reports_dir)
    s = metrics["summary"]
    acc_txt = f"{s['acceptance_rate'] * 100:.1f}%" if s["acceptance_rate"] is not None else "N/A"
    iou_txt = f"{s['mean_iou']:.3f}" if s["mean_iou"] is not None else "N/A"
    save_txt = (
        f"{s['total_time_saved_sec']:.1f}s ({s['time_saved_pct']:.1f}%)"
        if s["total_time_saved_sec"] is not None and s["time_saved_pct"] is not None
        else "N/A"
    )
    print(f"Evaluated {s['images_evaluated']} images | Acceptance: {acc_txt} | Mean IoU: {iou_txt} | Time saved: {save_txt}")
    seg_summary = metrics.get("segmentation_summary")
    if isinstance(seg_summary, dict):
        seg_miou = seg_summary.get("mean_iou")
        seg_dice = seg_summary.get("mean_dice")
        seg_acc = seg_summary.get("pixel_accuracy")
        miou_txt = f"{seg_miou:.3f}" if seg_miou is not None else "N/A"
        dice_txt = f"{seg_dice:.3f}" if seg_dice is not None else "N/A"
        acc_px_txt = f"{seg_acc * 100:.1f}%" if seg_acc is not None else "N/A"
        print(
            f"Semantic segmentation | mIoU: {miou_txt} | Mean Dice: {dice_txt} | "
            f"Pixel accuracy: {acc_px_txt}"
        )
    print(f"Wrote {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
