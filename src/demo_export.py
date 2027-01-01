"""Export the real sample datasets and generated reports for the static GitHub Pages demo.

Reads the same ``data/`` and ``reports/`` files the offline pipeline produces,
computes exact pairwise shape IoUs with the real Python metric engine, and
writes ``docs/assets/demo-data.js`` plus copied sample images/reports so the
browser demo behaves like the installed pipeline at default thresholds.

Usage::

    python -m src.demo_export
    python -m src.demo_export --docs-dir docs --data-dir data --reports-dir reports
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from .annotate import CORRECTION_TIMES_FILENAME
from .io_utils import (
    SUPPORTED_SHAPE_TYPES,
    PipelineError,
    load_json,
    validate_labelme_doc,
)
from .metrics import (
    DEFAULT_ACCEPT_IOU_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    compute_shape_iou,
)

DEMO_DATA_FILENAME = "demo-data.js"
DEMO_SCHEMA_VERSION = 1


def _shape_is_evaluable(shape: dict[str, Any]) -> bool:
    """Mirror the pipeline's supported-shape filter for pairwise IoU precomputation."""
    stype = shape.get("shape_type")
    pts = shape.get("points") or []
    if stype not in SUPPORTED_SHAPE_TYPES:
        return False
    if stype == "rectangle" and len(pts) < 2:
        return False
    if stype == "polygon" and len(pts) < 3:
        return False
    if stype == "mask" and len(pts) != 2:
        return False
    return True


def _load_timing_map(path: Path, label: str) -> dict[str, float]:
    if not path.exists():
        raise PipelineError(f"Missing {label} timing file: {path}")
    payload = load_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), dict):
        raise PipelineError(f"{path}: expected JSON object with an 'images' mapping.")
    result: dict[str, float] = {}
    for name, value in payload["images"].items():
        if isinstance(value, (int, float)) and value >= 0:
            result[str(name)] = float(value)
    return result


def _export_task(
    *,
    task_id: str,
    title: str,
    kicker: str,
    description: str,
    provider: str,
    data_dir: Path,
    reports_dir: Path,
    docs_dir: Path,
    has_segmentation: bool,
) -> dict[str, Any]:
    raw_dir = data_dir / "raw"
    prelabeled_dir = data_dir / "prelabeled"
    corrected_dir = data_dir / "corrected"
    report_json = reports_dir / "metrics.json"

    if not raw_dir.is_dir():
        raise PipelineError(f"Raw sample directory not found: {raw_dir}")
    if not prelabeled_dir.is_dir() or not corrected_dir.is_dir():
        raise PipelineError(
            f"Expected prelabeled/ and corrected/ directories under {data_dir}. "
            "Run `python run_pipeline.py` first to generate the sample pipeline outputs."
        )
    if not report_json.is_file():
        raise PipelineError(
            f"Metrics report not found: {report_json}. "
            "Run `python run_pipeline.py --task both` first."
        )

    expected_report = load_json(report_json)
    expected_seg_blocks: dict[str, dict[str, Any]] = {}
    if has_segmentation:
        for row in expected_report.get("per_image", []):
            if isinstance(row.get("segmentation"), dict):
                expected_seg_blocks[row["image"]] = row["segmentation"]

    baseline_times = _load_timing_map(raw_dir / "manual_baseline.json", "manual baseline")
    correction_times = _load_timing_map(
        corrected_dir / CORRECTION_TIMES_FILENAME, "human correction"
    )

    ai_files = {p.stem: p for p in prelabeled_dir.glob("*.json") if p.is_file()}
    hu_files = {
        p.stem: p
        for p in corrected_dir.glob("*.json")
        if p.is_file() and p.name != CORRECTION_TIMES_FILENAME
    }
    stems = sorted(set(ai_files) & set(hu_files))
    if not stems:
        raise PipelineError(f"No matching sample JSON pairs found under {data_dir}")

    images_dir = docs_dir / "assets" / "samples"
    images_dir.mkdir(parents=True, exist_ok=True)

    images_payload: list[dict[str, Any]] = []
    for stem in stems:
        ai_doc = validate_labelme_doc(load_json(ai_files[stem]), ai_files[stem])
        hu_doc = validate_labelme_doc(load_json(hu_files[stem]), hu_files[stem])
        image_name = Path(hu_doc["imagePath"]).name
        raw_image_path = raw_dir / image_name
        if not raw_image_path.is_file():
            raise PipelineError(f"Sample image missing for {image_name}: {raw_image_path}")

        shutil.copy2(raw_image_path, images_dir / image_name)

        ai_shapes = ai_doc["shapes"]
        human_shapes = hu_doc["shapes"]
        pair_ious: list[list[float | None]] = []
        for ai_shape in ai_shapes:
            ai_evaluable = _shape_is_evaluable(ai_shape)
            row: list[float | None] = []
            for hu_shape in human_shapes:
                if ai_evaluable and _shape_is_evaluable(hu_shape):
                    row.append(float(compute_shape_iou(ai_shape, hu_shape)))
                else:
                    row.append(None)
            pair_ious.append(row)

        entry: dict[str, Any] = {
            "stem": stem,
            "name": image_name,
            "image": f"assets/samples/{image_name}",
            "width": int(hu_doc["imageWidth"]),
            "height": int(hu_doc["imageHeight"]),
            "ai_shapes": ai_shapes,
            "human_shapes": human_shapes,
            "pair_ious": pair_ious,
            "baseline_sec": baseline_times.get(image_name),
            "corrected_sec": correction_times.get(image_name),
        }
        if has_segmentation:
            entry["segmentation"] = expected_seg_blocks.get(image_name)
        images_payload.append(entry)

    return {
        "id": task_id,
        "title": title,
        "kicker": kicker,
        "description": description,
        "provider": provider,
        "hasSegmentation": has_segmentation,
        "images": images_payload,
        "expected": {
            "thresholds": expected_report.get("thresholds", {}),
            "timing_source": expected_report.get("timing_source", "simulated"),
            "summary": expected_report.get("summary", {}),
            "segmentation_summary": expected_report.get("segmentation_summary"),
            "warnings": expected_report.get("warnings", []),
        },
    }


def _copy_reports(reports_dir: Path, docs_dir: Path) -> list[str]:
    out_dir = docs_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    pairs = [
        (
            reports_dir / "dashboard.html",
            out_dir / "detection-dashboard.html",
        ),
        (reports_dir / "metrics.json", out_dir / "detection-metrics.json"),
        (reports_dir / "metrics.csv", out_dir / "detection-metrics.csv"),
        (
            reports_dir / "segmentation" / "dashboard.html",
            out_dir / "segmentation-dashboard.html",
        ),
        (
            reports_dir / "segmentation" / "metrics.json",
            out_dir / "segmentation-metrics.json",
        ),
        (
            reports_dir / "segmentation" / "metrics.csv",
            out_dir / "segmentation-metrics.csv",
        ),
    ]
    for src, dst in pairs:
        if not src.is_file():
            raise PipelineError(
                f"Report file not found: {src}. Run `python run_pipeline.py --task both` first."
            )
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied


def export_demo_data(
    docs_dir: Path = Path("docs"),
    data_dir: Path = Path("data"),
    reports_dir: Path = Path("reports"),
) -> dict[str, Any]:
    """Build ``docs/assets/demo-data.js`` and copy images/reports into ``docs_dir``."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = docs_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    detection_task = _export_task(
        task_id="detection",
        title="Object detection & annotation",
        kicker="Rectangles + polygons",
        description=(
            "Compare deterministic offline mock pre-labels against simulated human "
            "corrections across six 640x480 synthetic scenes."
        ),
        provider="mock",
        data_dir=data_dir,
        reports_dir=reports_dir,
        docs_dir=docs_dir,
        has_segmentation=False,
    )
    segmentation_task = _export_task(
        task_id="segmentation",
        title="Segmentation",
        kicker="Polygons + LabelMe masks",
        description=(
            "Review polygon and base64 PNG mask pre-labels against simulated human "
            "corrections with instance IoU and pixel-level semantic metrics."
        ),
        provider="mock-seg",
        data_dir=data_dir / "segmentation",
        reports_dir=reports_dir / "segmentation",
        docs_dir=docs_dir,
        has_segmentation=True,
    )

    payload: dict[str, Any] = {
        "meta": {
            "schemaVersion": DEMO_SCHEMA_VERSION,
            "note": (
                "Synthetic sample data and simulated corrections generated by this repo. "
                "Pairwise IoUs were precomputed with the real Python metrics engine."
            ),
            "defaults": {
                "iou_threshold": DEFAULT_IOU_THRESHOLD,
                "accept_iou_threshold": DEFAULT_ACCEPT_IOU_THRESHOLD,
            },
            "sampleData": True,
        },
        "tasks": {
            "detection": detection_task,
            "segmentation": segmentation_task,
        },
    }

    js_path = assets_dir / DEMO_DATA_FILENAME
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    js_text = (
        "// Generated by `python -m src.demo_export` — do not edit by hand.\n"
        f"window.PRELABEL_DEMO_DATA = {body};\n"
    )
    js_path.write_text(js_text, encoding="utf-8", newline="\n")

    (docs_dir / ".nojekyll").write_text("", encoding="utf-8", newline="\n")
    copied_reports = _copy_reports(reports_dir, docs_dir)

    return {
        "demo_data": str(js_path),
        "images_copied": len(detection_task["images"]) + len(segmentation_task["images"]),
        "reports_copied": copied_reports,
        "tasks": {
            "detection": len(detection_task["images"]),
            "segmentation": len(segmentation_task["images"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export sample data and reports for the static GitHub Pages demo."
    )
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    result = export_demo_data(
        docs_dir=args.docs_dir, data_dir=args.data_dir, reports_dir=args.reports_dir
    )
    print(f"Wrote {result['demo_data']}")
    print(
        f"Copied {result['images_copied']} sample images and "
        f"{len(result['reports_copied'])} report files into {args.docs_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
