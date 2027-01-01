"""Run the full sample pre-labeling pipeline end to end.

Steps:
1. Generate synthetic sample data in `<data>/raw/` (only if empty or `--force-sample`).
2. Pre-label images into `<data>/prelabeled/` as LabelMe JSONs.
3. Run human correction in `<data>/corrected/` (`--simulate-human` by default, or interactive `labelme`).
4. Compute metrics into `<reports>/metrics.json` and `<reports>/metrics.csv`.
5. Build the standalone HTML dashboard at `<reports>/dashboard.html`.
6. Verify SHA-256 manifest to confirm raw inputs were never modified.

Use `--task segmentation` for polygon/mask segmentation pre-labeling with
pixel-level metrics (mIoU, Dice, pixel accuracy), or `--task both` to run
the detection/annotation and segmentation pipelines together.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.annotate import (
    CORRECTION_TIMES_FILENAME,
    launch_interactive_labelme,
    simulate_human_corrections,
)
from src.dashboard import generate_dashboard
from src.io_utils import PipelineError, verify_manifest
from src.metrics import (
    DEFAULT_ACCEPT_IOU_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    compute_dataset_metrics,
    write_metrics_reports,
)
from src.prelabel import build_provider, prelabel_directory
from src.sample_data import generate_sample_data
from src.segmentation_data import generate_segmentation_sample_data

TASK_DETECTION = "detection"
TASK_SEGMENTATION = "segmentation"
VALID_TASKS = {TASK_DETECTION, TASK_SEGMENTATION}


def run_all(
    data_dir: Path,
    reports_dir: Path,
    provider_name: str = "mock",
    interactive: bool = False,
    force_sample: bool = False,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    accept_iou_threshold: float = DEFAULT_ACCEPT_IOU_THRESHOLD,
    task: str = TASK_DETECTION,
) -> dict[str, object]:
    if task not in VALID_TASKS:
        raise PipelineError(
            f"Unknown pipeline task '{task}'. Expected one of: {sorted(VALID_TASKS)}"
        )

    raw_dir = data_dir / "raw"
    prelabeled_dir = data_dir / "prelabeled"
    corrected_dir = data_dir / "corrected"
    if task == TASK_SEGMENTATION:
        truth_path = data_dir / "sample_meta" / "segmentation_truth.json"
        generate_sample_fn = generate_segmentation_sample_data
    else:
        truth_path = data_dir / "sample_meta" / "synthetic_truth.json"
        generate_sample_fn = generate_sample_data

    if not raw_dir.exists() or not any(raw_dir.iterdir()) or force_sample:
        sample_info = generate_sample_fn(data_dir, force=force_sample)
        print(f"[1/5] Generated {sample_info['images_created']} sample images in {raw_dir}")
    else:
        verify_manifest(raw_dir)
        print(f"[1/5] Using existing immutable sample data in {raw_dir}")

    provider = build_provider(provider_name, data_dir, task=task)
    pre_info = prelabel_directory(raw_dir, prelabeled_dir, provider)
    print(
        f"[2/5] Pre-labeled {pre_info['images_processed']} images "
        f"({pre_info['shapes_predicted']} shapes) with '{provider.name}' provider"
    )

    if interactive:
        ann_info = launch_interactive_labelme(raw_dir, prelabeled_dir, corrected_dir)
    else:
        ann_info = simulate_human_corrections(
            raw_dir, prelabeled_dir, corrected_dir, truth_path, overwrite=True
        )
    print(
        f"[3/5] Completed {ann_info['images_corrected']} corrections "
        f"(mode: {ann_info['source']}) in {corrected_dir}"
    )

    include_segmentation = task == TASK_SEGMENTATION
    metrics = compute_dataset_metrics(
        prelabeled_dir=prelabeled_dir,
        corrected_dir=corrected_dir,
        baseline_path=raw_dir / "manual_baseline.json",
        correction_times_path=corrected_dir / CORRECTION_TIMES_FILENAME,
        iou_threshold=iou_threshold,
        accept_iou_threshold=accept_iou_threshold,
        include_segmentation=include_segmentation,
    )
    json_path, csv_path = write_metrics_reports(metrics, reports_dir)
    s = metrics["summary"]
    print(
        f"[4/5] Metrics saved -> {json_path}, {csv_path} | "
        f"Acceptance: {s['acceptance_rate'] * 100:.1f}% | "
        f"Mean IoU: {s['mean_iou']:.3f} | "
        f"Time saved: {s['time_saved_pct']:.1f}%"
    )
    seg_summary = metrics.get("segmentation_summary")
    if isinstance(seg_summary, dict):
        seg_miou = seg_summary.get("mean_iou")
        seg_dice = seg_summary.get("mean_dice")
        seg_acc = seg_summary.get("pixel_accuracy")
        miou_txt = f"{seg_miou:.3f}" if seg_miou is not None else "N/A"
        dice_txt = f"{seg_dice:.3f}" if seg_dice is not None else "N/A"
        acc_txt = f"{seg_acc * 100:.1f}%" if seg_acc is not None else "N/A"
        print(
            f"      Segmentation -> Semantic mIoU: {miou_txt} | "
            f"Mean Dice: {dice_txt} | Pixel accuracy: {acc_txt}"
        )

    dashboard_path = generate_dashboard(json_path, reports_dir / "dashboard.html")
    print(f"[5/5] Dashboard generated -> {dashboard_path}")

    verify_manifest(raw_dir)
    print(f"Verified SHA-256 manifest: original inputs in {raw_dir} are unchanged.")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the pre-labeling pipeline end to end.")
    parser.add_argument(
        "--task",
        choices=(TASK_DETECTION, TASK_SEGMENTATION, "both"),
        default=TASK_DETECTION,
        help=(
            "Pipeline task: detection/annotation (default), segmentation, or both. "
            "Default data/report roots are data + reports for detection and "
            "data/segmentation + reports/segmentation for segmentation."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root data directory (default: data for detection, data/segmentation for segmentation).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Reports output directory (default: reports for detection, reports/segmentation for segmentation).",
    )
    parser.add_argument("--provider", default="mock")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch labelme GUI for human correction instead of simulating on sample data.",
    )
    parser.add_argument(
        "--force-sample",
        action="store_true",
        help="Regenerate synthetic sample data in raw/.",
    )
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--accept-iou-threshold", type=float, default=DEFAULT_ACCEPT_IOU_THRESHOLD)
    args = parser.parse_args(argv)

    common_kwargs = {
        "provider_name": args.provider,
        "interactive": args.interactive,
        "force_sample": args.force_sample,
        "iou_threshold": args.iou_threshold,
        "accept_iou_threshold": args.accept_iou_threshold,
    }

    try:
        if args.task == TASK_DETECTION:
            run_all(
                data_dir=args.data_dir or Path("data"),
                reports_dir=args.reports_dir or Path("reports"),
                task=TASK_DETECTION,
                **common_kwargs,
            )
        elif args.task == TASK_SEGMENTATION:
            run_all(
                data_dir=args.data_dir or Path("data/segmentation"),
                reports_dir=args.reports_dir or Path("reports/segmentation"),
                task=TASK_SEGMENTATION,
                **common_kwargs,
            )
        else:
            det_data = args.data_dir or Path("data")
            det_reports = args.reports_dir or Path("reports")
            run_all(
                data_dir=det_data,
                reports_dir=det_reports,
                task=TASK_DETECTION,
                **common_kwargs,
            )
            seg_data = (args.data_dir / "segmentation") if args.data_dir else Path("data/segmentation")
            seg_reports = (
                (args.reports_dir / "segmentation") if args.reports_dir else Path("reports/segmentation")
            )
            run_all(
                data_dir=seg_data,
                reports_dir=seg_reports,
                task=TASK_SEGMENTATION,
                **common_kwargs,
            )
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
