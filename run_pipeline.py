"""Run the full sample pre-labeling pipeline end to end.

Steps:
1. Generate synthetic sample data in `data/raw/` (only if empty or `--force-sample`).
2. Pre-label images into `data/prelabeled/` as LabelMe JSONs.
3. Run human correction in `data/corrected/` (`--simulate-human` by default, or interactive `labelme`).
4. Compute metrics into `reports/metrics.json` and `reports/metrics.csv`.
5. Build the standalone HTML dashboard at `reports/dashboard.html`.
6. Verify SHA-256 manifest to confirm `data/raw/` was never modified.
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


def run_all(
    data_dir: Path,
    reports_dir: Path,
    provider_name: str = "mock",
    interactive: bool = False,
    force_sample: bool = False,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    accept_iou_threshold: float = DEFAULT_ACCEPT_IOU_THRESHOLD,
) -> dict[str, object]:
    raw_dir = data_dir / "raw"
    prelabeled_dir = data_dir / "prelabeled"
    corrected_dir = data_dir / "corrected"
    truth_path = data_dir / "sample_meta" / "synthetic_truth.json"

    if not raw_dir.exists() or not any(raw_dir.iterdir()) or force_sample:
        sample_info = generate_sample_data(data_dir, force=force_sample)
        print(f"[1/5] Generated {sample_info['images_created']} sample images in {raw_dir}")
    else:
        verify_manifest(raw_dir)
        print(f"[1/5] Using existing immutable sample data in {raw_dir}")

    provider = build_provider(provider_name, data_dir)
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

    metrics = compute_dataset_metrics(
        prelabeled_dir=prelabeled_dir,
        corrected_dir=corrected_dir,
        baseline_path=raw_dir / "manual_baseline.json",
        correction_times_path=corrected_dir / CORRECTION_TIMES_FILENAME,
        iou_threshold=iou_threshold,
        accept_iou_threshold=accept_iou_threshold,
    )
    json_path, csv_path = write_metrics_reports(metrics, reports_dir)
    s = metrics["summary"]
    print(
        f"[4/5] Metrics saved -> {json_path}, {csv_path} | "
        f"Acceptance: {s['acceptance_rate'] * 100:.1f}% | "
        f"Mean IoU: {s['mean_iou']:.3f} | "
        f"Time saved: {s['time_saved_pct']:.1f}%"
    )

    dashboard_path = generate_dashboard(json_path, reports_dir / "dashboard.html")
    print(f"[5/5] Dashboard generated -> {dashboard_path}")

    verify_manifest(raw_dir)
    print("Verified SHA-256 manifest: original inputs in data/raw/ are unchanged.")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the pre-labeling pipeline end to end.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--provider", default="mock")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch labelme GUI for human correction instead of simulating on sample data.",
    )
    parser.add_argument(
        "--force-sample",
        action="store_true",
        help="Regenerate synthetic sample data in data/raw/.",
    )
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--accept-iou-threshold", type=float, default=DEFAULT_ACCEPT_IOU_THRESHOLD)
    args = parser.parse_args(argv)

    try:
        run_all(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
            provider_name=args.provider,
            interactive=args.interactive,
            force_sample=args.force_sample,
            iou_threshold=args.iou_threshold,
            accept_iou_threshold=args.accept_iou_threshold,
        )
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
