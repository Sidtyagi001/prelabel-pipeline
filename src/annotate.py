"""Human correction stage wrapping labelme (with an offline --simulate-human mode).

Copies pre-labeled JSONs from `data/prelabeled/` into `data/corrected/` so
neither `data/raw/` nor `data/prelabeled/` is ever modified. Records per-image
correction duration in `data/corrected/correction_times.json`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .io_utils import (
    PipelineError,
    load_json,
    make_labelme_doc,
    make_labelme_shape,
    validate_labelme_doc,
    verify_manifest,
    write_json,
)

CORRECTION_TIMES_FILENAME = "correction_times.json"

SIMULATED_CORRECTION_SECONDS: dict[str, float] = {
    "scene_01.png": 16.5,
    "scene_02.png": 34.0,
    "scene_03.png": 38.5,
    "scene_04.png": 29.0,
    "scene_05.png": 14.0,
    "scene_06.png": 23.5,
    "seg_01.png": 18.5,
    "seg_02.png": 32.0,
    "seg_03.png": 41.0,
    "seg_04.png": 24.0,
}


def _shape_from_truth_object(obj: dict[str, Any], description: str) -> dict[str, Any]:
    """Build a human LabelMe shape from a synthetic truth object (including masks)."""
    shape_type = obj["shape_type"]
    return make_labelme_shape(
        obj["label"],
        shape_type,
        obj["points"],
        description,
        mask=obj.get("mask") if shape_type == "mask" else None,
    )


def _copy_prelabels_to_corrected(
    prelabeled_dir: Path,
    corrected_dir: Path,
    raw_dir: Path,
    overwrite: bool = False,
) -> list[Path]:
    """Copy pre-labeled JSONs into working directory with updated relative imagePath."""
    if not prelabeled_dir.exists():
        raise PipelineError(f"Prelabeled directory not found: {prelabeled_dir}")
    json_files = sorted(p for p in prelabeled_dir.glob("*.json") if p.is_file())
    if not json_files:
        raise PipelineError(f"No LabelMe JSON files found in {prelabeled_dir}")

    corrected_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []

    for src_json in json_files:
        dest_json = corrected_dir / src_json.name
        if dest_json.exists() and not overwrite:
            copied.append(dest_json)
            continue
        doc = validate_labelme_doc(load_json(src_json), src_json)
        orig_name = Path(doc["imagePath"]).name
        raw_img = raw_dir / orig_name
        rel_img = (
            os.path.relpath(raw_img.resolve(), corrected_dir.resolve()).replace("\\", "/")
            if raw_img.exists()
            else doc["imagePath"]
        )
        updated = make_labelme_doc(
            image_path=rel_img,
            image_width=int(doc["imageWidth"]),
            image_height=int(doc["imageHeight"]),
            shapes=doc["shapes"],
            version=str(doc.get("version", "5.5.0")),
        )
        write_json(dest_json, updated)
        copied.append(dest_json)

    return copied


def simulate_human_corrections(
    raw_dir: Path,
    prelabeled_dir: Path,
    corrected_dir: Path,
    truth_path: Path,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Apply realistic simulated human corrections using sample ground truth."""
    if (raw_dir / "manifest.json").exists():
        verify_manifest(raw_dir)

    truth_payload = load_json(truth_path)
    if not isinstance(truth_payload, dict) or not isinstance(truth_payload.get("images"), dict):
        raise PipelineError(f"Invalid synthetic truth file: {truth_path}")
    truth_images: dict[str, Any] = truth_payload["images"]

    _copy_prelabels_to_corrected(prelabeled_dir, corrected_dir, raw_dir, overwrite=overwrite)
    times: dict[str, float] = {}

    for json_path in sorted(p for p in corrected_dir.glob("*.json") if p.name != CORRECTION_TIMES_FILENAME):
        doc = validate_labelme_doc(load_json(json_path), json_path)
        image_name = Path(doc["imagePath"]).name
        if image_name not in truth_images:
            raise PipelineError(f"No synthetic truth entry for '{image_name}' in {truth_path}")
        meta = truth_images[image_name]

        human_shapes = [
            _shape_from_truth_object(obj, "human:verified") for obj in meta["objects"]
        ]
        # Keep realistic minor 1-2px variance on one scene's shape so IoU isn't artificially all 1.0
        if image_name == "scene_01.png" and human_shapes:
            p = human_shapes[0]["points"]
            human_shapes[0]["points"] = [[p[0][0] + 1, p[0][1] + 1], [p[1][0] - 1, p[1][1] - 1]]
        if image_name == "seg_01.png" and human_shapes:
            first_shape = human_shapes[0]
            if first_shape["shape_type"] in {"rectangle", "polygon"}:
                first_shape["points"] = [
                    [p[0] + 1, p[1] + 1] for p in first_shape["points"]
                ]

        corrected_doc = make_labelme_doc(
            image_path=doc["imagePath"],
            image_width=int(doc["imageWidth"]),
            image_height=int(doc["imageHeight"]),
            shapes=human_shapes,
            version=str(doc.get("version", "5.5.0")),
        )
        write_json(json_path, corrected_doc)
        times[image_name] = SIMULATED_CORRECTION_SECONDS.get(image_name, 25.0)

    times_path = corrected_dir / CORRECTION_TIMES_FILENAME
    write_json(
        times_path,
        {
            "unit": "seconds",
            "source": "simulated",
            "description": "Simulated human review/correction times for sample data.",
            "images": times,
        },
    )

    if (raw_dir / "manifest.json").exists():
        verify_manifest(raw_dir)

    return {
        "source": "simulated",
        "images_corrected": len(times),
        "corrected_dir": str(corrected_dir),
        "times_path": str(times_path),
    }


def launch_interactive_labelme(
    raw_dir: Path,
    prelabeled_dir: Path,
    corrected_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Open each image's working JSON copy in labelme and record wall-clock review time."""
    if shutil.which("labelme") is None:
        raise PipelineError(
            "labelme CLI is not installed on PATH. Install it with `pip install labelme` "
            "or run with `--simulate-human` to use sample human corrections."
        )
    if (raw_dir / "manifest.json").exists():
        verify_manifest(raw_dir)

    json_files = _copy_prelabels_to_corrected(prelabeled_dir, corrected_dir, raw_dir, overwrite=overwrite)
    times_path = corrected_dir / CORRECTION_TIMES_FILENAME
    existing_times: dict[str, float] = {}
    if times_path.exists():
        loaded = load_json(times_path)
        if isinstance(loaded, dict) and isinstance(loaded.get("images"), dict):
            existing_times = {k: float(v) for k, v in loaded["images"].items()}

    for json_path in json_files:
        doc = validate_labelme_doc(load_json(json_path), json_path)
        image_name = Path(doc["imagePath"]).name
        raw_img = raw_dir / image_name
        if not raw_img.exists():
            raise PipelineError(f"Referenced raw image not found: {raw_img}")

        print(f"Opening {image_name} in labelme (save edits to {json_path})...")
        start = time.monotonic()
        try:
            subprocess.run(
                ["labelme", str(raw_img), "--output", str(json_path)],
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise PipelineError(f"labelme exited with error for {image_name}: {exc}") from exc
        elapsed = round(time.monotonic() - start, 2)
        existing_times[image_name] = elapsed
        print(f"Recorded {elapsed:.2f}s for {image_name}")

    write_json(
        times_path,
        {
            "unit": "seconds",
            "source": "interactive",
            "description": "Wall-clock human review/correction times recorded by annotate.py.",
            "images": existing_times,
        },
    )

    if (raw_dir / "manifest.json").exists():
        verify_manifest(raw_dir)

    return {
        "source": "interactive",
        "images_corrected": len(json_files),
        "corrected_dir": str(corrected_dir),
        "times_path": str(times_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Correct AI pre-labels in labelme (or simulate corrections on sample data)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory.")
    parser.add_argument(
        "--task",
        choices=("detection", "segmentation"),
        default="detection",
        help="Task whose sample truth file is used for --simulate-human (default: detection).",
    )
    parser.add_argument(
        "--simulate-human",
        action="store_true",
        help="Generate simulated human corrections from sample metadata instead of opening GUI.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing working JSONs in data/corrected/.",
    )
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override raw image directory.")
    parser.add_argument(
        "--prelabeled-dir", type=Path, default=None, help="Override prelabeled JSON directory."
    )
    parser.add_argument(
        "--corrected-dir", type=Path, default=None, help="Override corrected JSON directory."
    )
    parser.add_argument(
        "--truth",
        type=Path,
        default=None,
        help="Override synthetic truth metadata JSON for --simulate-human.",
    )
    args = parser.parse_args(argv)

    raw_dir = args.raw_dir or (args.data_dir / "raw")
    prelabeled_dir = args.prelabeled_dir or (args.data_dir / "prelabeled")
    corrected_dir = args.corrected_dir or (args.data_dir / "corrected")
    truth_filename = (
        "segmentation_truth.json" if args.task == "segmentation" else "synthetic_truth.json"
    )
    truth_path = args.truth or (args.data_dir / "sample_meta" / truth_filename)

    if args.simulate_human:
        result = simulate_human_corrections(
            raw_dir=raw_dir,
            prelabeled_dir=prelabeled_dir,
            corrected_dir=corrected_dir,
            truth_path=truth_path,
            overwrite=True if not corrected_dir.exists() else args.overwrite,
        )
    else:
        result = launch_interactive_labelme(
            raw_dir=raw_dir,
            prelabeled_dir=prelabeled_dir,
            corrected_dir=corrected_dir,
            overwrite=args.overwrite,
        )

    print(
        f"Prepared {result['images_corrected']} corrected annotations "
        f"({result['source']}) in {result['corrected_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
