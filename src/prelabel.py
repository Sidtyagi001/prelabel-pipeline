"""Vision model pre-labeling stage producing LabelMe-compatible JSON files.

Includes a clean `PrelabelProvider` interface and a deterministic offline
`MockVisionProvider` that simulates realistic model outputs (accurate boxes,
minor offsets, a wrong label, a missed object, and a false positive).
Original input images under `data/raw/` are strictly read-only.
"""

from __future__ import annotations

import argparse
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from PIL import Image

from .io_utils import (
    PipelineError,
    load_json,
    make_labelme_doc,
    make_labelme_shape,
    verify_manifest,
    write_json,
)
from .segmentation import make_mask_shape_from_polygon, shift_mask_shape

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


class PrelabelProvider(ABC):
    """Interface for plugging in a real vision model (YOLO, GroundingDINO, VLM, etc.)."""

    name: str

    @abstractmethod
    def predict(self, image_path: Path, width: int, height: int) -> list[dict[str, Any]]:
        """Return a list of LabelMe shape dicts detected in `image_path`."""


class MockVisionProvider(PrelabelProvider):
    """Deterministic offline provider using sample metadata with realistic AI errors."""

    name = "mock"

    def __init__(self, truth_path: Path) -> None:
        self.truth_path = truth_path
        payload = load_json(truth_path)
        if not isinstance(payload, dict) or not isinstance(payload.get("images"), dict):
            raise PipelineError(f"Invalid synthetic truth file: {truth_path}")
        self._truth: dict[str, Any] = payload["images"]

    def predict(self, image_path: Path, width: int, height: int) -> list[dict[str, Any]]:
        filename = image_path.name
        if filename not in self._truth:
            raise PipelineError(
                f"Mock provider has no sample metadata for '{filename}' in {self.truth_path}."
            )
        objects = self._truth[filename]["objects"]
        shapes: list[dict[str, Any]] = []

        if filename == "scene_01.png":
            # 1 exact, 1 slightly shifted, 1 accurate
            for idx, obj in enumerate(objects):
                pts = obj["points"]
                if idx == 1:
                    pts = [[pts[0][0] + 10, pts[0][1] + 12], [pts[1][0] + 12, pts[1][1] - 8]]
                shapes.append(make_labelme_shape(obj["label"], obj["shape_type"], pts, "mock:auto"))

        elif filename == "scene_02.png":
            # 1 accurate box, 1 slightly skewed polygon, 1 missed cup (idx=2), 1 accurate bottle
            for idx, obj in enumerate(objects):
                if idx == 2:
                    continue  # simulated false negative
                pts = obj["points"]
                if idx == 1:
                    pts = [[x + 8, y - 6] for x, y in pts]
                shapes.append(make_labelme_shape(obj["label"], obj["shape_type"], pts, "mock:auto"))

        elif filename == "scene_03.png":
            # 1 wrong label (cup -> bottle), 1 exact, 1 shifted + 1 hallucinated false positive
            for idx, obj in enumerate(objects):
                label = obj["label"]
                pts = obj["points"]
                if idx == 1:
                    label = "bottle"  # simulated class confusion
                elif idx == 2:
                    pts = [[pts[0][0] - 18, pts[0][1] + 14], [pts[1][0] - 12, pts[1][1] + 18]]
                shapes.append(make_labelme_shape(label, obj["shape_type"], pts, "mock:auto"))
            shapes.append(
                make_labelme_shape("cup", "rectangle", [[18, 355], [96, 442]], "mock:false_positive")
            )

        elif filename == "scene_04.png":
            # 1 exact polygon, 1 exact box, 1 minor offset, 1 accurate, 1 missed cup (idx=4)
            for idx, obj in enumerate(objects):
                if idx == 4:
                    continue
                pts = obj["points"]
                if idx == 2:
                    pts = [[pts[0][0] + 10, pts[0][1] + 6], [pts[1][0] + 14, pts[1][1] + 10]]
                shapes.append(make_labelme_shape(obj["label"], obj["shape_type"], pts, "mock:auto"))

        elif filename == "scene_05.png":
            # Clean high-accuracy frame (both accepted as-is) + 1 small false positive
            for obj in objects:
                shapes.append(make_labelme_shape(obj["label"], obj["shape_type"], obj["points"], "mock:auto"))
            shapes.append(
                make_labelme_shape("box", "rectangle", [[520, 360], [608, 448]], "mock:false_positive")
            )

        elif filename == "scene_06.png":
            # 1 shifted polygon, 1 exact cup, 1 slightly enlarged box, 1 exact bottle
            for idx, obj in enumerate(objects):
                pts = obj["points"]
                if idx == 0:
                    pts = [[x - 10, y + 10] for x, y in pts]
                elif idx == 2:
                    pts = [[pts[0][0] - 14, pts[0][1] - 10], [pts[1][0] + 14, pts[1][1] + 10]]
                shapes.append(make_labelme_shape(obj["label"], obj["shape_type"], pts, "mock:auto"))

        else:
            for obj in objects:
                shapes.append(make_labelme_shape(obj["label"], obj["shape_type"], obj["points"], "mock:auto"))

        # Clamp coordinates safely inside image bounds
        for shape in shapes:
            shape["points"] = [
                [
                    round(max(0.0, min(float(width - 1), float(x))), 2),
                    round(max(0.0, min(float(height - 1), float(y))), 2),
                ]
                for x, y in shape["points"]
            ]
        return shapes


class MockSegmentationProvider(PrelabelProvider):
    """Deterministic offline segmentation provider (polygon + LabelMe mask shapes).

    Reads synthetic segmentation truth from ``sample_meta/segmentation_truth.json``
    and injects realistic model errors: boundary shifts, a missed instance, a
    mislabeled instance, and a hallucinated false-positive mask.
    """

    name = "mock-seg"

    def __init__(self, truth_path: Path) -> None:
        self.truth_path = truth_path
        payload = load_json(truth_path)
        if not isinstance(payload, dict) or not isinstance(payload.get("images"), dict):
            raise PipelineError(f"Invalid segmentation synthetic truth file: {truth_path}")
        self._truth: dict[str, Any] = payload["images"]

    @staticmethod
    def _shape_from_object(
        obj: dict[str, Any],
        *,
        label: str | None = None,
        points: list[list[float]] | None = None,
        description: str = "mock:auto",
    ) -> dict[str, Any]:
        shape_type = obj["shape_type"]
        pts = points if points is not None else obj["points"]
        return make_labelme_shape(
            label if label is not None else obj["label"],
            shape_type,
            pts,
            description,
            mask=obj.get("mask") if shape_type == "mask" else None,
        )

    def predict(self, image_path: Path, width: int, height: int) -> list[dict[str, Any]]:
        filename = image_path.name
        if filename not in self._truth:
            raise PipelineError(
                f"Mock segmentation provider has no sample metadata for '{filename}' in {self.truth_path}."
            )
        objects = self._truth[filename]["objects"]
        shapes: list[dict[str, Any]] = []

        if filename == "seg_01.png":
            # 1 slightly shifted car polygon (edited), the rest exact
            for idx, obj in enumerate(objects):
                if idx == 2:
                    pts = [[p[0] + 8, p[1] + 6] for p in obj["points"]]
                    shapes.append(self._shape_from_object(obj, points=pts))
                else:
                    shapes.append(self._shape_from_object(obj))

        elif filename == "seg_02.png":
            # 1 missed car (FN), 1 tree mislabeled as person (relabeled), rest exact
            for idx, obj in enumerate(objects):
                if idx == 2:
                    continue  # simulated false negative
                if idx == 1:
                    shapes.append(self._shape_from_object(obj, label="person"))
                else:
                    shapes.append(self._shape_from_object(obj))

        elif filename == "seg_03.png":
            # 1 shifted mask instance (edited) + 1 hallucinated false-positive mask
            for idx, obj in enumerate(objects):
                shape = self._shape_from_object(obj)
                if idx == 2:
                    shape = shift_mask_shape(shape, 0, 12)
                shapes.append(shape)
            fp_points = [[40, 60], [105, 52], [125, 110], [92, 165], [36, 128]]
            shapes.append(
                make_mask_shape_from_polygon(
                    "person", fp_points, description="mock:false_positive"
                )
            )

        elif filename == "seg_04.png":
            # 1 shifted tree polygon (edited), the rest exact
            for idx, obj in enumerate(objects):
                if idx == 1:
                    pts = [[p[0] - 6, p[1] + 4] for p in obj["points"]]
                    shapes.append(self._shape_from_object(obj, points=pts))
                else:
                    shapes.append(self._shape_from_object(obj))
        else:
            for obj in objects:
                shapes.append(self._shape_from_object(obj))

        # Clamp vector coordinates inside image bounds; masks keep their own frame.
        for shape in shapes:
            if shape["shape_type"] == "mask":
                continue
            shape["points"] = [
                [
                    round(max(0.0, min(float(width - 1), float(x))), 2),
                    round(max(0.0, min(float(height - 1), float(y))), 2),
                ]
                for x, y in shape["points"]
            ]
        return shapes


def build_provider(
    provider_name: str,
    data_dir: Path,
    task: str = "detection",
) -> PrelabelProvider:
    """Instantiate a registered pre-labeling provider by name."""
    normalized = provider_name.strip().lower()
    normalized_task = task.strip().lower()
    if normalized == "mock-seg" or (normalized == "mock" and normalized_task == "segmentation"):
        return MockSegmentationProvider(data_dir / "sample_meta" / "segmentation_truth.json")
    if normalized == "mock":
        return MockVisionProvider(data_dir / "sample_meta" / "synthetic_truth.json")
    raise PipelineError(
        f"Unknown pre-label provider '{provider_name}'. Available providers: mock, mock-seg"
    )


def prelabel_directory(
    raw_dir: Path,
    out_dir: Path,
    provider: PrelabelProvider,
    verify_raw: bool = True,
) -> dict[str, Any]:
    """Run vision pre-labeling over all images in `raw_dir`, writing to `out_dir`."""
    if not raw_dir.exists():
        raise PipelineError(f"Raw image directory not found: {raw_dir}")
    if verify_raw and (raw_dir / "manifest.json").exists():
        verify_manifest(raw_dir)

    images = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise PipelineError(f"No supported image files found in {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    total_shapes = 0

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except OSError as exc:
            raise PipelineError(f"Failed to open image {image_path}: {exc}") from exc

        shapes = provider.predict(image_path, width, height)
        # Store relative image path so labelme can read original image without copying/mutating it
        rel_image_path = os.path.relpath(image_path.resolve(), out_dir.resolve()).replace("\\", "/")
        doc = make_labelme_doc(rel_image_path, width, height, shapes)
        json_path = out_dir / f"{image_path.stem}.json"
        write_json(json_path, doc)
        processed += 1
        total_shapes += len(shapes)

    if verify_raw and (raw_dir / "manifest.json").exists():
        verify_manifest(raw_dir)

    return {
        "provider": provider.name,
        "images_processed": processed,
        "shapes_predicted": total_shapes,
        "output_dir": str(out_dir),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-label raw images into LabelMe JSON format.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory.")
    parser.add_argument("--provider", default="mock", help="Pre-label provider name (default: mock).")
    parser.add_argument(
        "--task",
        choices=("detection", "segmentation"),
        default="detection",
        help="Pre-labeling task; 'segmentation' maps the mock provider to segmentation truth.",
    )
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override raw image directory.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override prelabeled JSON directory.")
    args = parser.parse_args(argv)

    raw_dir = args.raw_dir or (args.data_dir / "raw")
    out_dir = args.out_dir or (args.data_dir / "prelabeled")
    provider = build_provider(args.provider, args.data_dir, task=args.task)
    result = prelabel_directory(raw_dir, out_dir, provider)
    print(
        f"Pre-labeled {result['images_processed']} images "
        f"({result['shapes_predicted']} shapes) into {result['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
