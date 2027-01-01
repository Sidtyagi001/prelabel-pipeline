"""Generate synthetic segmentation sample images, truth metadata, and baseline timings.

Raw segmentation images and ``manual_baseline.json`` are placed in
``<data_dir>/raw/`` and locked with a SHA-256 manifest, mirroring the detection
sample generator. Synthetic segmentation truth (polygon + LabelMe mask shapes)
is stored separately in ``<data_dir>/sample_meta/segmentation_truth.json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .io_utils import MANIFEST_FILENAME, PipelineError, write_json, write_manifest
from .segmentation import make_mask_shape_from_polygon

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480

SEG_LABEL_COLORS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "road": ((104, 114, 130), (58, 66, 78)),
    "tree": ((86, 152, 102), (42, 92, 54)),
    "car": ((78, 134, 204), (34, 78, 134)),
    "person": ((214, 120, 102), (128, 56, 44)),
}


def _build_segmentation_scenes() -> list[dict[str, Any]]:
    """Return 4 deterministic synthetic segmentation scenes with polygon/mask objects."""
    return [
        {
            "filename": "seg_01.png",
            "background": (238, 243, 248),
            "manual_baseline_sec": 110.0,
            "objects": [
                {
                    "label": "road",
                    "points": [[0, 352], [639, 338], [639, 479], [0, 479]],
                    "as_mask": False,
                },
                {
                    "label": "tree",
                    "points": [[78, 132], [150, 86], [226, 140], [242, 248], [198, 322], [92, 318], [52, 238]],
                    "as_mask": True,
                },
                {
                    "label": "car",
                    "points": [[352, 298], [502, 288], [532, 358], [344, 368]],
                    "as_mask": False,
                },
                {
                    "label": "person",
                    "points": [[268, 172], [318, 176], [332, 258], [338, 330], [262, 332], [270, 252]],
                    "as_mask": False,
                },
            ],
        },
        {
            "filename": "seg_02.png",
            "background": (245, 242, 236),
            "manual_baseline_sec": 95.0,
            "objects": [
                {
                    "label": "road",
                    "points": [[0, 382], [639, 368], [639, 479], [0, 479]],
                    "as_mask": False,
                },
                {
                    "label": "tree",
                    "points": [[424, 118], [528, 96], [574, 190], [532, 306], [424, 298], [388, 196]],
                    "as_mask": False,
                },
                {
                    "label": "car",
                    "points": [[72, 262], [226, 248], [254, 344], [56, 356]],
                    "as_mask": False,
                },
                {
                    "label": "person",
                    "points": [[300, 148], [352, 146], [368, 238], [358, 338], [300, 340], [310, 246]],
                    "as_mask": True,
                },
            ],
        },
        {
            "filename": "seg_03.png",
            "background": (240, 245, 242),
            "manual_baseline_sec": 120.0,
            "objects": [
                {
                    "label": "road",
                    "points": [[0, 364], [639, 352], [639, 479], [0, 479]],
                    "as_mask": False,
                },
                {
                    "label": "car",
                    "points": [[104, 276], [278, 264], [300, 348], [90, 358]],
                    "as_mask": False,
                },
                {
                    "label": "car",
                    "points": [[384, 282], [522, 272], [548, 352], [366, 360]],
                    "as_mask": True,
                },
                {
                    "label": "tree",
                    "points": [[498, 92], [584, 84], [612, 206], [574, 300], [488, 282], [468, 180]],
                    "as_mask": True,
                },
                {
                    "label": "person",
                    "points": [[238, 64], [292, 66], [308, 148], [300, 248], [230, 250], [244, 160]],
                    "as_mask": False,
                },
            ],
        },
        {
            "filename": "seg_04.png",
            "background": (243, 240, 247),
            "manual_baseline_sec": 105.0,
            "objects": [
                {
                    "label": "road",
                    "points": [[0, 344], [639, 358], [639, 479], [0, 479]],
                    "as_mask": False,
                },
                {
                    "label": "tree",
                    "points": [[56, 92], [170, 84], [202, 218], [164, 326], [54, 322], [28, 202]],
                    "as_mask": False,
                },
                {
                    "label": "car",
                    "points": [[342, 262], [522, 250], [556, 338], [324, 350]],
                    "as_mask": False,
                },
                {
                    "label": "person",
                    "points": [[238, 118], [290, 122], [306, 208], [300, 316], [238, 318], [248, 212]],
                    "as_mask": True,
                },
            ],
        },
    ]


def _materialize_truth_object(obj: dict[str, Any]) -> dict[str, Any]:
    """Convert a scene object definition into LabelMe truth shape fields."""
    label = obj["label"]
    points = [[float(x), float(y)] for x, y in obj["points"]]
    if obj.get("as_mask"):
        mask_shape = make_mask_shape_from_polygon(label, points)
        return {
            "label": label,
            "shape_type": "mask",
            "points": mask_shape["points"],
            "mask": mask_shape["mask"],
        }
    return {
        "label": label,
        "shape_type": "polygon",
        "points": points,
    }


def _render_segmentation_scene(scene: dict[str, Any], out_path: Path) -> None:
    """Render a clean synthetic segmentation scene image."""
    image = Image.new("RGB", (DEFAULT_WIDTH, DEFAULT_HEIGHT), scene["background"])
    draw = ImageDraw.Draw(image)

    for x in range(0, DEFAULT_WIDTH, 40):
        draw.line([(x, 0), (x, DEFAULT_HEIGHT)], fill=(226, 231, 237), width=1)
    for y in range(0, DEFAULT_HEIGHT, 40):
        draw.line([(0, y), (DEFAULT_WIDTH, y)], fill=(226, 231, 237), width=1)

    for obj in scene["objects"]:
        label = obj["label"]
        fill_color, outline_color = SEG_LABEL_COLORS[label]
        pts = [(float(x), float(y)) for x, y in obj["points"]]
        shadow_pts = [(x + 5, y + 6) for x, y in pts]
        draw.polygon(shadow_pts, fill=(212, 217, 223))
        draw.polygon(pts, fill=fill_color, outline=outline_color)
        draw.line(pts + [pts[0]], fill=outline_color, width=3)
        draw.text((pts[0][0] + 10, pts[0][1] + 10), label, fill=(25, 28, 34))

    image.save(out_path, format="PNG")


def generate_segmentation_sample_data(data_dir: Path, force: bool = False) -> dict[str, Any]:
    """Create synthetic segmentation raw images, baseline, manifest, and truth metadata.

    Refuses to overwrite non-empty ``<data_dir>/raw/`` unless ``force=True``.
    """
    raw_dir = data_dir / "raw"
    meta_dir = data_dir / "sample_meta"
    baseline_path = raw_dir / "manual_baseline.json"
    truth_path = meta_dir / "segmentation_truth.json"

    if raw_dir.exists() and any(raw_dir.iterdir()) and not force:
        raise PipelineError(
            f"Segmentation raw data directory already contains files: {raw_dir}. "
            "Refusing to modify original inputs (pass --force to regenerate sample data)."
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    scenes = _build_segmentation_scenes()
    baseline: dict[str, Any] = {
        "unit": "seconds",
        "description": "Simulated manual-from-scratch baseline segmentation time per image.",
        "images": {},
    }
    truth: dict[str, Any] = {
        "note": (
            "Synthetic segmentation sample metadata for offline mock pre-labeling "
            "and simulation only."
        ),
        "task": "segmentation",
        "images": {},
    }

    for scene in scenes:
        filename = scene["filename"]
        _render_segmentation_scene(scene, raw_dir / filename)
        baseline["images"][filename] = scene["manual_baseline_sec"]
        truth["images"][filename] = {
            "width": DEFAULT_WIDTH,
            "height": DEFAULT_HEIGHT,
            "objects": [_materialize_truth_object(obj) for obj in scene["objects"]],
        }

    write_json(baseline_path, baseline)
    write_json(truth_path, truth)
    manifest_path = write_manifest(raw_dir, raw_dir / MANIFEST_FILENAME)

    return {
        "raw_dir": str(raw_dir),
        "images_created": len(scenes),
        "baseline_path": str(baseline_path),
        "manifest_path": str(manifest_path),
        "truth_path": str(truth_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic segmentation sample data in <data-dir>/raw/."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/segmentation"),
        help="Root segmentation data directory (default: data/segmentation).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow regenerating synthetic sample data even if raw/ is non-empty.",
    )
    args = parser.parse_args(argv)
    result = generate_segmentation_sample_data(args.data_dir, force=args.force)
    print(f"Generated {result['images_created']} segmentation sample images in {result['raw_dir']}")
    print(f"Baseline: {result['baseline_path']}")
    print(f"Manifest: {result['manifest_path']}")
    print(f"Truth: {result['truth_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
