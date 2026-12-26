"""Generate synthetic sample images and a manual baseline timing file.

Raw images and `manual_baseline.json` are placed in `data/raw/` and locked with
a SHA-256 manifest so downstream steps never modify original input files.
Synthetic ground-truth metadata (used only by the offline mock pre-labeler and
simulated human corrector) is stored separately under `data/sample_meta/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .io_utils import MANIFEST_FILENAME, PipelineError, write_json, write_manifest

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480

LABEL_COLORS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "box": ((228, 173, 98), (138, 92, 34)),
    "bottle": ((79, 152, 202), (34, 83, 118)),
    "cup": ((214, 104, 104), (128, 48, 48)),
    "tray": ((118, 174, 128), (54, 102, 63)),
}


def _build_sample_scenes() -> list[dict[str, Any]]:
    """Return 6 deterministic synthetic scenes with rectangles and polygons."""
    return [
        {
            "filename": "scene_01.png",
            "background": (244, 246, 249),
            "manual_baseline_sec": 72.0,
            "objects": [
                {"label": "box", "shape_type": "rectangle", "points": [[56, 72], [218, 224]]},
                {"label": "bottle", "shape_type": "rectangle", "points": [[285, 92], [358, 305]]},
                {"label": "cup", "shape_type": "rectangle", "points": [[430, 220], [548, 345]]},
            ],
        },
        {
            "filename": "scene_02.png",
            "background": (247, 245, 240),
            "manual_baseline_sec": 88.0,
            "objects": [
                {"label": "box", "shape_type": "rectangle", "points": [[70, 120], [235, 310]]},
                {
                    "label": "tray",
                    "shape_type": "polygon",
                    "points": [[275, 250], [565, 232], [590, 385], [292, 408]],
                },
                {"label": "cup", "shape_type": "rectangle", "points": [[335, 132], [435, 236]]},
                {"label": "bottle", "shape_type": "rectangle", "points": [[480, 74], [548, 238]]},
            ],
        },
        {
            "filename": "scene_03.png",
            "background": (239, 244, 242),
            "manual_baseline_sec": 64.0,
            "objects": [
                {"label": "bottle", "shape_type": "rectangle", "points": [[108, 86], [186, 336]]},
                {"label": "cup", "shape_type": "rectangle", "points": [[270, 188], [385, 326]]},
                {"label": "box", "shape_type": "rectangle", "points": [[430, 96], [588, 286]]},
            ],
        },
        {
            "filename": "scene_04.png",
            "background": (243, 240, 246),
            "manual_baseline_sec": 95.0,
            "objects": [
                {
                    "label": "tray",
                    "shape_type": "polygon",
                    "points": [[58, 300], [340, 285], [368, 420], [72, 434]],
                },
                {"label": "box", "shape_type": "rectangle", "points": [[88, 120], [220, 280]]},
                {"label": "cup", "shape_type": "rectangle", "points": [[252, 165], [336, 282]]},
                {"label": "bottle", "shape_type": "rectangle", "points": [[426, 70], [506, 294]]},
                {"label": "cup", "shape_type": "rectangle", "points": [[518, 310], [606, 412]]},
            ],
        },
        {
            "filename": "scene_05.png",
            "background": (246, 243, 238),
            "manual_baseline_sec": 56.0,
            "objects": [
                {"label": "box", "shape_type": "rectangle", "points": [[95, 110], [312, 332]]},
                {"label": "bottle", "shape_type": "rectangle", "points": [[400, 128], [488, 355]]},
            ],
        },
        {
            "filename": "scene_06.png",
            "background": (238, 242, 247),
            "manual_baseline_sec": 80.0,
            "objects": [
                {
                    "label": "tray",
                    "shape_type": "polygon",
                    "points": [[120, 315], [495, 295], [535, 428], [96, 440]],
                },
                {"label": "cup", "shape_type": "rectangle", "points": [[155, 180], [248, 296]]},
                {"label": "box", "shape_type": "rectangle", "points": [[286, 84], [468, 282]]},
                {"label": "bottle", "shape_type": "rectangle", "points": [[504, 92], [580, 292]]},
            ],
        },
    ]


def _render_scene_image(scene: dict[str, Any], out_path: Path) -> None:
    """Render a clean synthetic scene image with subtle grid lines and shadows."""
    image = Image.new("RGB", (DEFAULT_WIDTH, DEFAULT_HEIGHT), scene["background"])
    draw = ImageDraw.Draw(image)

    # Subtle background grid for visual texture
    for x in range(0, DEFAULT_WIDTH, 40):
        draw.line([(x, 0), (x, DEFAULT_HEIGHT)], fill=(228, 232, 237), width=1)
    for y in range(0, DEFAULT_HEIGHT, 40):
        draw.line([(0, y), (DEFAULT_WIDTH, y)], fill=(228, 232, 237), width=1)

    for obj in scene["objects"]:
        label = obj["label"]
        fill_color, outline_color = LABEL_COLORS[label]
        pts = [(float(x), float(y)) for x, y in obj["points"]]

        if obj["shape_type"] == "rectangle":
            (x1, y1), (x2, y2) = pts
            draw.rectangle([(x1 + 5, y1 + 6), (x2 + 5, y2 + 6)], fill=(210, 214, 220))
            draw.rectangle([(x1, y1), (x2, y2)], fill=fill_color, outline=outline_color, width=3)
            draw.text((x1 + 8, y1 + 8), label, fill=(25, 28, 34))
        elif obj["shape_type"] == "polygon":
            shadow_pts = [(x + 5, y + 6) for x, y in pts]
            draw.polygon(shadow_pts, fill=(210, 214, 220))
            draw.polygon(pts, fill=fill_color, outline=outline_color)
            draw.line(pts + [pts[0]], fill=outline_color, width=3)
            draw.text((pts[0][0] + 10, pts[0][1] + 10), label, fill=(25, 28, 34))

    image.save(out_path, format="PNG")


def generate_sample_data(data_dir: Path, force: bool = False) -> dict[str, Any]:
    """Create sample raw images, manual_baseline.json, manifest, and synthetic truth.

    Refuses to overwrite existing files in `data/raw/` unless `force=True`.
    """
    raw_dir = data_dir / "raw"
    meta_dir = data_dir / "sample_meta"
    baseline_path = raw_dir / "manual_baseline.json"
    truth_path = meta_dir / "synthetic_truth.json"

    if raw_dir.exists() and any(raw_dir.iterdir()) and not force:
        raise PipelineError(
            f"Raw data directory already contains files: {raw_dir}. "
            "Refusing to modify original inputs (pass --force to regenerate sample data)."
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    scenes = _build_sample_scenes()
    baseline: dict[str, Any] = {
        "unit": "seconds",
        "description": "Simulated manual-from-scratch baseline annotation time per image.",
        "images": {},
    }
    truth: dict[str, Any] = {
        "note": "Synthetic sample metadata for offline mock pre-labeling and simulation only.",
        "images": {},
    }

    for scene in scenes:
        filename = scene["filename"]
        img_path = raw_dir / filename
        _render_scene_image(scene, img_path)
        baseline["images"][filename] = scene["manual_baseline_sec"]
        truth["images"][filename] = {
            "width": DEFAULT_WIDTH,
            "height": DEFAULT_HEIGHT,
            "objects": scene["objects"],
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
    parser = argparse.ArgumentParser(description="Generate synthetic sample data in data/raw/.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow regenerating synthetic sample data even if data/raw/ is non-empty.",
    )
    args = parser.parse_args(argv)
    result = generate_sample_data(args.data_dir, force=args.force)
    print(f"Generated {result['images_created']} sample images in {result['raw_dir']}")
    print(f"Baseline: {result['baseline_path']}")
    print(f"Manifest: {result['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
