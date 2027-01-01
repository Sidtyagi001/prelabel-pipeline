"""Mask and segmentation helpers for LabelMe annotations.

Supports LabelMe ``mask`` shapes (base64-encoded PNG + 2-point frame corners)
in addition to ``polygon`` and ``rectangle`` shapes:

- Encoding / decoding base64 PNG masks
- Rasterizing polygons and masks onto a shared local canvas for mask IoU
- Building semantic label maps from LabelMe shapes
- Semantic segmentation metrics: pixel accuracy, mIoU, mean Dice, per-class stats
"""

from __future__ import annotations

import base64
import binascii
import io
import math
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from .io_utils import DataValidationError, SUPPORTED_SHAPE_TYPES

MAX_RASTER_SIDE = 2048


def mask_image_to_b64(mask: Image.Image) -> str:
    """Encode a single-channel mask image as a base64 PNG string (0/255)."""
    if mask.mode != "L":
        mask = mask.convert("L")
    buffer = io.BytesIO()
    mask.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def b64_to_mask_image(mask_b64: str) -> Image.Image:
    """Decode a base64 PNG mask into an ``L`` image with pixel values 0 or 255."""
    if not isinstance(mask_b64, str) or not mask_b64.strip():
        raise DataValidationError("Mask field must be a non-empty base64-encoded PNG string.")
    try:
        raw = base64.b64decode(mask_b64)
    except (binascii.Error, ValueError) as exc:
        raise DataValidationError(f"Invalid base64 mask data: {exc}") from exc
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            mask = img.convert("L")
    except Exception as exc:  # Pillow raises several image-specific error types
        raise DataValidationError(f"Invalid PNG mask data: {exc}") from exc
    if mask.width <= 0 or mask.height <= 0:
        raise DataValidationError("Mask image has zero size.")
    return mask.point([0] + [255] * 255)


def _normalize_rect(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_points_for_shape(shape: dict[str, Any]) -> list[tuple[float, float]]:
    """Convert a rectangle or polygon shape into polygon vertices."""
    shape_type = shape["shape_type"]
    if shape_type == "rectangle":
        x1, y1, x2, y2 = _normalize_rect(shape["points"])
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    if shape_type == "polygon":
        return [(float(p[0]), float(p[1])) for p in shape["points"]]
    raise DataValidationError(f"Shape type '{shape_type}' cannot be converted to polygon points.")


def decode_mask_shape(shape: dict[str, Any]) -> tuple[Image.Image, int, int]:
    """Return ``(mask_image_0_255, origin_x, origin_y)`` for a LabelMe mask shape."""
    if shape.get("shape_type") != "mask":
        raise DataValidationError(f"Expected shape_type 'mask', got '{shape.get('shape_type')}'.")
    points = shape.get("points")
    if not isinstance(points, list) or len(points) != 2:
        raise DataValidationError("Mask shape must contain exactly 2 frame-corner points.")
    mask_img = b64_to_mask_image(shape.get("mask"))
    origin_x = int(round(float(points[0][0])))
    origin_y = int(round(float(points[0][1])))
    return mask_img, origin_x, origin_y


def polygon_to_mask_frame(
    points: list[tuple[float, float]] | list[list[float]],
) -> tuple[Image.Image, int, int]:
    """Rasterize polygon points into a tight local mask frame.

    Returns ``(mask_image, min_x, min_y)`` where the mask image has one pixel
    per integer coordinate in ``[min_x, max_x] x [min_y, max_y]`` (inclusive),
    matching the polygon rasterization convention used for IoU.
    """
    poly = [(float(p[0]), float(p[1])) for p in points]
    if len(poly) < 3:
        raise DataValidationError("Polygon must have at least 3 vertices to rasterize a mask.")
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    min_x = math.floor(min(xs))
    min_y = math.floor(min(ys))
    max_x = math.ceil(max(xs))
    max_y = math.ceil(max(ys))
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    if width <= 0 or height <= 0:
        raise DataValidationError("Polygon has zero area and cannot be rasterized.")
    mask = Image.new("L", (width, height), 0)
    shifted = [(x - min_x, y - min_y) for x, y in poly]
    ImageDraw.Draw(mask).polygon(shifted, fill=255, outline=255)
    return mask, min_x, min_y


def make_mask_shape_from_polygon(
    label: str,
    points: list[tuple[float, float]] | list[list[float]],
    *,
    description: str = "",
    flags: dict[str, bool] | None = None,
    group_id: int | None = None,
) -> dict[str, Any]:
    """Create a LabelMe mask shape dict from polygon points."""
    mask_img, min_x, min_y = polygon_to_mask_frame(points)
    mask_w, mask_h = mask_img.size
    return {
        "label": label,
        "points": [
            [round(float(min_x), 2), round(float(min_y), 2)],
            [round(float(min_x + mask_w - 1), 2), round(float(min_y + mask_h - 1), 2)],
        ],
        "group_id": group_id,
        "description": description,
        "shape_type": "mask",
        "flags": dict(flags or {}),
        "mask": mask_image_to_b64(mask_img),
    }


def shift_mask_shape(shape: dict[str, Any], dx: int, dy: int) -> dict[str, Any]:
    """Return a copy of a LabelMe mask shape shifted by integer ``(dx, dy)`` pixels."""
    mask_img, origin_x, origin_y = decode_mask_shape(shape)
    dx = int(round(dx))
    dy = int(round(dy))
    if dx == 0 and dy == 0:
        return dict(shape)

    shift_x = dx - min(0, dx)
    shift_y = dy - min(0, dy)
    new_w = mask_img.width + abs(dx)
    new_h = mask_img.height + abs(dy)
    shifted = Image.new("L", (new_w, new_h), 0)
    shifted.paste(mask_img, (shift_x, shift_y))
    new_origin_x = origin_x + min(0, dx)
    new_origin_y = origin_y + min(0, dy)
    return {
        "label": shape["label"],
        "points": [
            [round(float(new_origin_x), 2), round(float(new_origin_y), 2)],
            [round(float(new_origin_x + new_w - 1), 2), round(float(new_origin_y + new_h - 1), 2)],
        ],
        "group_id": shape.get("group_id"),
        "description": shape.get("description", ""),
        "shape_type": "mask",
        "flags": dict(shape.get("flags") or {}),
        "mask": mask_image_to_b64(shifted),
    }


def _shape_bounds(shape: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return inclusive pixel bounds ``(min_x, min_y, max_x, max_y)`` for a shape."""
    shape_type = shape["shape_type"]
    if shape_type == "mask":
        mask_img, origin_x, origin_y = decode_mask_shape(shape)
        return (
            origin_x,
            origin_y,
            origin_x + mask_img.width - 1,
            origin_y + mask_img.height - 1,
        )
    if shape_type not in {"rectangle", "polygon"}:
        raise DataValidationError(f"Unsupported shape_type '{shape_type}' for mask rasterization.")
    pts = polygon_points_for_shape(shape)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))


def _paste_clipped(canvas: Image.Image, source: Image.Image, x: int, y: int, fill: int | None = None) -> None:
    """Paste ``source`` onto ``canvas`` at ``(x, y)`` with clipping for negative/overflow coords."""
    src_w, src_h = source.size
    dst_w, dst_h = canvas.size

    src_x0 = max(0, -x)
    src_y0 = max(0, -y)
    dst_x0 = max(0, x)
    dst_y0 = max(0, y)
    copy_w = min(src_w - src_x0, dst_w - dst_x0)
    copy_h = min(src_h - src_y0, dst_h - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return

    region = source.crop((src_x0, src_y0, src_x0 + copy_w, src_y0 + copy_h))
    if fill is None:
        canvas.paste(region, (dst_x0, dst_y0))
    else:
        solid = Image.new("L", region.size, fill)
        canvas.paste(solid, (dst_x0, dst_y0), region)


def _rasterize_shape_in_canvas(
    shape: dict[str, Any],
    canvas_min_x: int,
    canvas_min_y: int,
    canvas_w: int,
    canvas_h: int,
    scale: float = 1.0,
) -> Image.Image:
    """Rasterize one shape onto a shared canvas anchored at ``(canvas_min_x, canvas_min_y)``."""
    canvas = Image.new("L", (canvas_w, canvas_h), 0)

    if shape["shape_type"] == "mask":
        mask_img, origin_x, origin_y = decode_mask_shape(shape)
        if scale != 1.0:
            scaled_w = max(1, int(round(mask_img.width * scale)))
            scaled_h = max(1, int(round(mask_img.height * scale)))
            mask_img = mask_img.resize((scaled_w, scaled_h), Image.NEAREST)
        dest_x = int(round((origin_x - canvas_min_x) * scale))
        dest_y = int(round((origin_y - canvas_min_y) * scale))
        _paste_clipped(canvas, mask_img, dest_x, dest_y)
        return canvas

    pts = polygon_points_for_shape(shape)
    shifted = [((x - canvas_min_x) * scale, (y - canvas_min_y) * scale) for x, y in pts]
    ImageDraw.Draw(canvas).polygon(shifted, fill=255, outline=255)
    return canvas


def compute_mask_shape_iou(shape_a: dict[str, Any], shape_b: dict[str, Any]) -> float:
    """Compute rasterized IoU for shape pairs where at least one is a ``mask`` shape.

    Masks are placed by their frame-corner origin and composited with polygon /
    rectangle shapes on a shared local canvas, clipped to the union bounding box.
    """
    for shape in (shape_a, shape_b):
        if shape.get("shape_type") not in SUPPORTED_SHAPE_TYPES:
            raise DataValidationError(
                f"Unsupported shape_type '{shape.get('shape_type')}' in mask IoU calculation."
            )

    ax0, ay0, ax1, ay1 = _shape_bounds(shape_a)
    bx0, by0, bx1, by1 = _shape_bounds(shape_b)
    min_x = min(ax0, bx0)
    min_y = min(ay0, by0)
    max_x = max(ax1, bx1)
    max_y = max(ay1, by1)
    union_w = max_x - min_x + 1
    union_h = max_y - min_y + 1
    if union_w <= 0 or union_h <= 0:
        return 0.0

    scale = 1.0
    longest = max(union_w, union_h)
    if longest > MAX_RASTER_SIDE:
        scale = MAX_RASTER_SIDE / float(longest)

    canvas_w = max(1, int(math.ceil(union_w * scale)))
    canvas_h = max(1, int(math.ceil(union_h * scale)))

    canvas_a = _rasterize_shape_in_canvas(shape_a, min_x, min_y, canvas_w, canvas_h, scale)
    canvas_b = _rasterize_shape_in_canvas(shape_b, min_x, min_y, canvas_w, canvas_h, scale)

    inter = ImageChops.darker(canvas_a, canvas_b).histogram()[255]
    union = ImageChops.lighter(canvas_a, canvas_b).histogram()[255]
    if union == 0:
        return 0.0
    return inter / float(union)


def _filter_area_shapes(shapes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    for shape in shapes:
        if shape.get("shape_type") not in SUPPORTED_SHAPE_TYPES:
            continue
        if shape["shape_type"] == "mask":
            decode_mask_shape(shape)  # validates mask payload early
        valid.append(shape)
    return valid


def rasterize_semantic_label_map(
    shapes: list[dict[str, Any]],
    width: int,
    height: int,
    label_to_id: dict[str, int],
) -> Image.Image:
    """Rasterize LabelMe shapes into an 8-bit semantic label map (0 = background)."""
    if width <= 0 or height <= 0:
        raise DataValidationError(f"Image dimensions must be positive, got {width}x{height}.")
    if len(label_to_id) > 255:
        raise DataValidationError(
            f"Semantic label map supports at most 255 foreground classes, got {len(label_to_id)}."
        )
    canvas = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(canvas)

    for shape in _filter_area_shapes(shapes):
        class_id = label_to_id[shape["label"]]
        if shape["shape_type"] == "mask":
            mask_img, origin_x, origin_y = decode_mask_shape(shape)
            _paste_clipped(canvas, mask_img, origin_x, origin_y, fill=class_id)
        else:
            pts = polygon_points_for_shape(shape)
            draw.polygon(pts, fill=class_id, outline=class_id)
    return canvas


def compute_semantic_metrics(
    ai_shapes: list[dict[str, Any]],
    human_shapes: list[dict[str, Any]],
    width: int,
    height: int,
) -> dict[str, Any]:
    """Compute pixel-level semantic segmentation metrics between AI and human labels."""
    ai_valid = _filter_area_shapes(ai_shapes)
    human_valid = _filter_area_shapes(human_shapes)
    labels = sorted({s["label"] for s in ai_valid} | {s["label"] for s in human_valid})
    label_to_id = {label: idx + 1 for idx, label in enumerate(labels)}

    ai_map = rasterize_semantic_label_map(ai_valid, width, height, label_to_id)
    human_map = rasterize_semantic_label_map(human_valid, width, height, label_to_id)

    total_pixels = int(width) * int(height)
    diff_hist = ImageChops.difference(ai_map, human_map).histogram()
    mismatched = total_pixels - int(diff_hist[0])
    pixels_correct = total_pixels - mismatched

    per_class: list[dict[str, Any]] = []
    for label in labels:
        class_id = label_to_id[label]
        lut = [255 if value == class_id else 0 for value in range(256)]
        pred_mask = ai_map.point(lut)
        gt_mask = human_map.point(lut)

        pred_pixels = int(pred_mask.histogram()[255])
        gt_pixels = int(gt_mask.histogram()[255])
        intersection = int(ImageChops.darker(pred_mask, gt_mask).histogram()[255])
        union = int(ImageChops.lighter(pred_mask, gt_mask).histogram()[255])
        if union == 0:
            continue

        iou = intersection / union
        dice_denom = pred_pixels + gt_pixels
        dice = (2.0 * intersection / dice_denom) if dice_denom > 0 else 0.0
        precision = (intersection / pred_pixels) if pred_pixels > 0 else 0.0
        recall = (intersection / gt_pixels) if gt_pixels > 0 else 0.0
        per_class.append(
            {
                "label": label,
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "intersection": intersection,
                "union": union,
                "gt_pixels": gt_pixels,
                "pred_pixels": pred_pixels,
            }
        )

    mean_iou = (
        sum(row["iou"] for row in per_class) / len(per_class) if per_class else None
    )
    mean_dice = (
        sum(row["dice"] for row in per_class) / len(per_class) if per_class else None
    )
    total_gt_pixels = sum(row["gt_pixels"] for row in per_class)
    frequency_weighted_iou = (
        sum(row["iou"] * row["gt_pixels"] for row in per_class) / total_gt_pixels
        if total_gt_pixels > 0
        else None
    )

    return {
        "pixel_accuracy": round(pixels_correct / total_pixels, 4) if total_pixels > 0 else None,
        "mean_iou": round(mean_iou, 4) if mean_iou is not None else None,
        "mean_dice": round(mean_dice, 4) if mean_dice is not None else None,
        "frequency_weighted_iou": (
            round(frequency_weighted_iou, 4) if frequency_weighted_iou is not None else None
        ),
        "pixels_total": total_pixels,
        "pixels_correct": pixels_correct,
        "classes": labels,
        "per_class": per_class,
    }


def aggregate_semantic_metrics(per_image_blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-image semantic metrics into dataset-level stats."""
    pixels_total = 0
    pixels_correct = 0
    class_stats: dict[str, dict[str, int]] = {}

    for block in per_image_blocks:
        pixels_total += int(block.get("pixels_total", 0))
        pixels_correct += int(block.get("pixels_correct", 0))
        for row in block.get("per_class", []):
            label = row["label"]
            entry = class_stats.setdefault(
                label,
                {"intersection": 0, "union": 0, "gt_pixels": 0, "pred_pixels": 0},
            )
            entry["intersection"] += int(row["intersection"])
            entry["union"] += int(row["union"])
            entry["gt_pixels"] += int(row["gt_pixels"])
            entry["pred_pixels"] += int(row["pred_pixels"])

    per_class: list[dict[str, Any]] = []
    for label in sorted(class_stats):
        stats = class_stats[label]
        union = stats["union"]
        if union == 0:
            continue
        intersection = stats["intersection"]
        pred_pixels = stats["pred_pixels"]
        gt_pixels = stats["gt_pixels"]
        iou = intersection / union
        dice_denom = pred_pixels + gt_pixels
        dice = (2.0 * intersection / dice_denom) if dice_denom > 0 else 0.0
        precision = (intersection / pred_pixels) if pred_pixels > 0 else 0.0
        recall = (intersection / gt_pixels) if gt_pixels > 0 else 0.0
        per_class.append(
            {
                "label": label,
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "intersection": intersection,
                "union": union,
                "gt_pixels": gt_pixels,
                "pred_pixels": pred_pixels,
            }
        )

    mean_iou = sum(row["iou"] for row in per_class) / len(per_class) if per_class else None
    mean_dice = sum(row["dice"] for row in per_class) / len(per_class) if per_class else None
    total_gt_pixels = sum(row["gt_pixels"] for row in per_class)
    frequency_weighted_iou = (
        sum(row["iou"] * row["gt_pixels"] for row in per_class) / total_gt_pixels
        if total_gt_pixels > 0
        else None
    )

    return {
        "images": len(per_image_blocks),
        "pixel_accuracy": round(pixels_correct / pixels_total, 4) if pixels_total > 0 else None,
        "mean_iou": round(mean_iou, 4) if mean_iou is not None else None,
        "mean_dice": round(mean_dice, 4) if mean_dice is not None else None,
        "frequency_weighted_iou": (
            round(frequency_weighted_iou, 4) if frequency_weighted_iou is not None else None
        ),
        "pixels_total": pixels_total,
        "pixels_correct": pixels_correct,
        "per_class": per_class,
    }
