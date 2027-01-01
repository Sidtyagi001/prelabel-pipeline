"""Shared filesystem, hashing, immutability, and LabelMe JSON validation helpers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

MANIFEST_FILENAME = "manifest.json"
SUPPORTED_SHAPE_TYPES = frozenset({"rectangle", "polygon", "mask"})


class PipelineError(Exception):
    """Base exception for user-facing pipeline failures."""


class DataValidationError(PipelineError):
    """Raised when input JSON or annotation data is malformed."""


class ImmutabilityError(PipelineError):
    """Raised when a read-only raw input file has been modified or deleted."""


def sha256_file(path: Path) -> str:
    """Return the hex-encoded SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_directory_manifest(directory: Path, ignore_names: set[str] | None = None) -> dict[str, str]:
    """Compute relative-path -> SHA-256 mapping for all files under directory."""
    if not directory.exists():
        raise PipelineError(f"Directory does not exist: {directory}")
    ignored = ignore_names or {MANIFEST_FILENAME}
    manifest: dict[str, str] = {}
    for file_path in sorted(p for p in directory.rglob("*") if p.is_file()):
        if file_path.name in ignored:
            continue
        rel = file_path.relative_to(directory).as_posix()
        manifest[rel] = sha256_file(file_path)
    return manifest


def write_manifest(directory: Path, manifest_path: Path | None = None) -> Path:
    """Write a SHA-256 manifest of all files inside directory."""
    target = manifest_path or (directory / MANIFEST_FILENAME)
    manifest = compute_directory_manifest(directory)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return target


def verify_manifest(directory: Path, manifest_path: Path | None = None) -> dict[str, str]:
    """Verify no files listed in manifest were modified or removed."""
    target = manifest_path or (directory / MANIFEST_FILENAME)
    if not target.exists():
        raise ImmutabilityError(f"Missing raw input manifest: {target}")
    try:
        expected: dict[str, str] = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImmutabilityError(f"Could not read manifest {target}: {exc}") from exc

    if not isinstance(expected, dict):
        raise ImmutabilityError(f"Manifest {target} must be a JSON object.")

    for rel_path, expected_hash in expected.items():
        full_path = directory / rel_path
        if not full_path.exists():
            raise ImmutabilityError(f"Original input file is missing: {full_path}")
        actual_hash = sha256_file(full_path)
        if actual_hash != expected_hash:
            raise ImmutabilityError(
                f"Original input file was modified: {full_path} "
                f"(expected {expected_hash[:12]}..., got {actual_hash[:12]}...)"
            )
    return expected


def load_json(path: Path) -> Any:
    """Load a JSON file with clear error context."""
    if not path.exists():
        raise DataValidationError(f"File not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise DataValidationError(f"Failed to read {path}: {exc}") from exc


def write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON with UTF-8 encoding and trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def validate_labelme_doc(doc: Any, source_path: Path) -> dict[str, Any]:
    """Validate core LabelMe JSON fields and return the normalized dict."""
    if not isinstance(doc, dict):
        raise DataValidationError(f"{source_path}: top-level JSON value must be an object.")

    for key in ("shapes", "imagePath", "imageWidth", "imageHeight"):
        if key not in doc:
            raise DataValidationError(f"{source_path}: missing required key '{key}'.")

    if not isinstance(doc["shapes"], list):
        raise DataValidationError(f"{source_path}: 'shapes' must be a list.")

    width = doc["imageWidth"]
    height = doc["imageHeight"]
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        raise DataValidationError(f"{source_path}: 'imageWidth' and 'imageHeight' must be numeric.")
    if width <= 0 or height <= 0:
        raise DataValidationError(f"{source_path}: 'imageWidth' and 'imageHeight' must be positive.")

    for idx, shape in enumerate(doc["shapes"]):
        if not isinstance(shape, dict):
            raise DataValidationError(f"{source_path}: shape[{idx}] must be an object.")
        label = shape.get("label")
        if not isinstance(label, str) or not label.strip():
            raise DataValidationError(f"{source_path}: shape[{idx}] must have a non-empty string 'label'.")
        shape_type = shape.get("shape_type")
        if not isinstance(shape_type, str) or not shape_type.strip():
            raise DataValidationError(f"{source_path}: shape[{idx}] must have a non-empty string 'shape_type'.")
        points = shape.get("points")
        if not isinstance(points, list) or len(points) == 0:
            raise DataValidationError(f"{source_path}: shape[{idx}] must have a non-empty 'points' list.")
        for pt_idx, pt in enumerate(points):
            if (
                not isinstance(pt, (list, tuple))
                or len(pt) != 2
                or not isinstance(pt[0], (int, float))
                or not isinstance(pt[1], (int, float))
            ):
                raise DataValidationError(
                    f"{source_path}: shape[{idx}].points[{pt_idx}] must be a numeric [x, y] pair."
                )

        if shape_type == "mask":
            if len(points) != 2:
                raise DataValidationError(
                    f"{source_path}: shape[{idx}] with shape_type 'mask' must have exactly 2 points "
                    "(top-left and bottom-right frame corners)."
                )
            mask_b64 = shape.get("mask")
            if not isinstance(mask_b64, str) or not mask_b64.strip():
                raise DataValidationError(
                    f"{source_path}: shape[{idx}] with shape_type 'mask' must include a non-empty "
                    "base64-encoded 'mask' PNG."
                )
            try:
                raw_mask = base64.b64decode(mask_b64)
            except (binascii.Error, ValueError) as exc:
                raise DataValidationError(
                    f"{source_path}: shape[{idx}] has invalid base64 'mask': {exc}"
                ) from exc
            try:
                with Image.open(io.BytesIO(raw_mask)) as mask_img:
                    mask_img.load()
                    if mask_img.width <= 0 or mask_img.height <= 0:
                        raise ValueError("mask image has zero size")
            except Exception as exc:
                raise DataValidationError(
                    f"{source_path}: shape[{idx}] has invalid PNG 'mask': {exc}"
                ) from exc

    return doc


def make_labelme_shape(
    label: str,
    shape_type: str,
    points: list[list[float]],
    description: str = "",
    mask: str | None = None,
) -> dict[str, Any]:
    """Create a LabelMe-compatible shape dictionary.

    For ASCII masks (``shape_type='mask'``), pass the base64-encoded PNG in
    ``mask``; ``points`` must contain exactly two frame-corner points.
    """
    return {
        "label": label,
        "points": [[round(float(x), 2), round(float(y), 2)] for x, y in points],
        "group_id": None,
        "description": description,
        "shape_type": shape_type,
        "flags": {},
        "mask": mask,
    }


def make_labelme_doc(
    image_path: str,
    image_width: int,
    image_height: int,
    shapes: list[dict[str, Any]],
    version: str = "5.5.0",
) -> dict[str, Any]:
    """Create a LabelMe-compatible annotation document (with imageData=null)."""
    return {
        "version": version,
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path,
        "imageData": None,
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
    }
