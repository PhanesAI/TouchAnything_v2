"""Exact Epoch17 image cropping, pinhole UV projection, window-union ROI, and hand canonicalization."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from ..geometry import NUM_MANO_VERTICES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_and_normalize_rgb(
    rgb: np.ndarray,
    bbox_xywh: np.ndarray,
    image_size: Tuple[int, int] = (224, 224),
    bbox_scale: float = 1.0,
) -> torch.Tensor:
    """PIL affine square crop with black padding + ImageNet normalization (exact Epoch17 preprocessing)."""
    pil = Image.fromarray(rgb, mode="RGB")
    x, y, width, height = (float(v) for v in np.asarray(bbox_xywh, dtype=np.float64).reshape(4))
    side = max(width, height) * float(bbox_scale)
    out_h, out_w = int(image_size[0]), int(image_size[1])
    crop = pil.transform(
        (out_w, out_h),
        Image.Transform.AFFINE,
        (
            side / out_w,
            0.0,
            x + width / 2.0 - side / 2.0,
            0.0,
            side / out_h,
            y + height / 2.0 - side / 2.0,
        ),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    arr = np.asarray(crop, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).reshape(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).reshape(3, 1, 1)
    return ((tensor - mean) / std).contiguous()


def project_vertices_to_letterbox_uv(
    vertices_cam: np.ndarray,
    image_size_wh: Sequence[float],
    focal_length: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project camera-space MANO vertices [778, 3] into full-frame square-letterbox UV in [0, 1]."""
    size = np.asarray(image_size_wh, dtype=np.float32).reshape(-1)
    focal = float(focal_length)
    if size.shape != (2,) or focal <= 0.0:
        return np.zeros((NUM_MANO_VERTICES, 2), dtype=np.float32), np.zeros(NUM_MANO_VERTICES, dtype=bool)
    width, height = float(size[0]), float(size[1])
    depth = vertices_cam[:, 2]
    pixels = np.zeros((NUM_MANO_VERTICES, 2), dtype=np.float32)
    positive = depth > 1e-8
    pixels[positive] = vertices_cam[positive, :2] / depth[positive, None] * focal
    pixels[positive, 0] += width / 2.0
    pixels[positive, 1] += height / 2.0

    side = max(width, height)
    origin = np.asarray([width / 2.0 - side / 2.0, height / 2.0 - side / 2.0], dtype=np.float32)
    uv = (pixels - origin[None, :]) / side
    valid = positive & np.isfinite(uv).all(axis=1) & (uv >= 0.0).all(axis=1) & (uv <= 1.0).all(axis=1)
    uv[~valid] = 0.0
    return uv, valid


def compute_fixed_window_roi(
    uv: np.ndarray,
    projection_valid: np.ndarray,
    hand_valid: np.ndarray,
    view_valid: np.ndarray | None = None,
    *,
    expansion: float = 1.8,
    min_points: int = 4,
) -> Tuple[np.ndarray, float] | None:
    """Compute one fixed square window-union ROI (origin_uv, side_uv) for a single hand [T, 778, 2]."""
    valid = np.asarray(projection_valid, dtype=bool) & np.asarray(hand_valid, dtype=bool)[:, None]
    if view_valid is not None:
        valid = valid & np.asarray(view_valid, dtype=bool)[:, None]
    uv_arr = np.asarray(uv, dtype=np.float64)
    valid = valid & np.isfinite(uv_arr).all(axis=-1) & (uv_arr >= 0.0).all(axis=-1) & (uv_arr <= 1.0).all(axis=-1)
    pts = uv_arr[valid]
    if len(pts) < int(min_points):
        return None
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    side = float((hi - lo).max()) * float(expansion)
    if not np.isfinite(side) or side <= 1e-8:
        return None
    origin = (lo + hi) / 2.0 - side / 2.0
    return origin, side


def native_box_from_uv(width: int, height: int, origin_uv: np.ndarray, side_uv: float) -> np.ndarray:
    """Convert letterbox UV square (origin_uv, side_uv) back to native pixel xywh box."""
    canvas = float(max(width, height))
    offset = (np.asarray([width, height], dtype=np.float64) - canvas) / 2.0
    xy = offset + canvas * np.asarray(origin_uv, dtype=np.float64)
    return np.asarray([xy[0], xy[1], canvas * float(side_uv), canvas * float(side_uv)], dtype=np.float32)


def canonicalize_hand(
    images: torch.Tensor,
    mano_vertices: torch.Tensor,
    side: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize left hand (side=0) into shared right-hand space by flipping RGB horizontally and X-mirroring vertices."""
    if side not in (0, 1):
        raise ValueError(f"side must be 0 (left) or 1 (right), got {side}")
    if side == 1:
        return images, mano_vertices
    flipped_images = images.flip(-1)
    mirrored_vertices = mano_vertices.clone()
    mirrored_vertices[..., 0] *= -1.0
    return flipped_images, mirrored_vertices
