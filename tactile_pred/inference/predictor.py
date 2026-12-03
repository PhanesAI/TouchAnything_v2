"""Exact Epoch17 sliding-window video predictor (T=8, stride=2, triangular overlap fusion, palmar404)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import torch

from ..data.transforms import (
    canonicalize_hand,
    compute_fixed_window_roi,
    crop_and_normalize_rgb,
    native_box_from_uv,
    project_vertices_to_letterbox_uv,
)
from ..geometry import DEFAULT_PALMAR_MASK_PATH, NUM_MANO_VERTICES, load_surface_mask
from ..models.tactile_net import TactileContactNet

TRIANGULAR_WEIGHTS_T8 = np.asarray([1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)


def _parse_finite_vertices(values: Any) -> np.ndarray | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape != (NUM_MANO_VERTICES, 3) or not np.isfinite(arr).all():
        return None
    return arr


def validate_pose_alignment(rows: Sequence[Mapping[str, Any]], width: int, height: int, num_frames: int) -> None:
    """Strictly verify frame count, ordering, image dimensions, and finite MANO geometry."""
    if num_frames <= 0 or len(rows) != num_frames:
        raise ValueError(f"Video has {num_frames} frames but pose JSONL has {len(rows)} rows.")
    for idx, row in enumerate(rows):
        if row.get("frame_index") != idx:
            raise ValueError(f"Pose frame_index mismatch at row {idx}: got {row.get('frame_index')}")
        for side in ("left", "right"):
            hand = row.get(f"{side}_mano") or {}
            if not hand:
                continue
            size = np.asarray(hand.get("image_size", []), dtype=float)
            if size.shape != (2,) or not np.allclose(size, [width, height], atol=0.01, rtol=0.0):
                raise ValueError(f"Image size mismatch at frame {idx}/{side}: {size} vs {[width, height]}")
            for key in ("vertices", "vertices_cam"):
                v = np.asarray(hand.get(key, []), dtype=float)
                if v.shape != (NUM_MANO_VERTICES, 3) or not np.isfinite(v).all():
                    raise ValueError(f"Non-finite or invalid {key} at frame {idx}/{side}")
            focal = float(hand.get("focal_length", 0.0))
            if not np.isfinite(focal) or focal <= 0.0:
                raise ValueError(f"Invalid focal_length at frame {idx}/{side}: {focal}")


def extract_frame_geometry(row: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """Parse one mano.jsonl row into bilateral local vertices, letterbox UVs, and validity masks."""
    vertices = np.zeros((2, NUM_MANO_VERTICES, 3), dtype=np.float32)
    vertex_uv = np.zeros((2, NUM_MANO_VERTICES, 2), dtype=np.float32)
    proj_valid = np.zeros((2, NUM_MANO_VERTICES), dtype=bool)
    mano_valid = np.zeros(2, dtype=bool)

    for side_idx, side in enumerate(("left", "right")):
        mano = row.get(f"{side}_mano") or {}
        local = _parse_finite_vertices(mano.get("vertices"))
        cam = _parse_finite_vertices(mano.get("vertices_cam"))
        if local is None or cam is None:
            continue
        vertices[side_idx] = local
        mano_valid[side_idx] = True
        uv, valid = project_vertices_to_letterbox_uv(cam, mano.get("image_size", []), float(mano.get("focal_length", 0.0)))
        vertex_uv[side_idx] = uv
        proj_valid[side_idx] = valid

    return {
        "mano_vertices": vertices,
        "mano_vertex_uv": vertex_uv,
        "mano_projection_valid": proj_valid,
        "mano_valid": mano_valid,
    }


def pack_hand_windows(
    geom_windows: Sequence[Sequence[Dict[str, np.ndarray]]],
    rgb_windows: Sequence[Sequence[np.ndarray]],
    side: int,
    *,
    image_size: Tuple[int, int] = (224, 224),
    roi_expansion: float = 1.8,
    roi_min_points: int = 4,
    device: torch.device | str = "cuda",
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Pack a batch of T8 windows for one hand side (0=left mirrored, 1=right) with fixed window-union ROI."""
    img_list: List[torch.Tensor] = []
    vert_list: List[torch.Tensor] = []
    valid_list: List[torch.Tensor] = []
    fallback_count = 0

    for g_win, rgb_win in zip(geom_windows, rgb_windows):
        uv = np.stack([f["mano_vertex_uv"][side] for f in g_win], axis=0)            # [T, 778, 2]
        pvalid = np.stack([f["mano_projection_valid"][side] for f in g_win], axis=0) # [T, 778]
        hvalid = np.stack([f["mano_valid"][side] for f in g_win], axis=0)            # [T]
        verts = np.stack([f["mano_vertices"][side] for f in g_win], axis=0)          # [T, 778, 3]

        plan = compute_fixed_window_roi(uv, pvalid, hvalid, expansion=roi_expansion, min_points=roi_min_points)
        if plan is None:
            fallback_count += 1

        cropped = []
        for frame in rgb_win:
            h, w = frame.shape[:2]
            if plan is None:
                box = np.asarray([0.0, 0.0, float(w), float(h)], dtype=np.float32)
            else:
                origin, side_uv = plan
                box = native_box_from_uv(w, h, origin, side_uv)
            cropped.append(crop_and_normalize_rgb(frame, box, image_size=image_size, bbox_scale=1.0))

        images_t = torch.stack(cropped, dim=0)         # [T, 3, H, W]
        verts_t = torch.from_numpy(verts)              # [T, 778, 3]
        valid_t = torch.from_numpy(hvalid)             # [T]
        images_t, verts_t = canonicalize_hand(images_t, verts_t, side=side)

        img_list.append(images_t)
        vert_list.append(verts_t)
        valid_list.append(valid_t)

    batch = {
        "images": torch.stack(img_list, dim=0).to(device=device),
        "mano_vertices": torch.stack(vert_list, dim=0).to(device=device),
        "hand_valid": torch.stack(valid_list, dim=0).to(device=device),
    }
    return batch, fallback_count


class VideoTactilePredictor:
    """Offline sliding-window bilateral tactile predictor matching Epoch17 inference protocol."""

    def __init__(
        self,
        model: TactileContactNet,
        *,
        device: str | torch.device = "cuda",
        palmar_mask_path: str | Path = DEFAULT_PALMAR_MASK_PATH,
        window_size: int = 8,
        stride: int = 2,
        batch_size: int = 16,
        roi_expansion: float = 1.8,
        roi_min_points: int = 4,
        force_template: bool = False,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.surface_mask = load_surface_mask("full_hand", palmar_mask_path).numpy()
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.batch_size = int(batch_size)
        self.roi_expansion = float(roi_expansion)
        self.roi_min_points = int(roi_min_points)
        self.force_template = bool(force_template)

        if self.window_size == 8:
            self.overlap_weights = TRIANGULAR_WEIGHTS_T8
        else:
            half = np.minimum(np.arange(self.window_size) + 1, self.window_size - np.arange(self.window_size))
            self.overlap_weights = half.astype(np.float32)

    @torch.inference_mode()
    def predict_video(
        self,
        video_path: str | Path,
        pose_jsonl: str | Path | None = None,
        *,
        max_frames: int | None = None,
    ) -> Dict[str, Any]:
        """Run bilateral tactile contact & relative intensity prediction on a video.

        If `pose_jsonl` is None, requires `force_template=True` (uses full-frame crop + neutral template).
        """
        started = time.perf_counter()
        video = Path(video_path).expanduser().resolve()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        rows: List[Dict[str, Any]] | None = None
        if pose_jsonl is not None:
            pose_file = Path(pose_jsonl).expanduser().resolve()
            rows = [json.loads(line) for line in pose_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            total_frames = len(rows)
            validate_pose_alignment(rows, width, height, total_frames)
        elif not self.force_template:
            cap.release()
            raise ValueError("pose_jsonl is required unless force_template=True.")

        n_frames = min(total_frames, int(max_frames)) if max_frames is not None else total_frames
        if n_frames < self.window_size:
            cap.release()
            raise ValueError(f"Video has {n_frames} frames, fewer than window_size={self.window_size}.")

        starts = list(range(0, n_frames - self.window_size + 1, self.stride))
        if starts[-1] != n_frames - self.window_size:
            starts.append(n_frames - self.window_size)

        prob_sum = np.zeros((n_frames, 2, NUM_MANO_VERTICES), dtype=np.float32)
        raw_int_sum = np.zeros((n_frames, 2, NUM_MANO_VERTICES), dtype=np.float32)
        weight_sum = np.zeros(n_frames, dtype=np.float32)
        mano_valid = np.zeros((n_frames, 2), dtype=bool)

        geom_cache: Dict[int, Dict[str, np.ndarray]] = {}
        rgb_cache: Dict[int, np.ndarray] = {}
        decoded = 0
        roi_fallbacks = [0, 0]

        try:
            for offset in range(0, len(starts), self.batch_size):
                batch_starts = starts[offset : offset + self.batch_size]
                end_frame = batch_starts[-1] + self.window_size
                while decoded < end_frame:
                    ok, bgr = cap.read()
                    if not ok:
                        raise RuntimeError(f"Unexpected EOF while decoding frame {decoded}/{n_frames}")
                    rgb_cache[decoded] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if rows is not None:
                        geom = extract_frame_geometry(rows[decoded])
                    else:
                        geom = {
                            "mano_vertices": np.zeros((2, NUM_MANO_VERTICES, 3), dtype=np.float32),
                            "mano_vertex_uv": np.zeros((2, NUM_MANO_VERTICES, 2), dtype=np.float32),
                            "mano_projection_valid": np.zeros((2, NUM_MANO_VERTICES), dtype=bool),
                            "mano_valid": np.ones(2, dtype=bool),
                        }
                    geom_cache[decoded] = geom
                    mano_valid[decoded] = geom["mano_valid"]
                    decoded += 1

                g_windows = [[geom_cache[i] for i in range(s, s + self.window_size)] for s in batch_starts]
                r_windows = [[rgb_cache[i] for i in range(s, s + self.window_size)] for s in batch_starts]

                for side in (0, 1):
                    inp, fb = pack_hand_windows(
                        g_windows,
                        r_windows,
                        side=side,
                        roi_expansion=self.roi_expansion,
                        roi_min_points=self.roi_min_points,
                        device=self.device,
                    )
                    roi_fallbacks[side] += fb
                    out = self.model(
                        images=inp["images"],
                        mano_vertices=inp["mano_vertices"],
                        hand_valid=inp["hand_valid"],
                        force_template=self.force_template,
                    )
                    probs = out["contact_logits"].sigmoid().cpu().numpy()
                    raw_int = out["raw_intensity"].cpu().numpy()
                    for j, s in enumerate(batch_starts):
                        prob_sum[s : s + self.window_size, side] += probs[j] * self.overlap_weights[:, None]
                        raw_int_sum[s : s + self.window_size, side] += raw_int[j] * self.overlap_weights[:, None]

                for s in batch_starts:
                    weight_sum[s : s + self.window_size] += self.overlap_weights

                cutoff = end_frame - (self.window_size - 1)
                for idx in list(geom_cache.keys()):
                    if idx < cutoff:
                        del geom_cache[idx]
                        del rgb_cache[idx]
        finally:
            cap.release()

        prob = prob_sum / weight_sum[:, None, None]
        raw_intensity = raw_int_sum / weight_sum[:, None, None]
        vertex_valid = mano_valid[..., None] & self.surface_mask[None]
        prob[~vertex_valid] = np.nan
        raw_intensity[~vertex_valid] = np.nan
        gated_intensity = raw_intensity * prob

        return {
            "contact_probability": prob,
            "raw_intensity_01": raw_intensity,
            "gated_intensity_01": gated_intensity,
            "vertex_valid": vertex_valid,
            "mano_valid": mano_valid,
            "surface_mask": self.surface_mask,
            "frame_index": np.arange(n_frames, dtype=np.int64),
            "fps": float(fps),
            "fusion_weight_sum": weight_sum,
            "summary": {
                "frames": n_frames,
                "fps": float(fps),
                "valid_frames": mano_valid.sum(axis=0).tolist(),
                "roi_fallback_windows": roi_fallbacks,
                "force_template": self.force_template,
                "elapsed_s": time.perf_counter() - started,
            },
        }
