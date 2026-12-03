"""Clean WiLoR 3D hand pose & MANO estimation wrapper for raw video inference."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch


@contextmanager
def _trusted_torch_load():
    """Allow Ultralytics YOLO checkpoint loading under PyTorch >= 2.6."""
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32)


def _select_detections(boxes: np.ndarray, handedness: np.ndarray, scores: np.ndarray):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    handedness = np.asarray(handedness, dtype=np.float32).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    keep = (
        np.isfinite(boxes).all(axis=1)
        & np.isfinite(scores)
        & np.isin(handedness, [0, 1])
        & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    )
    return boxes[keep], handedness[keep], scores[keep]


def _extract_mano_record(
    result: Dict[str, Any],
    batch: Dict[str, Any],
    index: int,
    *,
    score: float,
    is_right: int,
    pred_cam: torch.Tensor,
    cam_t: np.ndarray,
    focal_length: float,
) -> Dict[str, Any]:
    vertices = _to_numpy(result["pred_vertices"][index]).copy()
    vertices[:, 0] *= 2 * int(is_right) - 1
    camera_translation = _to_numpy(cam_t).reshape(3)
    vertices_cam = vertices + camera_translation[None, :]
    image_size = _to_numpy(batch["img_size"][index]).reshape(-1)
    return {
        "score": float(score),
        "is_right": int(is_right),
        "handedness": "right" if int(is_right) else "left",
        "canonical_model": "MANO_RIGHT",
        "left_hand_conversion": "mirror_x",
        "pred_cam": _to_numpy(pred_cam).reshape(-1).astype(float).tolist(),
        "cam_t": camera_translation.astype(float).tolist(),
        "focal_length": float(focal_length),
        "image_size": image_size.astype(float).tolist(),
        "vertices": vertices.astype(float).tolist(),
        "vertices_cam": vertices_cam.astype(float).tolist(),
    }


def _choose_best_hands(hands: List[Dict[str, Any]]) -> Dict[str, Any]:
    best: Dict[int, tuple[float, Dict[str, Any]]] = {}
    for item in hands:
        side = int(item["is_right"])
        cand = (float(item["score"]), item["mano"])
        if side not in best or cand[0] > best[side][0]:
            best[side] = cand
    return {
        "left_mano": best[0][1] if 0 in best else {},
        "right_mano": best[1][1] if 1 in best else {},
    }


def _prepare_wilor_cwd(mano_dir: Path) -> Path:
    """Create a temporary runtime dir with mano_data symlink/copy expected by WiLoR's loader."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="wilor_runtime_"))
    target = tmp_dir / "mano_data"
    try:
        target.symlink_to(mano_dir.resolve(), target_is_directory=True)
    except OSError:
        import shutil
        shutil.copytree(mano_dir.resolve(), target)
    return tmp_dir


def run_wilor_on_video(
    video_path: str | Path,
    output_jsonl: str | Path,
    *,
    wilor_repo: str | Path,
    wilor_checkpoint: str | Path,
    wilor_model_config: str | Path,
    detector_checkpoint: str | Path,
    mano_dir: str | Path,
    device: str = "cuda:0",
    confidence_threshold: float = 0.3,
    nms_iou_threshold: float = 0.5,
    rescale_factor: float = 2.0,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Run official WiLoR detector + hand mesh estimator frame-by-frame and write mano.jsonl."""
    video = Path(video_path).expanduser().resolve()
    out_file = Path(output_jsonl).expanduser().resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    repo = Path(wilor_repo).expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from ultralytics import YOLO
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.models import load_wilor
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "wilor_ultralytics"))
    dev = torch.device(device)
    started = time.perf_counter()

    old_cwd = Path.cwd()
    runtime_dir = _prepare_wilor_cwd(Path(mano_dir))
    try:
        os.chdir(runtime_dir)
        model, model_cfg = load_wilor(
            checkpoint_path=str(Path(wilor_checkpoint).expanduser().resolve()),
            cfg_path=str(Path(wilor_model_config).expanduser().resolve()),
            init_renderer=False,
        )
        model = model.to(dev).eval()
        with _trusted_torch_load():
            detector = YOLO(str(Path(detector_checkpoint).expanduser().resolve())).to(dev)
    finally:
        os.chdir(old_cwd)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_idx = 0

    with out_file.open("w", encoding="utf-8") as handle:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pred = detector.predict(
                source=frame,
                conf=float(confidence_threshold),
                iou=float(nms_iou_threshold),
                verbose=False,
            )[0]
            if pred.boxes is None or len(pred.boxes) == 0:
                row: Dict[str, Any] = {"left_mano": {}, "right_mano": {}, "num_detections": 0}
            else:
                boxes = pred.boxes.xyxy.detach().cpu().float().numpy()
                handed = pred.boxes.cls.detach().cpu().float().numpy()
                scores = pred.boxes.conf.detach().cpu().float().numpy()
                boxes, handed, scores = _select_detections(boxes, handed, scores)
                if len(boxes) == 0:
                    row = {"left_mano": {}, "right_mano": {}, "num_detections": 0}
                else:
                    ds = ViTDetDataset(model_cfg, frame, boxes, handed, rescale_factor=float(rescale_factor), fp16=False)
                    loader = torch.utils.data.DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=0)
                    hands: List[Dict[str, Any]] = []
                    for batch in loader:
                        batch = recursive_to(batch, dev)
                        with torch.inference_mode():
                            res = model(batch)
                        mult = 2 * batch["right"] - 1
                        pred_cam = res["pred_cam"].clone()
                        pred_cam[:, 1] = mult * pred_cam[:, 1]
                        img_size = batch["img_size"].float()
                        focal = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
                        cam_full = cam_crop_to_full(
                            pred_cam, batch["box_center"].float(), batch["box_size"].float(), img_size, focal
                        ).detach().cpu().numpy()
                        focal_val = float(focal.detach().cpu().item())
                        for j in range(batch["img"].shape[0]):
                            is_r = int(batch["right"][j].detach().cpu().item())
                            pid = int(batch["personid"][j].detach().cpu().item())
                            sc = float(scores[pid])
                            hands.append(
                                {
                                    "score": sc,
                                    "is_right": is_r,
                                    "mano": _extract_mano_record(
                                        res, batch, j, score=sc, is_right=is_r,
                                        pred_cam=pred_cam[j], cam_t=cam_full[j], focal_length=focal_val,
                                    ),
                                }
                            )
                    row = _choose_best_hands(hands)
                    row["num_detections"] = int(len(boxes))
            row["frame_index"] = frame_idx
            row["timestamp_s"] = frame_idx / fps
            handle.write(json.dumps(row) + "\n")
            frame_idx += 1
    cap.release()
    return {"frames": frame_idx, "fps": fps, "elapsed_s": time.perf_counter() - started, "output_jsonl": str(out_file)}
