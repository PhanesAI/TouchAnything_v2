#!/usr/bin/env python3
"""End-to-end single-video tactile contact & relative intensity inference CLI (TouchAnything v2)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tactile_pred.config import resolve_paths
from tactile_pred.inference.predictor import VideoTactilePredictor
from tactile_pred.inference.visualizer import render_prediction_video
from tactile_pred.models.checkpoint import load_model


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True, help="Input RGB video (.mp4/.avi/.mov)")
    ap.add_argument("--output", type=Path, required=True, help="Output directory")
    ap.add_argument("--mano-jsonl", type=Path, default=None, help="Precomputed per-frame WiLoR MANO JSONL")
    ap.add_argument("--force-template", action="store_true", help="Pose-free mode using neutral MANO template")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to TouchAnything v2 .safetensors or .pt checkpoint")
    ap.add_argument("--mano-right-lbs", type=Path, default=None)
    ap.add_argument("--dinov3-repo", type=Path, default=None)
    ap.add_argument("--paths-config", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--contact-threshold", type=float, default=0.5)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--wilor-python", type=str, default=None, help="Python executable for WiLoR environment")
    return ap.parse_args()


def _run_pose_subprocess(video: Path, mano_jsonl: Path, paths: dict, device: str, wilor_python: str) -> None:
    snippet = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from tactile_pred.inference.wilor_pose import run_wilor_on_video; "
        "run_wilor_on_video(sys.argv[2], sys.argv[3], "
        "wilor_repo=sys.argv[4], wilor_checkpoint=sys.argv[5], wilor_model_config=sys.argv[6], "
        "detector_checkpoint=sys.argv[7], mano_dir=sys.argv[8], device=sys.argv[9])"
    )
    cmd = [
        wilor_python,
        "-c",
        snippet,
        str(REPO_ROOT),
        str(video),
        str(mano_jsonl),
        str(paths["wilor_repo"]),
        str(paths["wilor_checkpoint"]),
        str(paths["wilor_model_config"]),
        str(paths["wilor_detector"]),
        str(paths["wilor_mano_dir"]),
        device,
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    paths = resolve_paths(
        args.paths_config,
        {
            "checkpoint": args.checkpoint,
            "mano_right_lbs": args.mano_right_lbs,
            "dinov3_repo": args.dinov3_repo,
            "wilor_python": args.wilor_python,
        },
    )
    video = args.video.expanduser().resolve()
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_jsonl = args.mano_jsonl.expanduser().resolve() if args.mano_jsonl else None
    if pose_jsonl is None and not args.force_template:
        pose_jsonl = out_dir / "mano.jsonl"
        print(f"[1/3] Running WiLoR hand pose estimation -> {pose_jsonl}", flush=True)
        _run_pose_subprocess(video, pose_jsonl, paths, args.device, str(paths["wilor_python"] or sys.executable))

    print(f"[2/3] Loading Epoch17 tactile model from {paths['checkpoint']}", flush=True)
    model, meta = load_model(
        checkpoint_path=paths["checkpoint"],
        mano_right_lbs=paths["mano_right_lbs"],
        dinov3_repo=paths["dinov3_repo"],
        device=args.device,
        training=False,
    )
    predictor = VideoTactilePredictor(
        model,
        device=args.device,
        palmar_mask_path=paths["palmar_masks"],
        batch_size=args.batch_size,
        force_template=args.force_template,
    )
    preds = predictor.predict_video(video, pose_jsonl=pose_jsonl, max_frames=args.max_frames)

    npz_path = out_dir / "predictions.npz"
    np.savez_compressed(
        npz_path,
        contact_probability=preds["contact_probability"],
        raw_intensity_01=preds["raw_intensity_01"],
        gated_intensity_01=preds["gated_intensity_01"],
        vertex_valid=preds["vertex_valid"],
        mano_valid=preds["mano_valid"],
        surface_mask=preds["surface_mask"],
        frame_index=preds["frame_index"],
        fps=preds["fps"],
        fusion_weight_sum=preds["fusion_weight_sum"],
    )

    summary = dict(preds["summary"], checkpoint_meta=meta, predictions_npz=str(npz_path))
    if not args.skip_render:
        print(f"[3/3] Rendering 3-panel visualization video -> {out_dir / 'prediction.mp4'}", flush=True)
        render_info = render_prediction_video(
            video,
            preds,
            out_dir / "prediction.mp4",
            mano_right_lbs=paths["mano_right_lbs"],
            palmar_mask_path=paths["palmar_masks"],
            preview_jpg=out_dir / "preview.jpg",
            contact_threshold=args.contact_threshold,
        )
        summary["render"] = render_info

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
