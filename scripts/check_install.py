#!/usr/bin/env python3
"""Verify installation, asset paths, checkpoint loading, and a dummy forward pass."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tactile_pred.config import resolve_paths
from tactile_pred.geometry import load_palmar_masks
from tactile_pred.models.checkpoint import load_model, sha256_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--mano-right-lbs", type=Path, default=None)
    ap.add_argument("--dinov3-repo", type=Path, default=None)
    ap.add_argument("--paths-config", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    paths = resolve_paths(
        args.paths_config,
        {"checkpoint": args.checkpoint, "mano_right_lbs": args.mano_right_lbs, "dinov3_repo": args.dinov3_repo},
    )
    masks = load_palmar_masks(paths["palmar_masks"])
    assert masks["full_hand"].sum(axis=1).tolist() == [404, 404]

    model, meta = load_model(
        checkpoint_path=paths["checkpoint"],
        mano_right_lbs=paths["mano_right_lbs"],
        dinov3_repo=paths["dinov3_repo"],
        device=args.device,
        training=False,
    )
    with torch.inference_mode():
        images = torch.zeros((1, 8, 3, 224, 224), device=args.device)
        verts = model.decoder.canonical_vertices[None, None].expand(1, 8, -1, -1).to(args.device)
        out = model(images=images, mano_vertices=verts)
        assert out["contact_logits"].shape == (1, 8, 778)
        assert out["raw_intensity"].shape == (1, 8, 778)
        assert torch.isfinite(out["contact_logits"]).all()
        assert torch.isfinite(out["raw_intensity"]).all()

    report = {
        "status": "ok",
        "device": args.device,
        "checkpoint": paths["checkpoint"],
        "checkpoint_sha256": sha256_file(paths["checkpoint"]) if paths["checkpoint"] else None,
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
        "palmar_vertices_per_hand": masks["full_hand"].sum(axis=1).tolist(),
        "meta": meta,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
