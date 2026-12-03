#!/usr/bin/env python3
"""Train, fine-tune, or resume TactileContactNet (single-GPU or torchrun DDP)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tactile_pred.config import load_yaml, resolve_paths
from tactile_pred.data.window_dataset import StandardWindowDataset, SyntheticWindowDataset
from tactile_pred.models.checkpoint import load_model
from tactile_pred.training.trainer import TactileTrainer


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train_epoch17.yaml")
    ap.add_argument("--mode", choices=("fresh", "finetune", "resume"), default="finetune")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Initial checkpoint for finetune/resume")
    ap.add_argument("--train-manifests", nargs="*", type=Path, default=[])
    ap.add_argument("--val-manifests", nargs="*", type=Path, default=[])
    ap.add_argument("--smoke-test", action="store_true", help="Run 2-step synthetic smoke test")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mano-right-lbs", type=Path, default=None)
    ap.add_argument("--dinov3-repo", type=Path, default=None)
    ap.add_argument("--dinov3-weights", type=Path, default=None)
    ap.add_argument("--paths-config", type=Path, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    paths = resolve_paths(
        args.paths_config,
        {
            "checkpoint": args.checkpoint,
            "mano_right_lbs": args.mano_right_lbs,
            "dinov3_repo": args.dinov3_repo,
            "dinov3_weights": args.dinov3_weights,
        },
    )

    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        device = args.device

    try:
        init_ckpt = None if args.mode == "fresh" else paths["checkpoint"]
        model, meta = load_model(
            checkpoint_path=init_ckpt,
            mano_right_lbs=paths["mano_right_lbs"],
            dinov3_repo=paths["dinov3_repo"],
            dinov3_weights=paths["dinov3_weights"] if args.mode == "fresh" else None,
            model_config=cfg.get("model_config", REPO_ROOT / "configs" / "model_epoch17.yaml"),
            device=device,
            training=True,
        )

        if args.smoke_test:
            train_sets = {"synthetic_a": SyntheticWindowDataset(8, seed=1), "synthetic_b": SyntheticWindowDataset(8, seed=2)}
            val_sets = {"synthetic_a": SyntheticWindowDataset(4, seed=10)}
            intensity_sources = ("synthetic_a",)
        else:
            train_sets = {}
            for p in args.train_manifests:
                ds = StandardWindowDataset(p, palmar_mask_path=paths["palmar_masks"])
                train_sets[ds.source] = ds
            val_sets = {}
            for p in args.val_manifests:
                ds = StandardWindowDataset(p, palmar_mask_path=paths["palmar_masks"])
                val_sets[ds.source] = ds
            if not train_sets:
                raise ValueError("Provide --train-manifests <file.json> ... or pass --smoke-test")
            intensity_sources = tuple(cfg.get("data", {}).get("intensity_sources", ()))

        ocfg = cfg.get("optim", {})
        lcfg = cfg.get("loss", {})
        trainer = TactileTrainer(
            model=model,
            train_datasets=train_sets,
            val_datasets=val_sets,
            output_dir=args.output,
            device=device,
            epochs=1 if args.smoke_test else int(args.epochs or ocfg.get("epochs", 3)),
            batch_size_per_gpu=2 if args.smoke_test else int(args.batch_size or ocfg.get("batch_size_per_gpu", 16)),
            num_workers=0 if args.smoke_test else int(ocfg.get("num_workers", 4)),
            learning_rate=float(args.lr or ocfg.get("learning_rate", 3e-5)),
            weight_decay=float(ocfg.get("weight_decay", 0.05)),
            grad_clip_norm=float(ocfg.get("grad_clip_norm", 1.0)),
            contact_pos_weight=float(lcfg.get("contact_pos_weight", 5.0)),
            intensity_smooth_l1_beta=float(lcfg.get("intensity_smooth_l1_beta", 0.1)),
            intensity_weight=float(lcfg.get("intensity_weight", 1.0)),
            intensity_sources=intensity_sources,
            source_loss_mass=None if args.smoke_test else cfg.get("data", {}).get("source_loss_mass"),
            dino_trainable_blocks=ocfg.get("dino_trainable_blocks", (10, 11)),
            fast_geodesic_bias=bool(ocfg.get("fast_geodesic_bias", True)),
            allow_tf32=bool(cfg.get("allow_tf32", False)),
            seed=int(cfg.get("seed", 42)),
            start_epoch=int(meta.get("epoch", 0)) if args.mode == "resume" else 0,
            start_global_step=int(meta.get("global_step", 0)) if args.mode == "resume" else 0,
        )

        if args.mode == "resume" and init_ckpt is not None and Path(init_ckpt).suffix != ".safetensors":
            payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and "optimizer" in payload:
                trainer.optimizer.load_state_dict(payload["optimizer"])

        summary = trainer.fit(max_steps_per_epoch=2 if args.smoke_test else None)
        if trainer.rank == 0:
            print(json.dumps(summary, indent=2))
    finally:
        if is_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
