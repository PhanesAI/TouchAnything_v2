#!/usr/bin/env python3
"""Evaluate TactileContactNet on one or more standardized NPZ window manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tactile_pred.config import resolve_paths
from tactile_pred.data.window_dataset import StandardWindowDataset, SyntheticWindowDataset, collate_windows
from tactile_pred.evaluation.metrics import evaluate_dataloader
from tactile_pred.models.checkpoint import load_model


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifests", nargs="*", type=Path, default=[], help="One or more dataset manifest JSON files")
    ap.add_argument("--synthetic", action="store_true", help="Run evaluation on a deterministic synthetic split")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--mano-right-lbs", type=Path, default=None)
    ap.add_argument("--dinov3-repo", type=Path, default=None)
    ap.add_argument("--paths-config", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--contact-threshold", type=float, default=0.5)
    ap.add_argument("--force-template", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    paths = resolve_paths(
        args.paths_config,
        {"checkpoint": args.checkpoint, "mano_right_lbs": args.mano_right_lbs, "dinov3_repo": args.dinov3_repo},
    )
    model, meta = load_model(
        checkpoint_path=paths["checkpoint"],
        mano_right_lbs=paths["mano_right_lbs"],
        dinov3_repo=paths["dinov3_repo"],
        device=args.device,
        training=False,
    )

    datasets = {}
    if args.synthetic:
        datasets["synthetic"] = SyntheticWindowDataset(num_samples=16)
    for mpath in args.manifests:
        ds = StandardWindowDataset(mpath, palmar_mask_path=paths["palmar_masks"])
        datasets[ds.source] = ds
    if not datasets:
        raise ValueError("Provide --manifests <file.json> ... or --synthetic")

    results = {}
    for name, ds in datasets.items():
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_windows)
        results[name] = evaluate_dataloader(
            model,
            loader,
            device=args.device,
            contact_threshold=args.contact_threshold,
            force_template=args.force_template,
            palmar_mask_path=paths["palmar_masks"],
        )

    macro = {
        "contact_f1": float(np.mean([r["contact_f1"] for r in results.values()])),
        "binned_ap_1000": float(np.mean([r["binned_ap_1000"] for r in results.values()])),
    }
    report = {"checkpoint_meta": meta, "force_template": args.force_template, "macro": macro, "sources": results}

    out = args.output.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
