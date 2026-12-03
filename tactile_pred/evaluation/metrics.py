"""Exact pooled vertex-level evaluation metrics (F1@0.5, AP1000, Finger/Palm F1, NegFP, Intensity MAE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

import torch
import torch.distributed as dist

from ..geometry import DEFAULT_PALMAR_MASK_PATH, load_surface_mask
from ..models.tactile_net import TactileContactNet


class TactileMetricAccumulator:
    """Accumulate pooled contact & relative intensity metrics across batches (DDP-compatible)."""

    def __init__(
        self,
        *,
        device: torch.device | str = "cpu",
        contact_threshold: float = 0.5,
        palmar_mask_path: str | Path = DEFAULT_PALMAR_MASK_PATH,
    ) -> None:
        self.device = torch.device(device)
        self.threshold = float(contact_threshold)
        self.finger_mask = load_surface_mask("finger", palmar_mask_path)[1].to(self.device)  # [778] right-hand
        self.palm_mask = load_surface_mask("palm", palmar_mask_path)[1].to(self.device)      # [778] right-hand

        # [tp, fp, fn, neg_fp_frames, neg_frames, int_err, int_n, fg_err, fg_n, bg_err, bg_n, valid_c]
        self.sums = torch.zeros(12, dtype=torch.float64, device=self.device)
        self.hist = torch.zeros((2, 1000), dtype=torch.int64, device=self.device)
        self.regions = {
            "finger": torch.zeros(6, dtype=torch.float64, device=self.device),
            "palm": torch.zeros(6, dtype=torch.float64, device=self.device),
        }

    @torch.no_grad()
    def update(self, output: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor]) -> None:
        """Update with single-hand canonical tensors [B, T, 778]."""
        probs = output["contact_logits"].sigmoid()
        pred_pos = probs >= self.threshold
        hv = batch["hand_valid"].to(device=self.device, dtype=torch.bool)[..., None]
        c_mask = batch["contact_valid"].to(device=self.device, dtype=torch.bool) & hv
        y = batch["contact_target"].to(device=self.device) >= 0.5

        self.sums[0] += (c_mask & pred_pos & y).sum()
        self.sums[1] += (c_mask & pred_pos & ~y).sum()
        self.sums[2] += (c_mask & ~pred_pos & y).sum()

        neg_frames = c_mask.any(dim=-1) & ~(c_mask & y).any(dim=-1)
        self.sums[3] += (neg_frames & (pred_pos & c_mask).any(dim=-1)).sum()
        self.sums[4] += neg_frames.sum()
        self.sums[11] += c_mask.sum()

        for name, region_vec in (("finger", self.finger_mask), ("palm", self.palm_mask)):
            rm = c_mask & region_vec[None, None, :]
            r_neg = rm.any(dim=-1) & ~(rm & y).any(dim=-1)
            vals = (
                (rm & pred_pos & y).sum(),
                (rm & pred_pos & ~y).sum(),
                (rm & ~pred_pos & y).sum(),
                (r_neg & (pred_pos & rm).any(dim=-1)).sum(),
                r_neg.sum(),
                rm.sum(),
            )
            for idx, val in enumerate(vals):
                self.regions[name][idx] += val

        if "intensity_valid" in batch and "intensity_target" in batch:
            i_mask = batch["intensity_valid"].to(device=self.device, dtype=torch.bool) & hv
            if i_mask.any():
                err = (output["raw_intensity"] - batch["intensity_target"].to(device=self.device)).abs()
                for offset, sel in ((5, i_mask), (7, i_mask & y), (9, i_mask & ~y)):
                    self.sums[offset] += err[sel].double().sum()
                    self.sums[offset + 1] += sel.sum()

        bins = (probs * 999.0).long().clamp(0, 999)
        for label_val in (0, 1):
            self.hist[label_val] += torch.bincount(bins[c_mask & (y == bool(label_val))], minlength=1000)

    def sync_distributed(self) -> None:
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.hist, op=dist.ReduceOp.SUM)
            for tensor in self.regions.values():
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    def compute(self) -> Dict[str, Any]:
        vals = self.sums.cpu().tolist()
        tp, fp, fn = vals[0], vals[1], vals[2]

        pos_cum = self.hist[1].flip(0).cumsum(0)
        tot_cum = self.hist.sum(0).flip(0).cumsum(0)
        precision_curve = pos_cum / tot_cum.clamp_min(1)
        ap1000 = float((precision_curve * self.hist[1].flip(0)).sum() / self.hist[1].sum().clamp_min(1))

        def safe_ratio(a: float, b: float) -> float | None:
            return float(a / b) if b > 0 else None

        regional: Dict[str, Any] = {}
        for name, vec in self.regions.items():
            a, b, c, fpn, nn, total_v = vec.cpu().tolist()
            regional[name] = {
                "contact_f1": float(2 * a / max(2 * a + b + c, 1.0)),
                "precision": float(a / max(a + b, 1.0)),
                "recall": float(a / max(a + c, 1.0)),
                "iou": float(a / max(a + b + c, 1.0)),
                "negative_hand_fp_rate": safe_ratio(fpn, nn),
                "valid_vertices": int(total_v),
            }

        return {
            "contact_f1": float(2 * tp / max(2 * tp + fp + fn, 1.0)),
            "precision": float(tp / max(tp + fp, 1.0)),
            "recall": float(tp / max(tp + fn, 1.0)),
            "iou": float(tp / max(tp + fp + fn, 1.0)),
            "binned_ap_1000": ap1000,
            "negative_hand_fp_rate": safe_ratio(vals[3], vals[4]),
            "negative_hand_frames": int(vals[4]),
            "negative_hand_frames_with_fp": int(vals[3]),
            "intensity_mae": safe_ratio(vals[5], vals[6]),
            "foreground_mae": safe_ratio(vals[7], vals[8]),
            "background_mae": safe_ratio(vals[9], vals[10]),
            "valid_contact_vertices": int(vals[11]),
            "intensity_valid_vertices": int(vals[6]),
            "contact_threshold": self.threshold,
            "regions": regional,
        }


@torch.inference_mode()
def evaluate_dataloader(
    model: TactileContactNet,
    dataloader: torch.utils.data.DataLoader,
    *,
    device: torch.device | str = "cuda",
    contact_threshold: float = 0.5,
    force_template: bool = False,
    palmar_mask_path: str | Path = DEFAULT_PALMAR_MASK_PATH,
) -> Dict[str, Any]:
    """Evaluate TactileContactNet on any DataLoader yielding canonicalized batches."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    acc = TactileMetricAccumulator(device=dev, contact_threshold=contact_threshold, palmar_mask_path=palmar_mask_path)

    for batch in dataloader:
        images = batch["images"].to(dev, non_blocking=True)
        verts = batch["mano_vertices"].to(dev, non_blocking=True)
        hvalid = batch["hand_valid"].to(dev, non_blocking=True)
        vmask = batch.get("view_mask")
        if vmask is not None:
            vmask = vmask.to(dev, non_blocking=True)
        out = model(images=images, mano_vertices=verts, hand_valid=hvalid, view_mask=vmask, force_template=force_template)
        acc.update(out, batch)

    acc.sync_distributed()
    if was_training:
        model.train()
    return acc.compute()
