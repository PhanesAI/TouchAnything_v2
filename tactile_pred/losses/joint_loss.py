"""Exact Epoch17 joint loss: weighted Contact BCE + balanced pos/neg SmoothL1 relative intensity."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import torch
import torch.nn.functional as F


def compute_global_denominators(
    contact_target: torch.Tensor,
    contact_valid: torch.Tensor,
    intensity_valid: torch.Tensor,
    hand_valid: torch.Tensor,
) -> list[int]:
    """Count [valid_contact_verts, valid_pos_intensity_verts, valid_neg_intensity_verts]."""
    hv = hand_valid.bool()[..., None]
    cv = contact_valid.bool() & hv
    iv = intensity_valid.bool() & hv
    pos = contact_target >= 0.5
    return [int(cv.sum().item()), int((iv & pos).sum().item()), int((iv & ~pos).sum().item())]


def joint_contact_intensity_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    pos_weight: float = 5.0,
    smooth_l1_beta: float = 0.1,
    global_counts: Sequence[int] | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute Contact BCE (pos_weight=5.0) and class-balanced SmoothL1 (beta=0.1) intensity loss.

    Args:
        output: Dict from TactileContactNet with 'contact_logits' [B,T,778] and 'raw_intensity' [B,T,778].
        batch: Dict with 'contact_target', 'contact_valid', 'intensity_target', 'intensity_valid', 'hand_valid'.
        pos_weight: Positive class weight for BCEWithLogitsLoss (5.0 in Epoch17).
        smooth_l1_beta: Smooth L1 beta (0.1 in Epoch17).
        global_counts: Optional all-reduced [n_contact, n_int_pos, n_int_neg] across DDP ranks.
    """
    logits = output["contact_logits"]
    raw_intensity = output["raw_intensity"]
    target_contact = batch["contact_target"].to(device=logits.device, dtype=logits.dtype)
    hv = batch["hand_valid"].to(device=logits.device, dtype=torch.bool)[..., None]

    c_valid = batch["contact_valid"].to(device=logits.device, dtype=torch.bool) & hv
    i_valid = batch["intensity_valid"].to(device=logits.device, dtype=torch.bool) & hv
    is_pos = target_contact >= 0.5

    if global_counts is None:
        counts = [
            max(int(c_valid.sum().item()), 1),
            int((i_valid & is_pos).sum().item()),
            int((i_valid & ~is_pos).sum().item()),
        ]
    else:
        counts = [int(global_counts[0]), int(global_counts[1]), int(global_counts[2])]

    clean_contact = torch.where(c_valid, target_contact, 0.0)
    bce_per_vert = F.binary_cross_entropy_with_logits(
        logits,
        clean_contact,
        pos_weight=logits.new_tensor(float(pos_weight)),
        reduction="none",
    )
    contact_loss = (bce_per_vert * c_valid.to(logits.dtype)).sum() / max(counts[0], 1)

    target_intensity = torch.where(
        i_valid,
        batch["intensity_target"].to(device=raw_intensity.device, dtype=raw_intensity.dtype),
        0.0,
    )
    err = F.smooth_l1_loss(raw_intensity, target_intensity, beta=float(smooth_l1_beta), reduction="none")

    pos_mask = i_valid & is_pos
    neg_mask = i_valid & ~is_pos
    active_groups = int(counts[1] > 0) + int(counts[2] > 0)
    if active_groups > 0:
        pos_term = (err * pos_mask.to(err.dtype)).sum() / max(counts[1], 1)
        neg_term = (err * neg_mask.to(err.dtype)).sum() / max(counts[2], 1)
        intensity_loss = (pos_term + neg_term) / active_groups
    else:
        intensity_loss = raw_intensity.sum() * 0.0

    return {
        "contact": contact_loss,
        "intensity": intensity_loss,
        "total": contact_loss + intensity_loss,
    }
