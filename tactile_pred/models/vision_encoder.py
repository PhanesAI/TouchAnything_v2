"""Clean DINOv3 ViT-B/16 vision encoder with centered temporal positional neck."""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import torch
import torch.nn as nn


def build_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    """Standard sinusoidal positional encoding buffer of shape [1, max_len, d_model]."""
    position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    odd_cols = pe[0, :, 1::2].shape[-1]
    pe[0, :, 1::2] = torch.cos(position * div_term[:odd_cols])
    return pe


class CenteredTemporalNeck(nn.Module):
    """Linear projection + centered sinusoidal temporal PE + LayerNorm (0 transformer layers).

    For a window of length T <= max_len (e.g., T=8 with max_len=16), positions are sliced
    from the center [start : start + T] where start = (max_len - T) // 2 (positions 4..11).
    """

    def __init__(self, embed_dim: int = 768, max_len: int = 16) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.max_len = int(max_len)
        self.input_proj = nn.Linear(embed_dim, embed_dim)
        self.register_buffer("pe", build_sinusoidal_pe(max_len, embed_dim), persistent=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform [B, T, N, D] patch tokens."""
        bsz, time_steps, num_tokens, dim = x.shape
        if time_steps > self.max_len:
            raise ValueError(f"Window length {time_steps} exceeds max_len={self.max_len}")
        x = self.input_proj(x)
        start = (self.max_len - time_steps) // 2
        pe_slice = self.pe[:, start : start + time_steps, :].to(device=x.device, dtype=x.dtype)
        # Add along temporal dimension: [1, T, 1, D]
        x = x + pe_slice.unsqueeze(2)
        return self.norm(x)


def load_dinov3_vitb16(
    dinov3_repo: str | Path,
    weights_path: str | Path | None = None,
) -> nn.Module:
    """Instantiate official DINOv3 ViT-B/16 from a local clone of facebookresearch/dinov3."""
    repo = Path(dinov3_repo).expanduser().resolve()
    if not (repo / "hubconf.py").is_file():
        raise FileNotFoundError(
            f"Official DINOv3 repository not found at {repo}. "
            "Clone https://github.com/facebookresearch/dinov3 and set dinov3_repo in configs/paths.yaml."
        )
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from dinov3.hub.backbones import dinov3_vitb16

    if weights_path is not None:
        wpath = Path(weights_path).expanduser().resolve()
        if not wpath.is_file():
            raise FileNotFoundError(f"DINOv3 pretrained weights not found: {wpath}")
        return dinov3_vitb16(weights=str(wpath))
    return dinov3_vitb16(pretrained=False)


class DINOv3VisionEncoder(nn.Module):
    """Single-view DINOv3 ViT-B/16 patch encoder for Epoch17."""

    def __init__(
        self,
        backbone: nn.Module,
        embed_dim: int = 768,
        temporal_max_len: int = 16,
        dropout: float = 0.1,
        backbone_eval_mode: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.embed_dim = int(embed_dim)
        self.backbone_eval_mode = bool(backbone_eval_mode)
        self.view_embed = nn.Parameter(torch.zeros(1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        self.temporal_neck = CenteredTemporalNeck(embed_dim=embed_dim, max_len=temporal_max_len)

        if self.backbone_eval_mode:
            self.backbone.eval()

    def configure_trainable_blocks(self, trainable_blocks: Sequence[int] = (10, 11)) -> list[str]:
        """Freeze entire DINOv3 backbone except the specified transformer block indices."""
        self.backbone.requires_grad_(False)
        for idx in trainable_blocks:
            self.backbone.blocks[int(idx)].requires_grad_(True)
        if self.backbone_eval_mode:
            self.backbone.eval()
        return [n for n, p in self.backbone.named_parameters() if p.requires_grad]

    def frozen_prefix_digest(self, trainable_blocks: Iterable[int] = (10, 11)) -> str:
        """SHA-256 over all frozen DINOv3 backbone tensors (audit guard during training)."""
        prefixes = tuple(f"blocks.{int(i)}." for i in trainable_blocks)
        digest = hashlib.sha256()
        for name, tensor in self.backbone.state_dict().items():
            if name.startswith(prefixes):
                continue
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def train(self, mode: bool = True) -> "DINOv3VisionEncoder":
        super().train(mode)
        if self.backbone_eval_mode:
            self.backbone.eval()
        return self

    def forward(
        self,
        images: torch.Tensor,
        view_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode video frames into patch tokens.

        Args:
            images: [B, T, 3, H, W] or [B, T, 1, 3, H, W] ImageNet-normalized tensor.
            view_mask: Optional [B, T] or [B, T, 1] boolean mask (True = valid frame).

        Returns:
            tokens: [B, T, N, D] visual memory tokens (N=196 for 224x224).
            visual_mask: [B, T, N] boolean mask.
        """
        if images.ndim == 6:
            if images.shape[2] != 1:
                raise ValueError(f"Single-view Epoch17 expects V=1, got shape {tuple(images.shape)}")
            images = images.squeeze(2)
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError(f"Expected images [B, T, 3, H, W], got {tuple(images.shape)}")

        bsz, time_steps, channels, height, width = images.shape
        flat_images = images.reshape(bsz * time_steps, channels, height, width)
        backbone_out = self.backbone.forward_features(flat_images)
        patch_tokens = backbone_out["x_norm_patchtokens"]  # [B*T, N, D]
        num_tokens = patch_tokens.shape[1]

        tokens = patch_tokens.reshape(bsz, time_steps, num_tokens, self.embed_dim)
        tokens = tokens + self.view_embed.view(1, 1, 1, self.embed_dim)
        tokens = self.dropout(tokens)

        if view_mask is None:
            valid_frames = torch.ones((bsz, time_steps), dtype=torch.bool, device=images.device)
        else:
            valid_frames = view_mask.to(device=images.device, dtype=torch.bool)
            if valid_frames.ndim == 3:
                valid_frames = valid_frames.any(dim=-1)
            elif valid_frames.ndim != 2:
                raise ValueError(f"Expected view_mask [B, T] or [B, T, 1], got {tuple(view_mask.shape)}")

        frame_mask_f = valid_frames[:, :, None, None].to(dtype=tokens.dtype)
        tokens = tokens * frame_mask_f
        tokens = self.temporal_neck(tokens)
        tokens = tokens * frame_mask_f

        visual_mask = valid_frames[:, :, None].expand(bsz, time_steps, num_tokens)
        return tokens, visual_mask
