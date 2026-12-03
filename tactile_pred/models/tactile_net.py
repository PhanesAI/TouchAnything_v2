"""Top-level TactileContactNet combining DINOv3 vision encoder, MANO decoder, and relative intensity head."""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..geometry import ManoTemplate
from .mano_decoder import ManoVertexDecoder
from .vision_encoder import DINOv3VisionEncoder


class NormalizedIntensityHead(nn.Module):
    """Predict unitless relative tactile intensity in [0, 1] per MANO vertex."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.regressor = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, vertex_tokens: torch.Tensor, hand_valid: torch.Tensor) -> torch.Tensor:
        """Args: vertex_tokens [B, T, 778, D], hand_valid [B, T] -> raw_intensity [B, T, 778] in [0, 1]."""
        valid = hand_valid.bool()[..., None].expand(vertex_tokens.shape[:-1])
        clean_tokens = torch.where(valid[..., None], vertex_tokens, 0.0)
        logits = self.regressor(clean_tokens).squeeze(-1)
        return torch.where(valid, logits.sigmoid(), 0.0)


class TactileContactNet(nn.Module):
    """Clean Epoch17 architecture for single-hand canonicalized 8-frame tactile prediction.

    Left hands are horizontally mirrored in image space and X-mirrored in local MANO
    space before calling this model, sharing all parameters across hands.
    """

    def __init__(
        self,
        vision_encoder: DINOv3VisionEncoder,
        template: ManoTemplate,
        *,
        decoder_d_model: int = 128,
        decoder_num_layers: int = 2,
        decoder_num_heads: int = 4,
        decoder_mlp_ratio: float = 4.0,
        decoder_dropout: float = 0.1,
        intensity_hidden_dim: int = 128,
        temporal_max_len: int = 16,
        pose_dropout_prob: float = 0.5,
        dropout_seed: int = 31042,
    ) -> None:
        super().__init__()
        self.vision_encoder = vision_encoder
        self.decoder = ManoVertexDecoder(
            template=template,
            d_model=decoder_d_model,
            visual_dim=vision_encoder.embed_dim,
            num_layers=decoder_num_layers,
            num_heads=decoder_num_heads,
            mlp_ratio=decoder_mlp_ratio,
            dropout=decoder_dropout,
            temporal_max_len=temporal_max_len,
        )
        self.intensity_head = NormalizedIntensityHead(
            input_dim=decoder_d_model,
            hidden_dim=intensity_hidden_dim,
        )
        self.pose_dropout_prob = float(pose_dropout_prob)
        self.dropout_seed = int(dropout_seed) + int(os.environ.get("RANK", "0"))
        self._drop_generator: Optional[torch.Generator] = None
        self.last_pose_drop_mask: Optional[torch.Tensor] = None

    def _apply_pose_dropout(
        self,
        mano_vertices: torch.Tensor,
        *,
        force_template: bool = False,
        force_keep_pose: bool = False,
    ) -> torch.Tensor:
        bsz = mano_vertices.shape[0]
        if force_template:
            drop_mask = torch.ones(bsz, dtype=torch.bool, device=mano_vertices.device)
        elif self.training and not force_keep_pose and self.pose_dropout_prob > 0.0:
            if self._drop_generator is None or self._drop_generator.device != mano_vertices.device:
                self._drop_generator = torch.Generator(device=mano_vertices.device).manual_seed(self.dropout_seed)
            drop_mask = torch.rand(bsz, device=mano_vertices.device, generator=self._drop_generator) < self.pose_dropout_prob
        else:
            drop_mask = torch.zeros(bsz, dtype=torch.bool, device=mano_vertices.device)

        self.last_pose_drop_mask = drop_mask.detach()
        if not drop_mask.any():
            return mano_vertices
        template = self.decoder.canonical_vertices.to(device=mano_vertices.device, dtype=mano_vertices.dtype)
        return torch.where(drop_mask[:, None, None, None], template[None, None], mano_vertices)

    def forward(
        self,
        images: torch.Tensor,
        mano_vertices: torch.Tensor,
        hand_valid: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        *,
        force_template: bool = False,
        force_keep_pose: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for canonical right-hand sequences.

        Args:
            images: [B, T, 3, H, W] (or [B, T, 1, 3, H, W]) ImageNet-normalized RGB crops.
            mano_vertices: [B, T, 778, 3] local MANO vertices.
            hand_valid: Optional [B, T] boolean mask (True = valid hand pose).
            view_mask: Optional [B, T] or [B, T, 1] boolean mask (True = valid RGB frame).
            force_template: Replace dynamic vertices with the neutral MANO template (pose-free mode).
            force_keep_pose: Disable stochastic pose dropout during training.

        Returns:
            Dictionary containing:
                - contact_logits: [B, T, 778]
                - contact_probs: [B, T, 778] in [0, 1]
                - raw_intensity: [B, T, 778] in [0, 1] (unitless relative intensity, NOT kPa)
                - gated_intensity: [B, T, 778] = raw_intensity * contact_probs
                - vertex_tokens: [B, T, 778, 128]
                - hand_valid: [B, T]
        """
        if hand_valid is None:
            hand_valid = torch.ones(mano_vertices.shape[:2], dtype=torch.bool, device=mano_vertices.device)
        else:
            hand_valid = hand_valid.to(device=mano_vertices.device, dtype=torch.bool)

        geometry = self._apply_pose_dropout(
            mano_vertices,
            force_template=force_template,
            force_keep_pose=force_keep_pose,
        )
        visual_memory, visual_mask = self.vision_encoder(images, view_mask=view_mask)
        decoded = self.decoder(
            posed_vertices=geometry,
            visual_memory=visual_memory,
            visual_mask=visual_mask,
            hand_valid=hand_valid,
        )
        raw_intensity = self.intensity_head(decoded["vertex_tokens"], hand_valid)
        gated_intensity = raw_intensity * decoded["contact_probs"]
        return {
            "contact_logits": decoded["contact_logits"],
            "contact_probs": decoded["contact_probs"],
            "raw_intensity": raw_intensity,
            "gated_intensity": gated_intensity,
            "vertex_tokens": decoded["vertex_tokens"],
            "hand_valid": hand_valid,
        }
