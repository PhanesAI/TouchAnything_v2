"""Clean MANO 778-vertex tactile decoder with geodesic surface and temporal attention."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import ManoTemplate, NUM_MANO_VERTICES, compute_vertex_normals


def _attach_zero_grad_dependency(value: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """Keep skipped modules in the DDP autograd graph with zero gradient."""
    anchor = value.new_zeros(())
    for param in module.parameters():
        if param.requires_grad:
            anchor = anchor + param.reshape(-1)[0] * 0.0
    return value + anchor


def centered_sinusoidal_encoding(
    length: int,
    d_model: int,
    max_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute centered sinusoidal temporal encoding [1, length, d_model] matching Epoch17."""
    if length > max_len:
        raise ValueError(f"Window length {length} exceeds max_len={max_len}")
    position = torch.arange(max_len, device=device, dtype=torch.float32).unsqueeze(1)
    exponent = torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
    divisor = torch.exp(exponent * (-math.log(10000.0) / d_model))
    encoding = torch.zeros(max_len, d_model, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * divisor)
    odd_width = encoding[:, 1::2].shape[1]
    encoding[:, 1::2] = torch.cos(position * divisor[:odd_width])
    start = (max_len - length) // 2
    return encoding[start : start + length].to(dtype=dtype).unsqueeze(0)


class _FastBucketLookup(torch.autograd.Function):
    """Exact forward lookup with contention-free dense backward for 5-bucket geodesic bias."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, buckets: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(basis)
        return bias[:, buckets]

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (basis,) = ctx.saved_tensors
        return grad_output.flatten(1) @ basis.T, None, None


class GeodesicSelfAttention(nn.Module):
    """Multi-head vertex self-attention with learnable per-head MANO graph-hop bias."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_buckets: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.num_heads = int(num_heads)
        self.head_dim = d_model // num_heads
        self.dropout = float(dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)
        self.output_dropout = nn.Dropout(dropout)

        initial = torch.linspace(0.0, -0.4, num_buckets)
        self.geodesic_bias = nn.Parameter(initial.repeat(num_heads, 1))
        self.register_buffer("_bucket_basis", None, persistent=False)

    def enable_fast_backward(self, geodesic_buckets: torch.Tensor) -> None:
        """Precompute fixed one-hot basis for fast backward (numerically identical forward)."""
        num_buckets = self.geodesic_bias.shape[1]
        basis = (
            F.one_hot(geodesic_buckets.long().flatten(), num_buckets)
            .T.to(device=self.geodesic_bias.device, dtype=self.geodesic_bias.dtype)
            .contiguous()
        )
        self.register_buffer("_bucket_basis", basis, persistent=False)

    def forward(
        self,
        tokens: torch.Tensor,
        geodesic_buckets: torch.Tensor,
        sample_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, num_vertices, d_model = tokens.shape
        if sample_valid is None:
            sample_valid = torch.ones(bsz, dtype=torch.bool, device=tokens.device)
        else:
            sample_valid = sample_valid.to(device=tokens.device, dtype=torch.bool)

        result = torch.zeros_like(tokens)
        if not sample_valid.any():
            return _attach_zero_grad_dependency(result, self)

        selected = tokens[sample_valid]
        qkv = self.qkv(selected).reshape(selected.shape[0], num_vertices, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        if self._bucket_basis is None:
            attn_bias = self.geodesic_bias[:, geodesic_buckets.long()].unsqueeze(0)
        else:
            attn_bias = _FastBucketLookup.apply(self.geodesic_bias, geodesic_buckets.long(), self._bucket_basis).unsqueeze(0)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_bias.to(dtype=query.dtype),
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(selected.shape[0], num_vertices, d_model)
        result[sample_valid] = self.output_dropout(self.output(attended)).to(result.dtype)
        return result


class ManoVertexBlock(nn.Module):
    """Single decoder block: visual cross-attention -> geodesic self-attention -> temporal self-attention -> FFN."""

    def __init__(
        self,
        d_model: int = 128,
        visual_dim: int = 768,
        num_heads: int = 4,
        num_geodesic_buckets: int = 5,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.visual_query_norm = nn.LayerNorm(d_model)
        self.visual_memory_norm = nn.LayerNorm(visual_dim)
        self.visual_attention = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
            kdim=visual_dim,
            vdim=visual_dim,
        )
        self.spatial_norm = nn.LayerNorm(d_model)
        self.spatial_attention = GeodesicSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_buckets=num_geodesic_buckets,
            dropout=dropout,
        )
        self.temporal_norm = nn.LayerNorm(d_model)
        self.temporal_attention = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        hidden_dim = int(d_model * mlp_ratio)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        visual_memory: torch.Tensor,
        geodesic_buckets: torch.Tensor,
        visual_mask: torch.Tensor,
        hand_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, time_steps, num_vertices, d_model = tokens.shape
        if not hand_valid.any():
            return _attach_zero_grad_dependency(torch.zeros_like(tokens), self)

        frame_tokens = tokens.reshape(bsz * time_steps, num_vertices, d_model)
        frame_memory = visual_memory.reshape(bsz * time_steps, visual_memory.shape[2], visual_memory.shape[3])
        frame_visual_mask = visual_mask.reshape(bsz * time_steps, -1)
        frame_valid = hand_valid.reshape(-1)

        # 1. Visual cross-attention
        usable_vis = frame_valid & frame_visual_mask.any(dim=1)
        vis_update = torch.zeros_like(frame_tokens)
        if usable_vis.any():
            attended, _ = self.visual_attention(
                query=self.visual_query_norm(frame_tokens[usable_vis]),
                key=self.visual_memory_norm(frame_memory[usable_vis]),
                value=self.visual_memory_norm(frame_memory[usable_vis]),
                key_padding_mask=~frame_visual_mask[usable_vis],
                need_weights=False,
            )
            vis_update[usable_vis] = torch.nan_to_num(attended).to(vis_update.dtype)
        else:
            vis_update = _attach_zero_grad_dependency(vis_update, self.visual_attention)
            vis_update = vis_update + frame_memory.reshape(-1)[0] * 0.0

        frame_tokens = frame_tokens + self.dropout(vis_update)
        frame_tokens = frame_tokens * frame_valid[:, None, None].to(frame_tokens.dtype)

        # 2. Geodesic surface self-attention
        spatial_update = self.spatial_attention(self.spatial_norm(frame_tokens), geodesic_buckets, frame_valid)
        frame_tokens = frame_tokens + self.dropout(spatial_update)
        frame_tokens = frame_tokens * frame_valid[:, None, None].to(frame_tokens.dtype)
        tokens = frame_tokens.reshape(bsz, time_steps, num_vertices, d_model)

        # 3. Per-vertex full-window temporal self-attention
        temporal_tokens = tokens.permute(0, 2, 1, 3).reshape(bsz * num_vertices, time_steps, d_model)
        temporal_valid = hand_valid[:, None, :].expand(bsz, num_vertices, time_steps).reshape(bsz * num_vertices, time_steps)
        usable_t = temporal_valid.any(dim=1)
        temp_update = torch.zeros_like(temporal_tokens)
        if usable_t.any():
            q_norm = self.temporal_norm(temporal_tokens[usable_t])
            attended_t, _ = self.temporal_attention(
                query=q_norm,
                key=q_norm,
                value=q_norm,
                key_padding_mask=~temporal_valid[usable_t],
                need_weights=False,
            )
            temp_update[usable_t] = torch.nan_to_num(attended_t).to(temp_update.dtype)
        else:
            temp_update = _attach_zero_grad_dependency(temp_update, self.temporal_attention)

        temporal_tokens = temporal_tokens + self.dropout(temp_update)
        temporal_tokens = temporal_tokens * temporal_valid[..., None].to(temporal_tokens.dtype)
        tokens = temporal_tokens.reshape(bsz, num_vertices, time_steps, d_model).permute(0, 2, 1, 3)

        # 4. FFN
        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        tokens = tokens * hand_valid[:, :, None, None].to(tokens.dtype)
        return torch.nan_to_num(tokens)


def _geometry_mlp(d_model: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))


class ManoVertexDecoder(nn.Module):
    """Canonical right-hand 778-vertex tactile decoder."""

    def __init__(
        self,
        template: ManoTemplate,
        d_model: int = 128,
        visual_dim: int = 768,
        num_layers: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_geodesic_buckets: int = 5,
        temporal_max_len: int = 16,
    ) -> None:
        super().__init__()
        self.num_vertices = NUM_MANO_VERTICES
        self.d_model = int(d_model)
        self.visual_dim = int(visual_dim)
        self.temporal_max_len = int(temporal_max_len)
        self.hand_index = 1  # Shared canonical right-hand model

        self.register_buffer("canonical_vertices", torch.from_numpy(template.canonical_vertices.copy()), persistent=True)
        self.register_buffer("canonical_scale", torch.tensor(template.canonical_scale, dtype=torch.float32), persistent=True)
        self.register_buffer("faces", torch.from_numpy(template.faces.copy()), persistent=True)
        self.register_buffer("geodesic_buckets", torch.from_numpy(template.geodesic_buckets.copy()), persistent=False)

        self.vertex_id_embedding = nn.Embedding(self.num_vertices, d_model)
        self.handedness_embedding = nn.Embedding(2, d_model)
        self.canonical_encoder = _geometry_mlp(d_model)
        self.posed_encoder = _geometry_mlp(d_model)
        self.normal_encoder = _geometry_mlp(d_model)

        self.blocks = nn.ModuleList(
            [
                ManoVertexBlock(
                    d_model=d_model,
                    visual_dim=visual_dim,
                    num_heads=num_heads,
                    num_geodesic_buckets=num_geodesic_buckets,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.base_norm = nn.LayerNorm(d_model)
        hidden = max(d_model // 2, 1)
        self.contact_head = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def enable_fast_geodesic_bias(self) -> int:
        """Enable fast one-hot backward for geodesic bias on the current device."""
        for block in self.blocks:
            block.spatial_attention.enable_fast_backward(self.geodesic_buckets)
        return len(self.blocks)

    def forward(
        self,
        posed_vertices: torch.Tensor,
        visual_memory: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        hand_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode vertex tokens and contact logits for canonical right-hand sequences.

        Args:
            posed_vertices: [B, T, 778, 3] local MANO vertices.
            visual_memory: [B, T, N, 768] visual tokens.
            visual_mask: [B, T, N] bool mask.
            hand_valid: [B, T] bool mask.
        """
        bsz, time_steps, num_verts, coords = posed_vertices.shape
        if num_verts != self.num_vertices or coords != 3:
            raise ValueError(f"Expected posed_vertices [B, T, 778, 3], got {tuple(posed_vertices.shape)}")
        device = posed_vertices.device
        dtype = posed_vertices.dtype

        if visual_mask is None:
            visual_mask = torch.ones(visual_memory.shape[:3], dtype=torch.bool, device=device)
        else:
            visual_mask = visual_mask.to(device=device, dtype=torch.bool)
        if hand_valid is None:
            hand_valid = torch.ones((bsz, time_steps), dtype=torch.bool, device=device)
        else:
            hand_valid = hand_valid.to(device=device, dtype=torch.bool)

        clean_vertices = torch.nan_to_num(posed_vertices)
        posed_local = (clean_vertices - clean_vertices.mean(dim=2, keepdim=True)) / self.canonical_scale.to(device=device, dtype=dtype)
        # Always compute normals directly from the post-dropout geometry to prevent any normal leak.
        posed_normals = compute_vertex_normals(clean_vertices, self.faces)

        vertex_ids = torch.arange(self.num_vertices, device=device)
        canonical_norm = self.canonical_vertices.to(device=device, dtype=dtype) / self.canonical_scale.to(device=device, dtype=dtype)
        side = torch.tensor(self.hand_index, device=device)

        tokens = self.vertex_id_embedding(vertex_ids)[None, None]
        tokens = tokens + self.canonical_encoder(canonical_norm)[None, None]
        tokens = tokens + self.posed_encoder(posed_local)
        tokens = tokens + self.normal_encoder(posed_normals)
        tokens = tokens + self.handedness_embedding(side).reshape(1, 1, 1, -1)
        tokens = tokens + centered_sinusoidal_encoding(time_steps, self.d_model, self.temporal_max_len, device, dtype)[:, :, None]
        tokens = tokens.expand(bsz, -1, -1, -1)
        tokens = tokens * hand_valid[:, :, None, None].to(tokens.dtype)

        clean_visual = torch.nan_to_num(visual_memory)
        for block in self.blocks:
            tokens = block(tokens, clean_visual, self.geodesic_buckets, visual_mask, hand_valid)

        vertex_tokens = torch.nan_to_num(self.base_norm(tokens) * hand_valid[:, :, None, None].to(tokens.dtype))
        contact_logits = self.contact_head(vertex_tokens).squeeze(-1) * hand_valid[:, :, None].to(vertex_tokens.dtype)
        contact_probs = torch.sigmoid(contact_logits) * hand_valid[:, :, None].to(contact_logits.dtype)
        return {
            "vertex_tokens": vertex_tokens,
            "contact_logits": contact_logits,
            "contact_probs": contact_probs,
            "hand_valid": hand_valid,
        }
