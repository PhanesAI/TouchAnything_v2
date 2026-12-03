"""Offline unit tests for TactileContactNet, losses, transforms, and metrics (no external assets required)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from tactile_pred.data.transforms import canonicalize_hand, compute_fixed_window_roi
from tactile_pred.evaluation.metrics import TactileMetricAccumulator
from tactile_pred.geometry import ManoTemplate, NUM_MANO_VERTICES, graph_hop_buckets, load_palmar_masks
from tactile_pred.losses.joint_loss import compute_global_denominators, joint_contact_intensity_loss
from tactile_pred.models.tactile_net import TactileContactNet
from tactile_pred.models.vision_encoder import DINOv3VisionEncoder


class _DummyDINOv3Backbone(nn.Module):
    """Lightweight mock matching DINOv3 ViT-B/16 forward_features API for offline CI."""

    def __init__(self, embed_dim: int = 64, num_blocks: int = 12) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        self.blocks = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.patch_embed(x).flatten(2).transpose(1, 2)  # [N, 196, D]
        for blk in self.blocks:
            feat = feat + blk(feat)
        feat = self.norm(feat)
        return {"x_norm_clstoken": feat[:, 0], "x_norm_patchtokens": feat}


def _dummy_template() -> ManoTemplate:
    rng = np.random.default_rng(0)
    v = rng.normal(0.0, 0.05, size=(NUM_MANO_VERTICES, 3)).astype(np.float32)
    c = (v - v.mean(axis=0, keepdims=True)).astype(np.float32)
    scale = float(np.linalg.norm(c, axis=1).max())
    faces = np.stack(
        [np.arange(0, 776), np.arange(1, 777), np.arange(2, 778)],
        axis=1,
    ).astype(np.int64)
    return ManoTemplate(
        v_template=v,
        canonical_vertices=c,
        canonical_scale=scale,
        faces=faces,
        geodesic_buckets=graph_hop_buckets(faces, NUM_MANO_VERTICES),
        j_regressor=None,
    )


def _build_small_model() -> TactileContactNet:
    backbone = _DummyDINOv3Backbone(embed_dim=64, num_blocks=12)
    vision = DINOv3VisionEncoder(backbone=backbone, embed_dim=64, temporal_max_len=16, dropout=0.0)
    vision.configure_trainable_blocks((10, 11))
    return TactileContactNet(
        vision_encoder=vision,
        template=_dummy_template(),
        decoder_d_model=32,
        decoder_num_layers=2,
        decoder_num_heads=4,
        decoder_dropout=0.0,
        intensity_hidden_dim=32,
        pose_dropout_prob=0.5,
    )


def test_palmar_masks_integrity() -> None:
    masks = load_palmar_masks()
    assert masks["full_hand"].shape == (2, NUM_MANO_VERTICES)
    assert masks["full_hand"].sum(axis=1).tolist() == [404, 404]
    assert masks["finger"].sum(axis=1).tolist() == [278, 278]
    assert masks["palm"].sum(axis=1).tolist() == [126, 126]
    assert not (masks["finger"] & masks["palm"]).any()


def test_forward_and_template_mode() -> None:
    model = _build_small_model().eval()
    images = torch.randn(2, 8, 3, 224, 224)
    verts_a = torch.randn(2, 8, NUM_MANO_VERTICES, 3) * 0.05
    verts_b = torch.randn(2, 8, NUM_MANO_VERTICES, 3) * 0.05
    hand_valid = torch.ones(2, 8, dtype=torch.bool)
    hand_valid[1, 0] = False

    with torch.inference_mode():
        out_a = model(images, verts_a, hand_valid)
        assert out_a["contact_logits"].shape == (2, 8, NUM_MANO_VERTICES)
        assert out_a["raw_intensity"].shape == (2, 8, NUM_MANO_VERTICES)
        assert torch.isfinite(out_a["contact_logits"]).all()
        assert (out_a["raw_intensity"] >= 0).all() and (out_a["raw_intensity"] <= 1).all()
        assert (out_a["contact_logits"][1, 0] == 0).all()
        assert (out_a["raw_intensity"][1, 0] == 0).all()

        # In force_template mode, different input vertices must yield identical outputs (no normal leak).
        tpl_a = model(images, verts_a, hand_valid, force_template=True)
        tpl_b = model(images, verts_b, hand_valid, force_template=True)
        assert torch.allclose(tpl_a["contact_logits"], tpl_b["contact_logits"], atol=1e-6)
        assert torch.allclose(tpl_a["raw_intensity"], tpl_b["raw_intensity"], atol=1e-6)


def test_training_backward_and_frozen_dino_prefix() -> None:
    model = _build_small_model().train()
    model.decoder.enable_fast_geodesic_bias()
    before_digest = model.vision_encoder.frozen_prefix_digest((10, 11))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    images = torch.randn(2, 8, 3, 224, 224)
    verts = torch.randn(2, 8, NUM_MANO_VERTICES, 3) * 0.05
    hv = torch.ones(2, 8, dtype=torch.bool)
    pm = torch.from_numpy(load_palmar_masks()["full_hand"][1])[None, None].expand(2, 8, -1)
    batch = {
        "hand_valid": hv,
        "contact_target": (torch.rand(2, 8, NUM_MANO_VERTICES) > 0.7).float(),
        "contact_valid": pm,
        "intensity_target": torch.rand(2, 8, NUM_MANO_VERTICES),
        "intensity_valid": pm,
    }
    counts = compute_global_denominators(
        batch["contact_target"], batch["contact_valid"], batch["intensity_valid"], batch["hand_valid"]
    )
    out = model(images, verts, hv)
    losses = joint_contact_intensity_loss(out, batch, global_counts=counts)
    losses["total"].backward()
    opt.step()

    assert model.vision_encoder.frozen_prefix_digest((10, 11)) == before_digest


def test_canonicalize_and_roi_and_metrics() -> None:
    img = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
    verts = torch.tensor([[[1.0, 2.0, 3.0]]])
    fi, fv = canonicalize_hand(img, verts, side=0)
    assert torch.equal(fi, img.flip(-1))
    assert fv[0, 0, 0].item() == -1.0 and fv[0, 0, 1].item() == 2.0

    uv = np.full((8, NUM_MANO_VERTICES, 2), 0.5, dtype=np.float32)
    uv[:, 0] = [0.4, 0.4]
    uv[:, 1] = [0.6, 0.6]
    plan = compute_fixed_window_roi(uv, np.ones((8, NUM_MANO_VERTICES), bool), np.ones(8, bool), expansion=1.8)
    assert plan is not None
    origin, side = plan
    assert np.isclose(side, 0.2 * 1.8)
    assert np.allclose(origin, [0.5 - side / 2, 0.5 - side / 2])

    acc = TactileMetricAccumulator(device="cpu")
    pm = torch.from_numpy(load_palmar_masks()["full_hand"][1])[None, None]
    out = {"contact_logits": torch.full((1, 1, NUM_MANO_VERTICES), 2.0), "raw_intensity": torch.full((1, 1, NUM_MANO_VERTICES), 0.5)}
    batch = {
        "hand_valid": torch.ones(1, 1, dtype=torch.bool),
        "contact_valid": pm,
        "contact_target": torch.ones(1, 1, NUM_MANO_VERTICES),
        "intensity_valid": pm,
        "intensity_target": torch.full((1, 1, NUM_MANO_VERTICES), 0.25),
    }
    acc.update(out, batch)
    metrics = acc.compute()
    assert metrics["contact_f1"] == 1.0
    assert np.isclose(metrics["intensity_mae"], 0.25)
