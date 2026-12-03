"""Checkpoint loading and clean safetensors/PyTorch weight export for TouchAnything v2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from ..config import REPO_ROOT, load_yaml
from ..geometry import load_mano_template
from .tactile_net import TactileContactNet
from .vision_encoder import DINOv3VisionEncoder, load_dinov3_vitb16

MANO_TEMPLATE_BUFFER_KEYS = (
    "decoder.canonical_vertices",
    "decoder.canonical_scale",
    "decoder.faces",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model_from_config(
    model_config: Mapping[str, Any] | str | Path = REPO_ROOT / "configs" / "model_epoch17.yaml",
    *,
    mano_right_lbs: str | Path,
    dinov3_repo: str | Path,
    dinov3_weights: str | Path | None = None,
    seed: int = 42,
) -> TactileContactNet:
    """Construct a TactileContactNet from YAML config and user-supplied MANO/DINOv3 paths."""
    cfg = load_yaml(model_config) if isinstance(model_config, (str, Path)) else dict(model_config)
    mcfg = cfg.get("model", cfg)
    vcfg = mcfg["vision"]
    dcfg = mcfg["decoder"]
    icfg = mcfg.get("intensity_head", {})

    template = load_mano_template(mano_right_lbs)
    backbone = load_dinov3_vitb16(dinov3_repo=dinov3_repo, weights_path=dinov3_weights)
    vision_encoder = DINOv3VisionEncoder(
        backbone=backbone,
        embed_dim=int(vcfg.get("embed_dim", 768)),
        temporal_max_len=int(vcfg.get("temporal_max_len", 16)),
        dropout=float(vcfg.get("dropout", 0.1)),
        backbone_eval_mode=bool(vcfg.get("backbone_eval_mode", True)),
    )
    vision_encoder.configure_trainable_blocks(vcfg.get("trainable_blocks", (10, 11)))

    return TactileContactNet(
        vision_encoder=vision_encoder,
        template=template,
        decoder_d_model=int(dcfg.get("d_model", 128)),
        decoder_num_layers=int(dcfg.get("num_layers", 2)),
        decoder_num_heads=int(dcfg.get("num_heads", 4)),
        decoder_mlp_ratio=float(dcfg.get("mlp_ratio", 4.0)),
        decoder_dropout=float(dcfg.get("dropout", 0.1)),
        intensity_hidden_dim=int(icfg.get("hidden_dim", 128)),
        temporal_max_len=int(dcfg.get("temporal_max_len", 16)),
        pose_dropout_prob=float(mcfg.get("pose_dropout_prob", 0.5)),
        dropout_seed=int(seed) + 31000,
    )


def load_state_dict_file(checkpoint_path: str | Path) -> tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load a .safetensors or .pt checkpoint file along with optional sidecar metadata."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    meta: Dict[str, Any] = {"checkpoint_path": str(path)}
    if path.suffix == ".safetensors":
        sd = load_safetensors(str(path), device="cpu")
        meta_path = path.with_suffix(".metadata.json")
        if meta_path.is_file():
            meta.update(json.loads(meta_path.read_text(encoding="utf-8")))
        return sd, meta

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        sd = payload["model"]
        for k in ("epoch", "global_step", "metrics", "metadata", "config"):
            if k in payload:
                meta[k] = payload[k]
    elif isinstance(payload, dict):
        sd = payload
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")
    return sd, meta


def load_model(
    checkpoint_path: str | Path | None,
    *,
    mano_right_lbs: str | Path,
    dinov3_repo: str | Path,
    dinov3_weights: str | Path | None = None,
    model_config: Mapping[str, Any] | str | Path = REPO_ROOT / "configs" / "model_epoch17.yaml",
    device: str | torch.device = "cpu",
    training: bool = False,
) -> tuple[TactileContactNet, Dict[str, Any]]:
    """Build TactileContactNet and strictly load checkpoint weights."""
    backbone_weights = dinov3_weights if checkpoint_path is None else None
    model = build_model_from_config(
        model_config=model_config,
        mano_right_lbs=mano_right_lbs,
        dinov3_repo=dinov3_repo,
        dinov3_weights=backbone_weights,
    )
    meta: Dict[str, Any] = {}
    if checkpoint_path is not None:
        sd, meta = load_state_dict_file(checkpoint_path)
        sd = dict(sd)
        # Populate MANO template buffers from the user's MANO_RIGHT_lbs.npz when omitted from weights.
        for buf_key in MANO_TEMPLATE_BUFFER_KEYS:
            if buf_key not in sd:
                sd[buf_key] = model.state_dict()[buf_key].detach().cpu().clone()
        model.load_state_dict(sd, strict=True)

    model.to(device)
    if training:
        model.train()
    else:
        model.requires_grad_(False).eval()
    return model, meta


def save_clean_checkpoint(
    model: TactileContactNet,
    output_path: str | Path,
    metadata: Mapping[str, Any] | None = None,
    *,
    exclude_mano_buffers: bool = True,
) -> Path:
    """Save clean weights-only checkpoint (.safetensors or .pt) plus optional metadata JSON."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if exclude_mano_buffers:
        for buf_key in MANO_TEMPLATE_BUFFER_KEYS:
            sd.pop(buf_key, None)

    if out.suffix == ".safetensors":
        save_safetensors(sd, str(out))
    else:
        torch.save({"model": sd, "metadata": dict(metadata or {})}, out)

    if metadata is not None:
        meta_doc = dict(metadata)
        meta_doc["sha256"] = sha256_file(out)
        meta_doc["num_tensors"] = len(sd)
        meta_doc["num_parameters"] = int(sum(v.numel() for v in sd.values()))
        out.with_suffix(".metadata.json").write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")
    return out
