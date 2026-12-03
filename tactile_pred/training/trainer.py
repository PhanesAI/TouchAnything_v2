"""Clean single-GPU and DDP trainer for TactileContactNet (Epoch17 protocol)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from ..data.window_dataset import MultiSourceBalancedSampler, MultiSourceConcatDataset, collate_windows
from ..evaluation.metrics import evaluate_dataloader
from ..losses.joint_loss import compute_global_denominators, joint_contact_intensity_loss
from ..models.checkpoint import save_clean_checkpoint
from ..models.tactile_net import TactileContactNet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(
    model: TactileContactNet,
    *,
    learning_rate: float = 3e-5,
    weight_decay: float = 0.05,
) -> tuple[torch.optim.AdamW, Dict[str, list[torch.nn.Parameter]]]:
    """Group trainable parameters into vision (tail-2), shared decoder, contact head, and intensity head."""
    groups: Dict[str, list[torch.nn.Parameter]] = {
        "vision": [],
        "shared": [],
        "contact": [],
        "intensity": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("intensity_head."):
            groups["intensity"].append(param)
        elif name.startswith("vision_encoder.backbone."):
            groups["vision"].append(param)
        elif name.startswith("decoder.contact_head."):
            groups["contact"].append(param)
        else:
            groups["shared"].append(param)

    param_groups = [
        {"name": name, "params": params, "lr": float(learning_rate)}
        for name, params in groups.items()
        if params
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))
    return optimizer, groups


class TactileTrainer:
    """Clean FP32 trainer supporting single-GPU and torchrun DDP with DINO tail-2 freeze auditing."""

    def __init__(
        self,
        model: TactileContactNet,
        train_datasets: Mapping[str, Dataset],
        val_datasets: Mapping[str, Dataset] | None = None,
        *,
        output_dir: str | Path,
        device: str | torch.device = "cuda",
        epochs: int = 3,
        batch_size_per_gpu: int = 16,
        num_workers: int = 4,
        learning_rate: float = 3e-5,
        weight_decay: float = 0.05,
        grad_clip_norm: float = 1.0,
        contact_pos_weight: float = 5.0,
        intensity_smooth_l1_beta: float = 0.1,
        intensity_weight: float = 1.0,
        intensity_sources: Sequence[str] = (),
        source_loss_mass: Mapping[str, float] | None = None,
        dino_trainable_blocks: Sequence[int] = (10, 11),
        fast_geodesic_bias: bool = True,
        allow_tf32: bool = False,
        seed: int = 42,
        start_epoch: int = 0,
        start_global_step: int = 0,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.device = torch.device(device)
        self.epochs = int(epochs)
        self.batch_size_per_gpu = int(batch_size_per_gpu)
        self.num_workers = int(num_workers)
        self.grad_clip_norm = float(grad_clip_norm)
        self.contact_pos_weight = float(contact_pos_weight)
        self.intensity_smooth_l1_beta = float(intensity_smooth_l1_beta)
        self.intensity_weight = float(intensity_weight)
        self.dino_trainable_blocks = tuple(int(i) for i in dino_trainable_blocks)
        self.start_epoch = int(start_epoch)
        self.global_step = int(start_global_step)

        self.is_ddp = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_ddp else 0
        self.world_size = dist.get_world_size() if self.is_ddp else 1

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(allow_tf32)

        seed_everything(seed + self.rank)
        if self.rank == 0:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.raw_model = model.to(self.device)
        self.raw_model.vision_encoder.configure_trainable_blocks(self.dino_trainable_blocks)
        self.frozen_dino_digest = self.raw_model.vision_encoder.frozen_prefix_digest(self.dino_trainable_blocks)
        if fast_geodesic_bias:
            self.raw_model.decoder.enable_fast_geodesic_bias()

        self.optimizer, self.param_groups = build_optimizer(
            self.raw_model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        if self.is_ddp:
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            self.model: torch.nn.Module = DDP(
                self.raw_model,
                device_ids=device_ids,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
        else:
            self.model = self.raw_model

        self.train_datasets = dict(train_datasets)
        self.val_datasets = dict(val_datasets or {})
        self.sampler = MultiSourceBalancedSampler(
            self.train_datasets,
            batch_size=self.batch_size_per_gpu,
            world_size=self.world_size,
            rank=self.rank,
            seed=seed,
            source_loss_mass=source_loss_mass,
            intensity_sources=intensity_sources,
        )
        self.train_loader = DataLoader(
            MultiSourceConcatDataset(self.train_datasets),
            batch_sampler=self.sampler,
            collate_fn=collate_windows,
            num_workers=self.num_workers,
            pin_memory=(self.device.type == "cuda"),
        )

    def _sync_denominators(self, batch: Mapping[str, torch.Tensor]) -> list[int]:
        counts = compute_global_denominators(
            batch["contact_target"],
            batch["contact_valid"],
            batch["intensity_valid"],
            batch["hand_valid"],
        )
        tensor = torch.tensor(counts, dtype=torch.int64, device=self.device)
        if self.is_ddp:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor.tolist()

    def _save_resume_checkpoint(self, path: Path, epoch: int, metrics: Mapping[str, Any]) -> None:
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in self.raw_model.state_dict().items()},
                "optimizer": self.optimizer.state_dict(),
                "epoch": epoch,
                "global_step": self.global_step,
                "metrics": dict(metrics),
            },
            tmp,
        )
        tmp.replace(path)

    def fit(self, *, max_steps_per_epoch: int | None = None) -> Dict[str, Any]:
        """Run training + validation epochs, saving best clean safetensors + latest resume checkpoint."""
        best_f1 = -1.0
        history: list[Dict[str, Any]] = []

        for epoch in range(self.start_epoch + 1, self.start_epoch + self.epochs + 1):
            self.sampler.set_epoch(epoch)
            self.model.train()
            t0 = time.monotonic()
            running_loss = 0.0
            steps = 0

            for step_idx, batch in enumerate(self.train_loader, start=1):
                if max_steps_per_epoch is not None and step_idx > max_steps_per_epoch:
                    break
                source = batch["source"]
                counts = self._sync_denominators(batch)
                self.optimizer.zero_grad(set_to_none=True)

                out = self.model(
                    images=batch["images"].to(self.device, non_blocking=True),
                    mano_vertices=batch["mano_vertices"].to(self.device, non_blocking=True),
                    hand_valid=batch["hand_valid"].to(self.device, non_blocking=True),
                    view_mask=batch["view_mask"].to(self.device, non_blocking=True),
                )
                losses = joint_contact_intensity_loss(
                    out,
                    batch,
                    pos_weight=self.contact_pos_weight,
                    smooth_l1_beta=self.intensity_smooth_l1_beta,
                    global_counts=counts,
                )
                c_mult = self.sampler.contact_multiplier(source)
                i_mult = self.sampler.intensity_multiplier(source) * self.intensity_weight
                total_loss = c_mult * losses["contact"] + i_mult * losses["intensity"]
                if not torch.isfinite(total_loss):
                    raise FloatingPointError(f"Non-finite loss on source={source} at step={self.global_step}")

                # Undo DDP gradient averaging because global vertex denominators already sum across ranks.
                (total_loss * self.world_size).backward()
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.grad_clip_norm)
                self.optimizer.step()

                self.global_step += 1
                running_loss += float(total_loss.detach().cpu().item())
                steps += 1

            # Verify frozen DINOv3 prefix remained bit-exact.
            current_digest = self.raw_model.vision_encoder.frozen_prefix_digest(self.dino_trainable_blocks)
            if current_digest != self.frozen_dino_digest:
                raise RuntimeError("Frozen DINOv3 prefix weights unexpectedly modified during training!")

            val_metrics: Dict[str, Any] = {}
            macro_f1 = 0.0
            if self.val_datasets:
                f1_list = []
                for src, ds in self.val_datasets.items():
                    loader = DataLoader(ds, batch_size=self.batch_size_per_gpu, shuffle=False, collate_fn=collate_windows)
                    res = evaluate_dataloader(self.raw_model, loader, device=self.device)
                    val_metrics[src] = res
                    f1_list.append(res["contact_f1"])
                macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0

            record = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train_loss": running_loss / max(steps, 1),
                "val_macro_f1": macro_f1,
                "val_sources": val_metrics,
                "epoch_seconds": time.monotonic() - t0,
            }
            history.append(record)

            if self.rank == 0:
                print(
                    f"[Epoch {epoch}] step={self.global_step} train_loss={record['train_loss']:.4f} "
                    f"val_macro_f1={macro_f1:.4f} ({record['epoch_seconds']:.1f}s)",
                    flush=True,
                )
                with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                self._save_resume_checkpoint(self.output_dir / "last_resume.pt", epoch, record)
                if not self.val_datasets or macro_f1 >= best_f1:
                    best_f1 = macro_f1
                    save_clean_checkpoint(
                        self.raw_model,
                        self.output_dir / "best_weights.safetensors",
                        metadata={"epoch": epoch, "global_step": self.global_step, "val_macro_f1": macro_f1},
                    )

        return {"best_val_macro_f1": best_f1, "history": history}
