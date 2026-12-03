"""Standard self-contained window dataset, collate function, and balanced multi-source sampler."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..geometry import DEFAULT_PALMAR_MASK_PATH, NUM_MANO_VERTICES, load_surface_mask
from .transforms import IMAGENET_MEAN, IMAGENET_STD, canonicalize_hand


class StandardWindowDataset(Dataset):
    """Dataset loading pre-packed canonical 8-frame tactile windows from .npz files.

    Manifest JSON format (list of dicts or {"samples": [...]}):
        Each entry contains {"path": "relative/or/abs/window_0001.npz", "side": 1, "source": "arctic"}

    Each .npz file contains:
        - images: [T, H, W, 3] uint8 RGB (or [T, 3, H, W] float32 already normalized)
        - mano_vertices: [T, 778, 3] float32 local MANO vertices
        - hand_valid: [T] bool
        - contact_target: [T, 778] float32 in {0, 1}
        - contact_valid: [T, 778] bool
        - intensity_target (optional): [T, 778] float32 in [0, 1]
        - intensity_valid (optional): [T, 778] bool
        - view_mask (optional): [T] bool
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        source_name: str | None = None,
        palmar_mask_path: str | Path = DEFAULT_PALMAR_MASK_PATH,
        apply_palmar_mask: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.records: List[Dict[str, Any]] = payload["samples"] if isinstance(payload, dict) else list(payload)
        self.source = source_name or (self.records[0].get("source", "custom") if self.records else "custom")
        self.apply_palmar_mask = bool(apply_palmar_mask)
        self.palmar_mask = load_surface_mask("full_hand", palmar_mask_path)[1]  # [778] bool

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (self.manifest_path.parent / path).resolve()

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rec = self.records[index]
        side = int(rec.get("side", 1))
        source = str(rec.get("source", self.source))
        with np.load(self._resolve(rec["path"]), allow_pickle=False) as z:
            raw_img = z["images"]
            if raw_img.dtype == np.uint8:
                arr = raw_img.astype(np.float32) / 255.0
                imgs = torch.from_numpy(arr).permute(0, 3, 1, 2)  # [T, 3, H, W]
                mean = torch.tensor(IMAGENET_MEAN, dtype=imgs.dtype).view(1, 3, 1, 1)
                std = torch.tensor(IMAGENET_STD, dtype=imgs.dtype).view(1, 3, 1, 1)
                imgs = ((imgs - mean) / std).contiguous()
            else:
                imgs = torch.from_numpy(np.asarray(raw_img, dtype=np.float32))

            verts = torch.from_numpy(np.asarray(z["mano_vertices"], dtype=np.float32))
            hand_valid = torch.from_numpy(np.asarray(z["hand_valid"], dtype=bool))
            view_mask = (
                torch.from_numpy(np.asarray(z["view_mask"], dtype=bool))
                if "view_mask" in z.files
                else torch.ones(imgs.shape[0], dtype=torch.bool)
            )
            contact_target = torch.from_numpy(np.asarray(z["contact_target"], dtype=np.float32))
            contact_valid = torch.from_numpy(np.asarray(z["contact_valid"], dtype=bool))
            intensity_target = (
                torch.from_numpy(np.asarray(z["intensity_target"], dtype=np.float32))
                if "intensity_target" in z.files
                else torch.zeros_like(contact_target)
            )
            intensity_valid = (
                torch.from_numpy(np.asarray(z["intensity_valid"], dtype=bool))
                if "intensity_valid" in z.files
                else torch.zeros_like(contact_valid)
            )

        imgs, verts = canonicalize_hand(imgs, verts, side=side)
        if self.apply_palmar_mask:
            pm = self.palmar_mask[None, :]
            contact_valid = contact_valid & pm
            intensity_valid = intensity_valid & pm

        return {
            "images": imgs,
            "mano_vertices": verts,
            "hand_valid": hand_valid,
            "view_mask": view_mask,
            "contact_target": contact_target,
            "contact_valid": contact_valid,
            "intensity_target": intensity_target,
            "intensity_valid": intensity_valid,
            "source": source,
        }


class SyntheticWindowDataset(Dataset):
    """Deterministic synthetic dataset for CI smoke tests and installation checks."""

    def __init__(self, num_samples: int = 16, seq_len: int = 8, source: str = "synthetic", seed: int = 0) -> None:
        self.num_samples = int(num_samples)
        self.seq_len = int(seq_len)
        self.source = source
        self.seed = int(seed)
        self.palmar_mask = load_surface_mask("full_hand")[1]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(self.seed + index)
        t = self.seq_len
        images = torch.randn((t, 3, 224, 224), generator=g)
        verts = torch.randn((t, NUM_MANO_VERTICES, 3), generator=g) * 0.05
        hand_valid = torch.ones(t, dtype=torch.bool)
        view_mask = torch.ones(t, dtype=torch.bool)
        contact_target = (torch.rand((t, NUM_MANO_VERTICES), generator=g) > 0.85).float()
        contact_valid = self.palmar_mask[None, :].expand(t, -1).clone()
        intensity_target = torch.rand((t, NUM_MANO_VERTICES), generator=g) * contact_target
        intensity_valid = contact_valid.clone()
        return {
            "images": images,
            "mano_vertices": verts,
            "hand_valid": hand_valid,
            "view_mask": view_mask,
            "contact_target": contact_target,
            "contact_valid": contact_valid,
            "intensity_target": intensity_target,
            "intensity_valid": intensity_valid,
            "source": self.source,
        }


def collate_windows(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Collate canonical single-hand window dicts into a batch."""
    sources = {str(x.get("source", "custom")) for x in items}
    batch: Dict[str, Any] = {
        "source": next(iter(sources)) if len(sources) == 1 else "mixed",
    }
    tensor_keys = (
        "images",
        "mano_vertices",
        "hand_valid",
        "view_mask",
        "contact_target",
        "contact_valid",
        "intensity_target",
        "intensity_valid",
    )
    for key in tensor_keys:
        if key in items[0]:
            batch[key] = torch.stack([x[key] for x in items], dim=0)
    return batch


class MultiSourceConcatDataset(Dataset):
    """Index across multiple single-source datasets by (source_name, local_idx)."""

    def __init__(self, datasets: Mapping[str, Dataset]) -> None:
        self.datasets = dict(datasets)

    def __getitem__(self, key: tuple[str, int]) -> Dict[str, Any]:
        source, idx = key
        item = dict(self.datasets[source][idx])
        item["source"] = source
        return item

    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets.values())


class MultiSourceBalancedSampler(Sampler[List[tuple[str, int]]]):
    """DDP-aware single-source batch sampler with equal per-source loss mass (Epoch17 protocol)."""

    def __init__(
        self,
        datasets: Mapping[str, Dataset],
        *,
        batch_size: int,
        world_size: int = 1,
        rank: int = 0,
        seed: int = 42,
        source_loss_mass: Mapping[str, float] | None = None,
        intensity_sources: Sequence[str] = (),
    ) -> None:
        self.sources = list(datasets.keys())
        self.lengths = {k: len(v) for k, v in datasets.items()}
        self.batch_size = int(batch_size)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0

        global_batch = self.batch_size * self.world_size
        self.batches_per_source = {
            s: max(1, math.ceil(self.lengths[s] / global_batch)) for s in self.sources
        }
        total_batches = sum(self.batches_per_source.values())
        default_mass = 1.0 / max(len(self.sources), 1)
        self.loss_mass = {
            s: float(source_loss_mass.get(s, default_mass)) if source_loss_mass else default_mass
            for s in self.sources
        }
        self.intensity_sources = set(intensity_sources)
        self._contact_mult = {
            s: self.loss_mass[s] * total_batches / self.batches_per_source[s] for s in self.sources
        }
        n_int = max(len([s for s in self.sources if s in self.intensity_sources]), 1)
        self._intensity_mult = {
            s: (total_batches / (n_int * self.batches_per_source[s])) if s in self.intensity_sources else 0.0
            for s in self.sources
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def contact_multiplier(self, source: str) -> float:
        return self._contact_mult[source]

    def intensity_multiplier(self, source: str) -> float:
        return self._intensity_mult[source]

    def __len__(self) -> int:
        return sum(self.batches_per_source.values())

    def __iter__(self) -> Iterator[List[tuple[str, int]]]:
        rng = np.random.default_rng(self.seed + 1009 * self.epoch)
        global_batch = self.batch_size * self.world_size
        schedule: List[List[tuple[str, int]]] = []
        for source in self.sources:
            n = self.lengths[source]
            n_batches = self.batches_per_source[source]
            needed = n_batches * global_batch
            order = rng.permutation(n).tolist()
            while len(order) < needed:
                order.extend(rng.permutation(n).tolist())
            order = order[:needed]
            for b in range(n_batches):
                chunk = order[b * global_batch : (b + 1) * global_batch]
                rank_slice = chunk[self.rank :: self.world_size]
                schedule.append([(source, i) for i in rank_slice])
        rng.shuffle(schedule)
        yield from schedule
