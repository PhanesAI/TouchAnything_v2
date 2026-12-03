"""MANO mesh geometry, palmar surface masks, vertex normals, and geodesic hop buckets."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .config import REPO_ROOT

NUM_MANO_VERTICES = 778
DEFAULT_PALMAR_MASK_PATH = REPO_ROOT / "assets" / "masks" / "palmar404_masks.npz"

# Standard MANO 16-joint regressor + 5 fingertip vertex IDs -> 21-joint ordering.
MANO_TIP_VERTEX_IDS = np.asarray([745, 317, 445, 556, 673], dtype=np.int64)


@dataclass(frozen=True)
class ManoTemplate:
    """Neutral right-hand MANO mesh template loaded from user-supplied MANO assets."""

    v_template: np.ndarray          # (778, 3) float32, original MANO template
    canonical_vertices: np.ndarray  # (778, 3) float32, mean-centered
    canonical_scale: float          # max L2 norm of canonical_vertices
    faces: np.ndarray               # (1538, 3) int64
    geodesic_buckets: np.ndarray    # (778, 778) uint8 in {0, 1, 2, 3, 4}
    j_regressor: np.ndarray | None  # (16, 778) float32 if present


def graph_hop_buckets(faces: np.ndarray, num_vertices: int = NUM_MANO_VERTICES) -> np.ndarray:
    """Compute MANO surface hop buckets: 0=self, 1=1-hop, 2=2-hop, 3=3..5-hop, 4=>5-hop."""
    adjacency = [set() for _ in range(num_vertices)]
    for a, b, c in faces.tolist():
        adjacency[a].update((b, c))
        adjacency[b].update((a, c))
        adjacency[c].update((a, b))

    buckets = np.full((num_vertices, num_vertices), 4, dtype=np.uint8)
    np.fill_diagonal(buckets, 0)
    for source in range(num_vertices):
        visited = {source}
        frontier = {source}
        for depth in range(1, 6):
            next_frontier: set[int] = set()
            for vertex in frontier:
                next_frontier.update(adjacency[vertex])
            next_frontier.difference_update(visited)
            if not next_frontier:
                break
            bucket = depth if depth <= 2 else 3
            buckets[source, list(next_frontier)] = bucket
            visited.update(next_frontier)
            frontier = next_frontier
    return buckets


@lru_cache(maxsize=4)
def load_mano_template(mano_lbs_path: str | Path) -> ManoTemplate:
    """Load MANO right-hand template from a user-supplied MANO_RIGHT_lbs.npz file."""
    path = Path(mano_lbs_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"MANO asset file not found: {path}. "
            "See docs/ASSETS.md to download MANO_RIGHT.pkl and run scripts/prepare_mano.py."
        )
    with np.load(path, allow_pickle=False) as z:
        v_template = np.asarray(z["v_template"], dtype=np.float32)
        faces = np.asarray(z["faces"], dtype=np.int64)
        j_regressor = np.asarray(z["J_regressor"], dtype=np.float32) if "J_regressor" in z.files else None

    if v_template.shape != (NUM_MANO_VERTICES, 3):
        raise ValueError(f"Expected v_template shape (778, 3), got {v_template.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected triangular faces [F, 3], got {faces.shape}")

    canonical = (v_template - v_template.mean(axis=0, keepdims=True)).astype(np.float32)
    scale = float(np.linalg.norm(canonical, axis=1).max())
    if scale <= np.finfo(np.float32).eps:
        raise ValueError(f"Degenerate MANO template vertices in {path}")
    buckets = graph_hop_buckets(faces, NUM_MANO_VERTICES)
    return ManoTemplate(
        v_template=v_template,
        canonical_vertices=canonical,
        canonical_scale=scale,
        faces=faces,
        geodesic_buckets=buckets,
        j_regressor=j_regressor,
    )


def compute_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Compute area-weighted, L2-normalized vertex normals for [..., V, 3] meshes."""
    if vertices.ndim < 2 or vertices.shape[-1] != 3:
        raise ValueError(f"vertices must have shape [..., V, 3], got {tuple(vertices.shape)}")
    faces = faces.to(device=vertices.device, dtype=torch.long)
    triangles = vertices[..., faces, :]
    face_normals = torch.cross(
        triangles[..., 1, :] - triangles[..., 0, :],
        triangles[..., 2, :] - triangles[..., 0, :],
        dim=-1,
    )
    normals = torch.zeros_like(vertices)
    vertex_dim = vertices.ndim - 2
    for corner in range(3):
        normals.index_add_(vertex_dim, faces[:, corner], face_normals)
    return F.normalize(normals, dim=-1, eps=1e-6)


@lru_cache(maxsize=8)
def load_palmar_masks(path: str | Path = DEFAULT_PALMAR_MASK_PATH) -> Dict[str, np.ndarray]:
    """Load pure boolean palmar404 / finger278 / palm126 vertex masks (left & right)."""
    mask_path = Path(path).expanduser().resolve()
    if not mask_path.is_file():
        raise FileNotFoundError(f"Palmar mask asset not found: {mask_path}")
    with np.load(mask_path, allow_pickle=False) as z:
        palmar = np.asarray(z["palmar_mask"], dtype=bool)
        finger = np.asarray(z["finger_mask"], dtype=bool)
        palm = np.asarray(z["palm_mask"], dtype=bool)
        dorsal = np.asarray(z["dorsal_mask"], dtype=bool)
        wrist = np.asarray(z["wrist_rim_mask"], dtype=bool)
    if palmar.shape != (2, NUM_MANO_VERTICES):
        raise ValueError(f"Unexpected palmar_mask shape: {palmar.shape}")
    if not np.array_equal(finger | palm, palmar) or (finger & palm).any():
        raise ValueError("finger_mask and palm_mask must form a disjoint partition of palmar_mask")
    if palmar.sum(axis=1).tolist() != [404, 404]:
        raise ValueError(f"Expected 404 palmar vertices per hand, got {palmar.sum(axis=1).tolist()}")
    return {
        "full_hand": palmar,
        "palmar": palmar,
        "finger": finger,
        "palm": palm,
        "dorsal": dorsal,
        "wrist_rim": wrist,
    }


def load_surface_mask(region: str = "full_hand", path: str | Path = DEFAULT_PALMAR_MASK_PATH) -> torch.Tensor:
    """Return boolean surface mask tensor of shape [2, 778] for 'full_hand', 'finger', or 'palm'."""
    masks = load_palmar_masks(path)
    if region not in masks:
        raise ValueError(f"Unknown region {region!r}; expected one of 'full_hand', 'finger', 'palm'")
    return torch.from_numpy(masks[region].copy())
