#!/usr/bin/env python3
"""Convert official user-downloaded MANO_RIGHT.pkl into dependency-free MANO_RIGHT_lbs.npz.

Official MANO pickle files contain chumpy array wrappers; this script extracts plain NumPy
float32/int64 arrays via a safe custom Unpickler without requiring chumpy installed.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np


class _ChumpyPlaceholder:
    """Minimal holder for pickled chumpy objects (e.g. chumpy.ch.Ch, chumpy.reordering.Select)."""

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)

    def to_numpy(self) -> np.ndarray:
        for attr in ("x", "a", "_x", "r"):
            if hasattr(self, attr):
                val = getattr(self, attr)
                if isinstance(val, _ChumpyPlaceholder):
                    return val.to_numpy()
                return np.asarray(val)
        raise ValueError(f"Unsupported chumpy object attributes: {list(self.__dict__.keys())}")


class _ChumpySafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "chumpy" or module.startswith("chumpy."):
            return _ChumpyPlaceholder
        return super().find_class(module, name)


def _as_ndarray(val: Any) -> np.ndarray:
    if isinstance(val, _ChumpyPlaceholder):
        return val.to_numpy()
    if hasattr(val, "r"):
        return np.asarray(val.r)
    if hasattr(val, "toarray"):
        return np.asarray(val.toarray())
    return np.asarray(val)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mano-pkl", type=Path, required=True, help="Path to official MANO_RIGHT.pkl")
    ap.add_argument("--output", type=Path, default=Path("assets/mano/MANO_RIGHT_lbs.npz"))
    args = ap.parse_args()

    with args.mano_pkl.expanduser().resolve().open("rb") as handle:
        data = _ChumpySafeUnpickler(handle, encoding="latin1").load()

    v_template = _as_ndarray(data["v_template"]).astype(np.float32)
    faces = _as_ndarray(data["f"]).astype(np.int64)
    j_regressor = _as_ndarray(data["J_regressor"]).astype(np.float32)
    shapedirs = _as_ndarray(data["shapedirs"]).astype(np.float32)
    posedirs = _as_ndarray(data["posedirs"]).astype(np.float32)
    lbs_weights = _as_ndarray(data["weights"]).astype(np.float32)
    parents = _as_ndarray(data["kintree_table"][0]).astype(np.int64)
    pose_mean = _as_ndarray(data["hands_mean"]).astype(np.float32)

    assert v_template.shape == (778, 3), f"Unexpected v_template shape: {v_template.shape}"
    assert faces.shape[1] == 3, f"Unexpected faces shape: {faces.shape}"
    assert j_regressor.shape == (16, 778), f"Unexpected J_regressor shape: {j_regressor.shape}"

    out = args.output.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        v_template=v_template,
        faces=faces,
        J_regressor=j_regressor,
        shapedirs=shapedirs,
        posedirs=posedirs,
        lbs_weights=lbs_weights,
        parents=parents,
        pose_mean=pose_mean,
    )
    print(f"Saved clean MANO template archive to {out} (v_template={v_template.shape}, faces={faces.shape})")


if __name__ == "__main__":
    main()
