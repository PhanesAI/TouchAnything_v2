# Datasets & Window Format Specification

## 1. Benchmark Datasets Used by Epoch17

### Training Sources (8 sources, equal contact loss mass `1/8` each)
| Source | Contact Supervision | Relative Intensity (`[0, 1]`) | Notes |
| :--- | :---: | :---: | :--- |
| ARCTIC | Yes | No | Bimanual articulated object manipulation |
| DexYCB | Yes | No | Tabletop grasp sequences |
| HOT3D | Yes | No | Egocentric multi-object interactions |
| HRDexDB | Yes | No | High-resolution dexterous manipulation |
| OpenTouch | Yes | Yes (1/4 mass) | Tactile sensor glove, TRAIN-only P99 normalized |
| PressureVisionDB (PVDB) | Yes | Yes (1/4 mass) | Vision-based tactile pressure, TRAIN-only P99 normalized |
| TouchScale | Yes | Yes (1/4 mass) | Tactile glove, TRAIN-only P99 normalized |
| EgoTouch | Yes | Yes (1/4 mass) | Egocentric tactile glove, TRAIN-only P99 normalized |

### Unseen Out-of-Distribution (OOD) Benchmarks (Held Out from Training)
- **H2O**
- **OakInk2**

### Supervision Policy
- **Surface scope**: `palmar404` (`278` finger + `126` palm vertices; dorsal and wrist rim excluded).
- **Missing supervision**: Always masked out via `contact_valid` / `intensity_valid`; never filled with zeros.
- **Intensity scale**: Per-source TRAIN-only 99th percentile (including valid zeros), clipped to `[0, 1]`. Contact-only datasets never supervise the intensity head.

---

## 2. Standardized Window Manifest Format

`scripts/train.py` and `scripts/evaluate.py` read standardized JSON manifests pointing to 8-frame `.npz` window files so any dataset (or custom recording) can plug in cleanly without hardcoded server paths.

### Manifest JSON (`my_split.json`)

```json
{
  "samples": [
    { "path": "windows/seq001_w0000.npz", "side": 1, "source": "arctic" },
    { "path": "windows/seq001_w0001.npz", "side": 0, "source": "arctic" }
  ]
}
```
- `side`: `0` for left hand (automatically mirrored to canonical right-hand space by `StandardWindowDataset`), `1` for right hand.
- `path`: relative to the manifest directory or absolute.

### Per-Window `.npz` Keys

| Key | Shape | Dtype | Required | Description |
| :--- | :--- | :--- | :---: | :--- |
| `images` | `[8, 224, 224, 3]` (uint8 RGB) or `[8, 3, 224, 224]` (float32 ImageNet-norm) | `uint8` / `float32` | Yes | Fixed per-hand window-union ROI (`×1.8`) crops |
| `mano_vertices` | `[8, 778, 3]` | `float32` | Yes | Local MANO vertices (left-hand X-mirrored if `side=0` before canonicalization) |
| `hand_valid` | `[8]` | `bool` | Yes | Frame-level hand geometry availability |
| `contact_target` | `[8, 778]` | `float32` | Yes | Binary contact targets in `{0.0, 1.0}` |
| `contact_valid` | `[8, 778]` | `bool` | Yes | Valid contact supervision mask |
| `intensity_target` | `[8, 778]` | `float32` | No | Normalized `[0, 1]` relative intensity (zeros if absent) |
| `intensity_valid` | `[8, 778]` | `bool` | No | Sensor intensity supervision mask (all False for contact-only sources) |
| `view_mask` | `[8]` | `bool` | No | Valid RGB frame mask (defaults to all True) |
