<h1 align="center">TouchAnything v2</h1>

<p align="center"><strong>Video-to-Hand Tactile Contact &amp; Relative Intensity Prediction on the MANO Palmar Surface</strong></p>

<p align="center">
  <a href="https://huggingface.co/collections/PHANES-AI/touchanything-v2-6b17ed130cc3ba9e202b8e1a"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-TouchAnything%20v2-FFD21E.svg" alt="Hugging Face Collection"></a>
  <a href="https://github.com/PhanesAI/TouchWAM"><img src="https://img.shields.io/badge/Companion-TouchWAM-24292F.svg?logo=github&logoColor=white" alt="TouchWAM Repository"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-blue.svg" alt="Code License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch 2.4+">
</p>

Clean, self-contained PyTorch implementation of **TouchAnything v2** for video-to-hand tactile contact and relative intensity prediction on the **MANO palmar surface (404 vertices)** (companion model to **[TouchWAM](https://github.com/PhanesAI/TouchWAM)**).

> **Prediction Contract**
> - **Binary Contact Probability** (`[0, 1]`, threshold `0.5`) across 404 palmar MANO vertices (`278` finger + `126` palm; dorsal and wrist rim excluded).
> - **Relative Tactile Intensity** (`[0, 1]`, unitless — **not** calibrated kPa) plus soft-gated display intensity (`raw_intensity × contact_probability`).
> - **Missing-pose safety**: when a hand's 3D pose is unavailable, predictions are marked `NaN` / `UNKNOWN` rather than zero-filled negative contact.

---

## Architecture Summary

| Component | Configuration |
| :--- | :--- |
| Visual Backbone | DINOv3 ViT-B/16 (`224×224` → `196 × 768` patch tokens) |
| Trainable Visual Layers | Blocks `10, 11` unfrozen; blocks `0–9` frozen (`backbone.eval()`) |
| Visual Temporal Neck | Linear projection + centered sinusoidal PE (`max_len=16`, slice `4..11`) + LayerNorm (`0` extra temporal/spatial layers) |
| Surface Decoder | 2-layer MANO 778-vertex decoder (`d_model=128`, 4 heads): Visual Cross-Attention → Geodesic Graph-Hop Self-Attention → Full-Window Temporal Self-Attention → FFN |
| Hand Sharing | Single canonical right-hand model; left hand is horizontally flipped in RGB and X-mirrored in local MANO space |
| Training Pose Dropout | `50%` whole-window replacement with neutral MANO template (normals recomputed post-replacement) |
| Temporal Window | Offline `T=8` full-window attention; video inference uses `stride=2` + triangular weights `[1,2,3,4,4,3,2,1]` (no extra temporal smoothing) |
| Output Heads | Contact BCE (`pos_weight=5.0`) + Balanced pos/neg SmoothL1 (`beta=0.1`) relative intensity head |

---

## Benchmark Results

Evaluated in FP32 (`allow_tf32=False`) at fixed threshold `0.5` on the palmar 404 surface:

| Benchmark Split | Contact F1 (%) | Binned AP (%) | Notes |
| :--- | ---: | ---: | :--- |
| 7-Source In-Domain VAL (macro) | 59.45 | 60.62 | Palm F1: 39.22% |
| 7-Source In-Domain TEST (macro) | 58.93 | 60.68 | Non-glove 6-source: 63.00% |
| Unseen OOD · H2O TEST | 29.70 | 23.87 | NegFP: 55.46% |
| Unseen OOD · OakInk2 TEST | 46.18 | 38.41 | NegFP: 33.23% |
| All 9-Source TEST (macro) | 54.26 | 54.11 | 7 ID + 2 unseen OOD |

---

## 1. Installation

```bash
conda create -n touchanything python=3.10 -y
conda activate touchanything

# Install PyTorch matching your CUDA version (tested on PyTorch 2.6 + CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

git clone https://github.com/PhanesAI/TouchAnything_v2.git
cd TouchAnything_v2

# Install this package
pip install -e ".[dev]"
```

System dependency for MP4 video encoding (optional; falls back to OpenCV if absent): `ffmpeg`.

---

## 2. Required External Assets (Not Bundled)

Because of model size and third-party licensing (especially MANO's non-redistribution terms), pretrained weights and MANO mesh files are **not** committed to this repository. Follow [`docs/ASSETS.md`](docs/ASSETS.md) to set up:

1. **MANO (`MANO_RIGHT.pkl`)** → run `python scripts/prepare_mano.py --mano-pkl /path/to/MANO_RIGHT.pkl --output assets/mano/MANO_RIGHT_lbs.npz`.
2. **DINOv3 Repo** → clone `https://github.com/facebookresearch/dinov3` into `third_party/dinov3` (for inference, pretrained DINOv3 weights are **not** required because the TouchAnything v2 checkpoint already stores all backbone weights).
3. **TouchAnything v2 Weights** → download from [`PHANES-AI/TouchAnything-v2`](https://huggingface.co/PHANES-AI/TouchAnything-v2) ([HF Collection](https://huggingface.co/collections/PHANES-AI/touchanything-v2-6b17ed130cc3ba9e202b8e1a)) into `checkpoints/` (`tactile_epoch17_weights.safetensors`, ~334 MB FP32, zero MANO buffers):
   ```bash
   pip install -U "huggingface_hub[cli]"
   hf download PHANES-AI/TouchAnything-v2 --local-dir checkpoints/
   ```
4. *(Optional)* **WiLoR** → install in a separate `wilor` environment only if you want raw-video 3D hand pose estimation (`scripts/infer_video.py` without `--mano-jsonl`).

Copy and edit the portable path config:

```bash
cp configs/paths.example.yaml configs/paths.yaml
python scripts/check_install.py
```

Every path can also be overridden via CLI flags or `TACTILE_*` environment variables (`TACTILE_CHECKPOINT`, `TACTILE_MANO_RIGHT_LBS`, `TACTILE_DINOV3_REPO`, etc.).

---

## 3. Quick Start: Video Inference

### Option A: Raw video (WiLoR pose + tactile prediction + 3-panel MP4)

```bash
python scripts/infer_video.py \
  --video /path/to/video.mp4 \
  --output outputs/demo_run \
  --wilor-python /path/to/envs/wilor/bin/python
```

### Option B: With precomputed `mano.jsonl`

```bash
python scripts/infer_video.py \
  --video /path/to/video.mp4 \
  --mano-jsonl /path/to/mano.jsonl \
  --output outputs/demo_run
```

### Option C: Pose-free template mode (no WiLoR required)

```bash
python scripts/infer_video.py \
  --video /path/to/video.mp4 \
  --force-template \
  --output outputs/demo_template
```

Outputs written to `--output`:
- `predictions.npz`: `contact_probability`, `raw_intensity_01`, `gated_intensity_01`, `vertex_valid`, `mano_valid`, `surface_mask`, `frame_index`, `fps`, `fusion_weight_sum`.
- `prediction.mp4` & `preview.jpg`: 3-panel `1920×540` visualization (Original RGB | 2D Contact ≥ 0.5 | 2D Soft-Gated Intensity `[0, 1]`).
- `summary.json`: run metadata and timing.

---

## 4. Evaluation & Training

See [`docs/DATASETS.md`](docs/DATASETS.md) for the standardized NPZ window manifest format and dataset preparation details.

### Evaluate on Manifests

```bash
python scripts/evaluate.py \
  --manifests /path/to/val_source1.json /path/to/val_source2.json \
  --output outputs/eval_report.json
```

### Fine-Tune or Train (Single-GPU or DDP)

```bash
# 2-step synthetic smoke test (verifies gradients, fast geodesic backward, and DINO frozen prefix; add --device cpu on CPU-only machines)
python scripts/train.py --smoke-test --mode finetune --output outputs/smoke_run

# Multi-GPU DDP fine-tuning
torchrun --standalone --nnodes=1 --nproc-per-node=4 scripts/train.py \
  --config configs/train_epoch17.yaml \
  --mode finetune \
  --train-manifests /path/to/arctic_train.json /path/to/pvdb_train.json \
  --val-manifests /path/to/arctic_val.json /path/to/pvdb_val.json \
  --output runs/my_finetune
```

---

## 5. Unit Tests

Run offline unit tests (no external weights or MANO required):

```bash
pytest tests/test_model_forward.py
```

---

## Repository Layout

```text
├── configs/                # Model, training, and portable path templates
├── assets/masks/           # Pure boolean palmar404 / finger278 / palm126 masks (2.4 KB, no MANO mesh)
├── tactile_pred/
│   ├── models/             # DINOv3VisionEncoder, ManoVertexDecoder, TactileContactNet, checkpoint I/O
│   ├── losses/             # Weighted Contact BCE + class-balanced SmoothL1 relative intensity loss
│   ├── data/               # ROI/canonicalization transforms, StandardWindowDataset, MultiSourceBalancedSampler
│   ├── inference/          # WiLoR pose wrapper, sliding-window predictor, 2D PalmarHandChart renderer
│   ├── evaluation/         # Pooled vertex F1, AP1000, Finger/Palm breakdown, NegFP, Intensity MAE
│   └── training/           # Single-GPU / DDP TactileTrainer with DINO tail-2 freeze verification
├── scripts/                # CLI entrypoints: infer_video, evaluate, train, prepare_mano, check_install
├── docs/                   # ASSETS.md, DATASETS.md
└── tests/                  # Offline unit tests
```

## License

Code and boolean masks in this repository are released under the [MIT License](LICENSE). Pretrained weights on [Hugging Face](https://huggingface.co/PHANES-AI/TouchAnything-v2) derive from Meta's DINOv3 and remain subject to the DINOv3 License and MANO license terms; third-party components (MANO, DINOv3, WiLoR, datasets) remain subject to their respective licenses — see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
