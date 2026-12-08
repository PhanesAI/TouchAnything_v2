# External Assets & Weights Setup

This repository intentionally omits large checkpoints and license-restricted third-party files. Follow the steps below to obtain them locally.

---

## 1. MANO Hand Model (Required)

1. Register and accept the MANO license at https://mano.is.tue.mpg.de/.
2. Download the MANO models archive and locate `MANO_RIGHT.pkl`.
3. Convert it into a clean NumPy archive (no `chumpy` runtime dependency required):

```bash
python scripts/prepare_mano.py \
  --mano-pkl /path/to/MANO_RIGHT.pkl \
  --output assets/mano/MANO_RIGHT_lbs.npz
```

> If you also run WiLoR pose estimation, place `MANO_RIGHT.pkl` inside `assets/mano/` as well and point `wilor_mano_dir` in `configs/paths.yaml` to `assets/mano`.

---

## 2. DINOv3 Architecture & Pretrained Weights

Clone Meta's official DINOv3 repository:

```bash
git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3
```

- **For inference / evaluation / fine-tuning from TouchAnything v2**: you do **not** need the separate DINOv3 pretrained checkpoint, because all 12 DINOv3 ViT-B/16 blocks are already stored in `tactile_epoch17_weights.safetensors`.
- **For training from scratch (`--mode fresh`)**: download `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` following Meta's DINOv3 instructions and set `dinov3_weights` in `configs/paths.yaml`.

---

## 3. TouchAnything v2 Pretrained Weights (Hugging Face Hub)

Pretrained weights (`tactile_epoch17_weights.safetensors`, ~334 MB FP32, weights-only, zero MANO mesh buffers) are hosted at [`PHANES-AI/TouchAnything-v2`](https://huggingface.co/PHANES-AI/TouchAnything-v2) ([TouchAnything v2 Collection](https://huggingface.co/collections/PHANES-AI/touchanything-v2-6b17ed130cc3ba9e202b8e1a)).

Download the weights, metadata, and canonical config into `checkpoints/`:

```bash
pip install -U "huggingface_hub[cli]"
hf download PHANES-AI/TouchAnything-v2 --local-dir checkpoints/
```

This places `checkpoints/tactile_epoch17_weights.safetensors` (along with `tactile_epoch17_weights.metadata.json` and `model_epoch17.yaml`) in the expected default path. Then verify your setup with:

```bash
python scripts/check_install.py
```

---

## 4. WiLoR Pose Estimator (Optional — Raw Video Inference Only)

Only required when running `scripts/infer_video.py` without `--mano-jsonl` and without `--force-template`.

Because WiLoR pins older packages (`chumpy`, `smplx`, `ultralytics==8.1.34`, `pytorch-lightning`), we recommend installing it in a dedicated conda environment:

```bash
conda create -n wilor python=3.10 -y
conda activate wilor
git clone https://github.com/rolpotamias/WiLoR.git third_party/WiLoR
cd third_party/WiLoR
pip install -r requirements.txt
```

Download WiLoR's official pretrained weights (`wilor_final.ckpt`, `detector.pt`, `model_config.yaml`) into `third_party/WiLoR/pretrained_models/` and set `wilor_python` in `configs/paths.yaml` to the `wilor` environment's Python executable.
