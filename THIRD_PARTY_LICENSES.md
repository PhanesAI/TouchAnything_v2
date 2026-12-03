# Third-Party Licenses & Asset Notices

This repository contains **only original project code and pure boolean palmar vertex masks**. No third-party model weights, third-party source repositories, or MANO mesh parameters are redistributed here.

Users must obtain the following third-party components directly from their official sources and comply with their respective licenses:

## 1. MANO Hand Model
- **Source**: https://mano.is.tue.mpg.de/
- **License**: MANO Software License (Max Planck Gesellschaft, non-commercial research use; redistribution of `MANO_*.pkl` or derived mesh geometry files is prohibited).
- **Usage**: Download `MANO_RIGHT.pkl` after agreeing to the official MANO license, then run `scripts/prepare_mano.py` locally to produce `MANO_RIGHT_lbs.npz`.

## 2. DINOv3 (ViT-B/16)
- **Source**: https://github.com/facebookresearch/dinov3
- **License**: DINOv3 License (Meta Platforms, Inc.).
- **Usage**: Clone the official DINOv3 repository and download `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` under Meta's license terms.

## 3. WiLoR (3D Hand Pose & Mesh Estimation)
- **Source**: https://github.com/rolpotamias/WiLoR
- **License**: WiLoR License & underlying Ultralytics/SMPLX/PyTorch licenses.
- **Usage**: Optional pose estimation stage for raw video inference (`scripts/infer_video.py`). Not required if precomputed per-frame MANO JSONL or `--force-template` mode is used.

## 4. Training & Evaluation Datasets
Refer to `docs/DATASETS.md` for official links and licenses for ARCTIC, DexYCB, OpenTouch, PressureVisionDB, HRDexDB, HOT3D, TouchScale, EgoTouch, H2O, and OakInk2.
