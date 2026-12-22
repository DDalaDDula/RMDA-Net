# RMDA-Net: Single-Stage Damage Assessment for Multi-Class Road Markings

Official repository of the paper "RMDA-Net: Single-Stage Damage Assessment for Multi-Class Road Markings" (submitted to IEEE Access).

This repository currently contains the training and evaluation configurations, the script that derives the painted-marking target, and the split identifiers. The source code and the trained model weights will be released here after acceptance.

## Contents

```
configs/
  rmda/          SeRM pretraining, Stage-1 and Stage-2 (DeepLabV3+ R101, SegFormer-B5, SegMAN-L)
  ablation/      joint Stage-2 (also with a reduced encoder learning rate), no Stage-1, direct damage supervision
  baselines/     LMDA-Net (R50, R101)
  session_cv/    session-wise cross-validation, folds A to C
  detector/      YOLOv5xu, YOLO11x and RT-DETR-L (Ultralytics) and their dataset file
tools/
  derive_painted_target.py
splits/
  frame/         train (1,611), val (100), test (260) frame identifiers
  session_cv/    train, val, test and pool lists of each fold
```

The segmentation configs are MMSegmentation 0.30 configs and need the RMDA-Net model and dataset classes, which are part of the code release. Checkpoint paths in `load_from` follow the `work_dirs/<config name>/` layout of the training order below; where `load_from` is set, it overrides the `pretrained` field. `checkpoints/b5_stage1_from_stage2swa.pth` and `checkpoints/segmanl_stage1_from_stage2swa.pth` hold the Stage-1 encoders of SegFormer-B5 and SegMAN-L, with the intended heads of their first reported models, and will be released with the weights.

## Training order

1. `configs/rmda/serm_r101.py` on SeRM
2. `configs/rmda/stage1_r101.py` (intended-marking head)
3. `configs/rmda/stage2_r101_detach.py` or `configs/rmda/stage2_r101.py` (painted-marking head, frozen encoder)

The two Stage-2 configs differ only in `damage_detach`, which stops the painted-head gradient at the encoder; the encoder is frozen in both. With three seeds each, they give the six R101 runs reported in the paper.

The painted-marking targets used in Stage-2 are produced by

```
python tools/derive_painted_target.py --label-dir <label dir> --damage-dir <damage dir> --out-dir <painted_label dir>
```

## Seeds

| Config | Seeds |
|---|---|
| rmda/stage2_r101_detach.py | 42, 123, 2024 |
| rmda/stage2_r101.py | 42, 123, 2024 |
| rmda/stage2_segformer_b5.py | 42, 123, 2024 |
| rmda/stage2_segman_l.py | 42, 123, 2024 |
| baselines/lmda_r50.py | 1332759456, 123, 2024 |
| baselines/lmda_r101.py | 42, 123, 2024 |
| detector/*.yaml | 42 |
| all other configs | 42 |

## Environment

Segmentation: Python 3.10, PyTorch 2.1.2, CUDA 12.1, mmcv-full 1.7.2, MMSegmentation 0.30.0.
Detector: PyTorch 2.5.1, Ultralytics 8.4.84.

## Data

The images and annotations cannot be shared because of the data-management requirements of KICT.
