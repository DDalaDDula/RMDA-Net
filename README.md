# RMDA-Net: Single-Stage Damage Assessment for Multi-Class Road Markings

Code, configurations, split identifiers and trained weights of the paper "RMDA-Net: Single-Stage Damage Assessment for Multi-Class Road Markings" (submitted to IEEE Access).

RMDA-Net predicts the intended marking (9 classes) and the painted marking (binary) from one shared encoder, and recovers damage as the intended marking not covered by paint. The code is based on [SegMAN](https://github.com/yunxiangfu2001/SegMAN) and MMSegmentation 0.30.

## Contents

```
configs/
  rmda/          SeRM pre-training, Stage-1 and Stage-2 (DeepLabV3+ R101, SegFormer-B5, SegMAN-L)
  ablation/      joint Stage-2 (also with a reduced encoder learning rate), no Stage-1, direct damage supervision
  baselines/     LMDA-Net (R50, R101)
  session_cv/    session-wise cross-validation, folds A to C
  detector/      YOLOv5xu, YOLO11x and RT-DETR-L (Ultralytics) and their dataset file
mmseg/           MMSegmentation 0.30 with the RMDA-Net segmentor, loader and datasets
kernels/         selective scan kernel used by SegMAN-L
tools/
  train.py                  training (MMSegmentation)
  swa.py                    mean of the last three iteration checkpoints
  derive_painted_target.py  painted-marking target of Eq. (2)
  make_crops.py             training crops of the per-crop baseline
  detector.py               detector dataset, training, prediction and threshold selection
  eval_damage.py            evaluation of single-stage models
  eval_per_crop.py          evaluation of the per-crop baseline with GT or detector boxes
splits/
  frame/         train (1,611), val (100) and test (260) frame identifiers
  session_cv/    train, val, test and pool lists of each fold
```

The RMDA-Net segmentor is `mmseg/models/segmentors/multi_task_encoder_decoder.py`, the annotation loader is `LoadMultiTaskAnnotations` in `mmseg/datasets/pipelines/loading.py`, and the datasets are in `mmseg/datasets/serm_core*.py`.

## Installation

Segmentation (tested with Python 3.10 and CUDA 12.1):

```
conda create -n rmda python=3.10 -y
conda activate rmda
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim
mim install mmcv-full==1.7.2
pip install natten==0.17.3+torch210cu121 -f https://shi-labs.com/natten/wheels/
pip install -r requirements.txt
pip install -e .
cd kernels/selective_scan && pip install . && cd ../..
```

natten and the selective scan kernel are needed only for SegMAN-L. With torch 2.1, mmcv-full 1.7.2 needs the small patch of `mmcv/parallel/_functions.py` described in the SegMAN README.

Detectors (separate environment, Ultralytics 8.4.84 with PyTorch 2.5.1):

```
conda create -n rmda-det python=3.10 -y
conda activate rmda-det
pip install -r requirements_detector.txt
```

## Data

The images and annotations cannot be shared because of the data-management requirements of KICT. The configs expect the following layout; their paths and split file names can be changed for other data in the same format.

```
data/MVLaneMonitorDataset_core10/        1280x320 frames
  image/{train,val}/cam0/*.png           val/cam0 holds the 260 test frames
  label/{train,val}/cam0/*.png           intended-marking label, 10 classes (below)
  label_damage/{train,val}/cam0/*.png    damage annotation: 0 not damaged, 255 damaged, 128 ignore
  painted_label/{train,val}/cam0/*.png   painted-marking target from tools/derive_painted_target.py
  train_split_1611.txt, val_split_100.txt   = splits/frame/train.txt and val.txt
data/MVLaneMonitorDataset_core10_roi/    the same frames cropped to the 1088x256 ROI (x 96 to 1184, y 64 to 320)
data/MVLaneMonitorDataset_core10_scv/    all 1,971 frames in */all/cam0 and the lists scv{A,B,C}_{train,val100,test}.txt
data/lmda_crops_v3_core10/               crops from tools/make_crops.py
data/SeRM_core9/                         SeRM dataset with the 9-class mapping of the paper
```

Label ids: 0 background, 1 arrow, 2 slow_down, 3 crosswalk, 4 white_line, 5 yellow_line, 6 blue_line, 7 text, 8 speed_bump, 9 others. For evaluation, blue_line is merged into others. Split files ending in `_png.txt` list the same frames with the file extension.

The tools take `--data-root`, a folder with `image/`, `label/` and `label_damage/` that holds the ROI crops of the frames in `--split`.

## Training

The R101 models are trained in three steps, each loading the last checkpoint of the previous one (`load_from`):

```
python tools/train.py configs/rmda/serm_r101.py --seed 42
python tools/train.py configs/rmda/stage1_r101.py --seed 42
python tools/train.py configs/rmda/stage2_r101.py --seed 42
python tools/swa.py work_dirs/stage2_r101
```

SeRM pre-training starts from the ImageNet ResNet-101 (v1c) of MMSegmentation in `pretrained/resnet101_v1c-e67eebb6.pth`. Where `load_from` is set, it overrides the `pretrained` field of a config. The six R101 runs of the paper are `stage2_r101.py` and `stage2_r101_nodetach.py` with seeds 42, 123 and 2024; the two configs differ only in whether the painted-head gradient is detached at the encoder. Every reported model is the mean of its last three saved checkpoints (`tools/swa.py`).

Two settings of the R101 Stage-2 configs are worth noting. The backbone has `lr_mult=0`, but the floor of the poly schedule (`min_lr=1e-5`) applies to all parameter groups, so the encoder learning rate rises from 0 to 1e-5 during Stage-2 while that of the heads decays from 1e-4 to 1e-5. The painted target is loaded with `damage_remap={255: 0}`, so the ignore pixels are trained as unpainted. The SegFormer-B5 and SegMAN-L configs use `min_lr=0`, which keeps the encoder frozen, and ignore these pixels. They start from `checkpoints/b5_stage1_from_stage2swa.pth` and `checkpoints/segmanl_stage1_from_stage2swa.pth` (see Weights).

LMDA-Net baseline:

```
python tools/make_crops.py --data-root <roi data> --split splits/frame/train.txt --out data/lmda_crops_v3_core10/train
python tools/train.py configs/baselines/lmda_r101.py --seed 42
python tools/swa.py work_dirs/lmda_r101
```

Detectors:

```
python tools/detector.py build --data-root <roi data> --train splits/frame/train.txt --val splits/frame/val.txt --out data/markings_yolo
python tools/detector.py train configs/detector/yolov5xu.yaml --work-dir work_dirs/yolov5xu
python tools/detector.py predict work_dirs/yolov5xu/train/weights/last.pt --data-root <roi data> --split splits/frame/test.txt --out results/yolov5xu_test.json
python tools/detector.py predict work_dirs/yolov5xu/train/weights/last.pt --data-root <roi data> --split splits/frame/val.txt --out results/yolov5xu_val.json
python tools/detector.py select results/yolov5xu_val.json --data-root <roi data> --split splits/frame/val.txt
```

The final checkpoint (`last.pt`) is used. The threshold of 0.5 was fixed before testing; `select` gives the threshold that maximises the box F1 on the validation frames.

Session-wise cross-validation: for each fold, `session_cv/stage1_r101_fold*.py` (from the SeRM checkpoint), then `session_cv/stage2_r101_fold*.py`, and `session_cv/lmda_r101_fold*.py`. The detectors of each fold are trained on its training frames and validated on its validation frames (`splits/session_cv/fold*/`).

## Evaluation

Single-stage models (marking-gated, full-ROI and class-aware damage F1, per-class and macro F1, intended mIoU, painted IoU and paint-coverage MAE):

```
python tools/eval_damage.py configs/rmda/stage2_r101.py checkpoints/stage2_r101_s42.pth \
    --data-root <roi test data> --marking-dir <22-class marking annotation> --split splits/frame/test.txt \
    --out results/stage2_r101_s42.npz
```

Use `--mode direct` for the direct-supervision models. The marking-gated protocol counts pixels inside the fine-grained (22-class) marking annotation, which is stored at 1280x320 and cropped with `--roi`.

Per-crop baseline with GT boxes, or with detector boxes and a threshold:

```
python tools/eval_per_crop.py configs/baselines/lmda_r101.py checkpoints/lmda_r101_s42.pth \
    --data-root <roi test data> --marking-dir <22-class marking annotation> --split splits/frame/test.txt \
    [--boxes results/yolov5xu_test.json --conf 0.5] --out results/lmda_r101_s42.npz
```

The output files keep the counts of every frame, from which the frame- and scene-level bootstrap and the permutation tests of the paper are computed.

## Weights

The weights are attached to the [v1.0 release](https://github.com/DDalaDDula/RMDA-Net/releases/tag/v1.0) together with `SHA256SUMS`. The segmentation checkpoints contain the state dict only.

| File | Config | Paper |
|---|---|---|
| serm_r101.pth | rmda/serm_r101.py | SeRM pre-training |
| stage1_r101.pth | rmda/stage1_r101.py | Stage-1 of the six R101 runs |
| stage2_r101_s{42,123,2024}.pth | rmda/stage2_r101.py | RMDA-Net (R101), six runs |
| stage2_r101_nodetach_s{42,123,2024}.pth | rmda/stage2_r101_nodetach.py | RMDA-Net (R101), six runs |
| b5_stage1_from_stage2swa.pth | start of rmda/stage2_segformer_b5.py | |
| stage2_segformer_b5_s{42,123,2024}.pth | rmda/stage2_segformer_b5.py | SegFormer-B5, three runs |
| segmanl_stage1_from_stage2swa.pth | start of rmda/stage2_segman_l.py | |
| stage2_segman_l_s{42,123,2024}.pth | rmda/stage2_segman_l.py | SegMAN-L, three runs |
| lmda_r50_s{1332759456,123,2024}.pth | baselines/lmda_r50.py | LMDA-Net (R50), three runs |
| lmda_r101_s{42,123,2024}.pth | baselines/lmda_r101.py | matched LMDA-Net (R101), three runs |
| yolov5xu.pt, yolo11x.pt, rtdetr-l.pt | detector/*.yaml | detectors of the frame-level split |
| cv_stage1_r101_fold{A,B,C}.pth | session_cv/stage1_r101_fold*.py | cross-validation, Stage-1 |
| cv_stage2_r101_fold{A,B,C}.pth | session_cv/stage2_r101_fold*.py | cross-validation, RMDA-Net (R101) |
| cv_lmda_r101_fold{A,B,C}.pth | session_cv/lmda_r101_fold*.py | cross-validation, LMDA-Net (R101) |
| cv_yolov5xu_fold{A,B,C}.pt, cv_rtdetr-l_fold{A,B,C}.pt | detector/*.yaml | cross-validation detectors |

The encoders of the B5 and SegMAN-L runs, and the intended head of the B5 runs, start from the previously reported models of these backbones, whose Stage-2 checkpoints were selected on the test frames (see the paper).

## Seeds

| Config | Seeds |
|---|---|
| rmda/stage2_r101.py, rmda/stage2_r101_nodetach.py | 42, 123, 2024 |
| rmda/stage2_segformer_b5.py, rmda/stage2_segman_l.py | 42, 123, 2024 |
| baselines/lmda_r50.py | 1332759456, 123, 2024 |
| baselines/lmda_r101.py | 42, 123, 2024 |
| all other configs, detectors | 42 |

## License

Apache-2.0 (see LICENSE). The code builds on SegMAN and MMSegmentation, both Apache-2.0. The detector weights were trained with Ultralytics, which is distributed under AGPL-3.0.
