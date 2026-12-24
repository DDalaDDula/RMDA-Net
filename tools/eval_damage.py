"""Per-frame damage evaluation of a single-stage model (set-difference or direct damage head).

Expected layout of --data-root (ROI crops, 1088x256):
    image/          RGB images
    label/          intended-marking labels (10 classes, see SeRMCore10Dataset)
    label_damage/   damage annotation: 0 not damaged, 255 damaged, 128 ignore
The marking-gated protocol counts pixels inside the fine-grained marking annotation
(22 classes, full 1280x320 frame, cropped with --roi). Safe-zone hatching (id 19) is not
counted as marking.

All counts are stored per frame, so frame- and scene-level resampling can be done offline.

Example:
    python tools/eval_damage.py configs/rmda/stage2_r101.py work_dirs/stage2_r101/iter_swa.pth \
        --data-root data/test_roi --marking-dir data/marking/test --split splits/frame/test.txt \
        --out results/stage2_r101.npz
"""
import argparse
import json
import os
import os.path as osp

import mmcv
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.cnn.utils import revert_sync_batchnorm
from mmcv.runner import load_checkpoint
from PIL import Image

from mmseg.models import build_segmentor

# 10-class label -> 9 classes (blue line merged into others)
REMAP = np.array([0, 1, 2, 3, 4, 5, 8, 6, 7, 8], dtype=np.uint8)
CLASSES = ['background', 'arrow', 'slow_down', 'crosswalk', 'white_line', 'yellow_line', 'text', 'speed_bump',
           'others']
EVAL_CLS = range(1, 8)
SAFE_ZONE = 19
MIN_PX = 100


def counts(pred, gt):
    return int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())


def f1(tp, fp, fn):
    return 100 * 2 * tp / max(1, 2 * tp + fp + fn)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('checkpoint')
    p.add_argument('--data-root', required=True)
    p.add_argument('--marking-dir', required=True)
    p.add_argument('--split', help='list of frame ids; all images if omitted')
    p.add_argument('--roi', type=int, nargs=4, default=[96, 64, 1088, 256], metavar=('X0', 'Y0', 'W', 'H'))
    p.add_argument('--mode', choices=['setdiff', 'direct'], default='setdiff')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def main():
    args = parse_args()
    img_dir = osp.join(args.data_root, 'image')
    lane_dir = osp.join(args.data_root, 'label')
    dmg_dir = osp.join(args.data_root, 'label_damage')
    if args.split:
        files = sorted(s.strip() + '.png' for s in open(args.split) if s.strip())
    else:
        files = sorted(f for f in os.listdir(img_dir) if f.endswith('.png'))
    x0, y0, rw, rh = args.roi

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = revert_sync_batchnorm(model).to(args.device).eval()
    mean = np.array(cfg.img_norm_cfg['mean'], dtype=np.float32)
    std = np.array(cfg.img_norm_cfg['std'], dtype=np.float32)

    n = len(files)
    agg = {k: np.zeros((n, 3), np.int64) for k in ('marking', 'roi')}
    per_class = np.zeros((n, 8, 3), np.int64)
    class_aware = np.zeros((n, 8, 3), np.int64)
    conf9 = np.zeros((n, 9, 9), np.int64)
    painted = np.zeros((n, 9, 3), np.int64)
    coverage = np.zeros((n, 9, 3), np.int64)

    with torch.no_grad():
        for i, name in enumerate(mmcv.track_iter_progress(files)):
            img = np.array(Image.open(osp.join(img_dir, name)).convert('RGB'))
            lane9 = REMAP[np.array(Image.open(osp.join(lane_dir, name))).clip(0, 9)]
            dmg = np.array(Image.open(osp.join(dmg_dir, name)))
            fine = np.array(Image.open(osp.join(args.marking_dir, name)))[y0:y0 + rh, x0:x0 + rw]
            h, w = dmg.shape

            x = mmcv.imnormalize(img[:, :, ::-1].copy(), mean, std, to_rgb=True)
            x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(args.device)
            metas = [dict(ori_shape=(h, w, 3), img_shape=(h, w, 3), pad_shape=(h, w, 3),
                          scale_factor=1.0, flip=False, flip_direction=None)]
            feats = model.extract_feat(x)
            logit_i = model.decode_head.forward_test(feats, metas, model.test_cfg)
            logit_p = model.damage_head.forward_test(feats, metas, model.test_cfg)
            intent = F.interpolate(logit_i, (h, w), mode='bilinear', align_corners=False).argmax(1)[0]
            head2 = F.interpolate(logit_p, (h, w), mode='bilinear', align_corners=False).argmax(1)[0]
            intent = intent.cpu().numpy().astype(np.uint8)
            head2 = head2.cpu().numpy().astype(np.uint8)
            if logit_i.shape[1] == 10:
                intent = REMAP[intent.clip(0, 9)]

            if args.mode == 'setdiff':
                paint_pred = head2 == 1
                d_pred = (intent > 0) & ~paint_pred
            else:
                d_pred = head2 > 0
                paint_pred = (intent > 0) & ~d_pred

            valid = dmg != 128
            d_gt = dmg == 255
            marking = (fine > 0) & (fine != SAFE_ZONE) & valid
            roi = valid & (lane9 != 8)
            agg['marking'][i] = counts(d_pred & marking, d_gt & marking)
            agg['roi'][i] = counts(d_pred & roi, d_gt & roi)
            for c in EVAL_CLS:
                v = marking & (lane9 == c)
                per_class[i, c] = counts(d_pred & v, d_gt & v)
                class_aware[i, c] = counts(d_pred & (intent == c) & roi, d_gt & (lane9 == c) & roi)

            conf9[i] = np.bincount(lane9.ravel().astype(np.int64) * 9 + intent.ravel().clip(0, 8),
                                   minlength=81).reshape(9, 9)
            gt_paint = (lane9 >= 1) & ~d_gt & valid
            for c in range(1, 9):
                mc = (lane9 == c) & valid
                painted[i, c] = counts(paint_pred & mc, gt_paint & mc)
                coverage[i, c] = (int(mc.sum()), int((gt_paint & mc).sum()), int((paint_pred & mc).sum()))

    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, frames=np.array([f[:-4] for f in files]), marking=agg['marking'], roi=agg['roi'],
                        per_class=per_class, class_aware=class_aware, conf9=conf9, painted=painted,
                        coverage=coverage, meta=json.dumps(dict(config=args.config, checkpoint=args.checkpoint,
                                                                mode=args.mode, n_frames=n)))

    c9 = conf9.sum(0)
    iou = [100 * c9[k, k] / max(1, c9[k].sum() + c9[:, k].sum() - c9[k, k]) for k in range(9)]
    pp = painted.sum(0)
    p_iou = [100 * pp[c, 0] / max(1, pp[c].sum()) for c in EVAL_CLS]
    pc = per_class.sum(0)
    errs = []
    for c in EVAL_CLS:
        m = coverage[:, c, 0] >= MIN_PX
        errs.append((coverage[m, c, 2] - coverage[m, c, 1]) / coverage[m, c, 0])
    print(f'\nframes: {n}')
    print(f'damage F1  marking-gated {f1(*agg["marking"].sum(0)):.2f}  full-ROI {f1(*agg["roi"].sum(0)):.2f}  '
          f'class-aware {f1(*class_aware[:, 1:8].sum((0, 1))):.2f}')
    print('per-class F1  ' + '  '.join(f'{CLASSES[c]} {f1(*pc[c]):.2f}' for c in EVAL_CLS))
    print(f'macro F1 {np.mean([f1(*pc[c]) for c in EVAL_CLS]):.2f}  intended mIoU {np.mean(iou[1:8]):.2f}  '
          f'painted IoU {np.mean(p_iou):.2f}  coverage MAE {100 * np.mean(np.abs(np.concatenate(errs))):.2f}')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
