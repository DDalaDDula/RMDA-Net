"""Per-frame evaluation of the per-crop LMDA-Net baseline.

Each box is padded, made square, resized to --crop-size and segmented; the crop outputs are pasted
back into the ROI and damage is the intended region not covered by the painted region. Boxes come
from the ground truth (gt_boxes below) or from a detector (tools/detector.py predict) with a score
threshold. Data layout and protocols are those of tools/eval_damage.py.

Example:
    python tools/eval_per_crop.py configs/baselines/lmda_r101.py work_dirs/lmda_r101/iter_swa.pth \
        --data-root data/test_roi --marking-dir data/marking/test --split splits/frame/test.txt \
        --boxes results/yolov5xu_test.json --conf 0.5 --out results/lmda_r101_yolov5xu.npz
"""
import argparse
import json
import os
import os.path as osp

import cv2
import mmcv
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.cnn.utils import revert_sync_batchnorm
from mmcv.runner import load_checkpoint
from PIL import Image

from boxes import REMAP, gt_boxes, square
from mmseg.models import build_segmentor

SAFE_ZONE = 19
PAD = 12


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
    p.add_argument('--split', required=True)
    p.add_argument('--roi', type=int, nargs=4, default=[96, 64, 1088, 256], metavar=('X0', 'Y0', 'W', 'H'))
    p.add_argument('--boxes', help='detector boxes (json from tools/detector.py predict); GT boxes if omitted')
    p.add_argument('--conf', type=float, default=0.5)
    p.add_argument('--crop-size', type=int, default=256)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def main():
    args = parse_args()
    det = json.load(open(args.boxes))['boxes'] if args.boxes else None
    files = sorted(s.strip() + '.png' for s in open(args.split) if s.strip())
    x0, y0, rw, rh = args.roi
    s = args.crop_size

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = revert_sync_batchnorm(model).to(args.device).eval()
    mean = np.array(cfg.img_norm_cfg['mean'], dtype=np.float32)
    std = np.array(cfg.img_norm_cfg['std'], dtype=np.float32)
    metas = [dict(ori_shape=(s, s, 3), img_shape=(s, s, 3), pad_shape=(s, s, 3),
                  scale_factor=1.0, flip=False, flip_direction=None)]

    n = len(files)
    agg = {k: np.zeros((n, 3), np.int64) for k in ('marking', 'roi')}
    per_class = np.zeros((n, 8, 3), np.int64)
    coverage = np.zeros((n, 9, 3), np.int64)
    n_crops = np.zeros(n, np.int64)

    with torch.no_grad():
        for i, name in enumerate(mmcv.track_iter_progress(files)):
            img = mmcv.imread(osp.join(args.data_root, 'image', name))
            lane9 = REMAP[np.array(Image.open(osp.join(args.data_root, 'label', name))).clip(0, 9)]
            dmg = np.array(Image.open(osp.join(args.data_root, 'label_damage', name)))
            fine = np.array(Image.open(osp.join(args.marking_dir, name)))[y0:y0 + rh, x0:x0 + rw]
            h, w = lane9.shape
            d_pred = np.zeros((h, w), bool)
            paint_pred = np.zeros((h, w), bool)
            if det is not None:
                boxes = [b[:5] for b in det.get(name[:-4], []) if b[5] >= args.conf]
            else:
                boxes = gt_boxes(lane9)
            n_crops[i] = len(boxes)
            for _, by1, bx1, by2, bx2 in boxes:
                sy1, sx1, sy2, sx2 = square(by1, bx1, by2, bx2, h, w, PAD)
                crop = img[sy1:sy2, sx1:sx2]
                ch, cw = crop.shape[:2]
                if ch == 0 or cw == 0:
                    continue
                x = mmcv.imnormalize(cv2.resize(crop, (s, s), interpolation=cv2.INTER_LINEAR), mean, std, True)
                x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(args.device)
                feats = model.extract_feat(x)
                li = F.interpolate(model.decode_head.forward_test(feats, metas, model.test_cfg), (s, s),
                                   mode='bilinear', align_corners=False).argmax(1)[0].cpu().numpy()
                lp = F.interpolate(model.damage_head.forward_test(feats, metas, model.test_cfg), (s, s),
                                   mode='bilinear', align_corners=False).argmax(1)[0].cpu().numpy()

                def back(a):
                    return cv2.resize(a.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST).astype(bool)

                d_pred[sy1:sy2, sx1:sx2] |= back((li > 0) & (lp == 0))
                paint_pred[sy1:sy2, sx1:sx2] |= back(lp == 1)

            valid = dmg != 128
            d_gt = dmg == 255
            marking = (fine > 0) & (fine != SAFE_ZONE) & valid
            roi = valid & (lane9 != 8)
            agg['marking'][i] = counts(d_pred & marking, d_gt & marking)
            agg['roi'][i] = counts(d_pred & roi, d_gt & roi)
            for c in range(1, 8):
                v = marking & (lane9 == c)
                per_class[i, c] = counts(d_pred & v, d_gt & v)
            gt_paint = (lane9 >= 1) & ~d_gt & valid
            for c in range(1, 9):
                mc = (lane9 == c) & valid
                coverage[i, c] = (int(mc.sum()), int((gt_paint & mc).sum()), int((paint_pred & mc).sum()))

    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, frames=np.array([f[:-4] for f in files]), marking=agg['marking'], roi=agg['roi'],
                        per_class=per_class, coverage=coverage, n_crops=n_crops,
                        meta=json.dumps(dict(config=args.config, checkpoint=args.checkpoint, boxes=args.boxes or 'gt',
                                             conf=args.conf if det is not None else None, crop_size=s, n_frames=n)))
    pc = per_class.sum(0)
    print(f'\nframes: {n}  crops/frame {n_crops.mean():.2f}')
    print(f'damage F1  marking-gated {f1(*agg["marking"].sum(0)):.2f}  full-ROI {f1(*agg["roi"].sum(0)):.2f}  '
          f'macro {np.mean([f1(*pc[c]) for c in range(1, 8)]):.2f}')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
