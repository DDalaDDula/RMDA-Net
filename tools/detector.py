"""Marking detectors for the per-crop baseline (Ultralytics).

  build    write a YOLO-format dataset whose boxes are the GT boxes of tools/eval_per_crop.py
  train    train with one of configs/detector/*.yaml
  predict  save boxes with score >= 0.05 for a list of frames (the threshold is applied in evaluation)
  select   score threshold that maximises box F1 (IoU >= 0.5, same class) on the validation frames

Examples:
    python tools/detector.py build --data-root data/roi --train splits/frame/train.txt --val splits/frame/val.txt \
        --out data/markings_yolo
    python tools/detector.py train configs/detector/yolov5xu.yaml --work-dir work_dirs/yolov5xu
    python tools/detector.py predict work_dirs/yolov5xu/train/weights/last.pt --data-root data/roi \
        --split splits/frame/test.txt --out results/yolov5xu_test.json
    python tools/detector.py select results/yolov5xu_val.json --data-root data/roi --split splits/frame/val.txt
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import yaml
from PIL import Image

from boxes import REMAP, gt_boxes

NAMES = ['arrow', 'slow_down', 'crosswalk', 'white_line', 'yellow_line', 'text', 'speed_bump', 'others']


def read_list(path):
    return [s.strip() for s in open(path) if s.strip()]


def load_lane9(data_root, frame):
    return REMAP[np.array(Image.open(osp.join(data_root, 'label', frame + '.png'))).clip(0, 9)]


def build(args):
    for subset, split in (('train', args.train), ('val', args.val)):
        img_dir, lbl_dir = osp.join(args.out, 'images', subset), osp.join(args.out, 'labels', subset)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for frame in read_list(split):
            src = osp.abspath(osp.join(args.data_root, 'image', frame + '.png'))
            dst = osp.join(img_dir, frame + '.png')
            if not osp.lexists(dst):
                os.symlink(src, dst)
            lane9 = load_lane9(args.data_root, frame)
            h, w = lane9.shape
            lines = [f'{c - 1} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}'
                     for c, y1, x1, y2, x2 in gt_boxes(lane9)]
            with open(osp.join(lbl_dir, frame + '.txt'), 'w') as f:
                f.write('\n'.join(lines) + ('\n' if lines else ''))
    with open(osp.join(args.out, 'data.yaml'), 'w') as f:
        yaml.safe_dump(dict(path=osp.abspath(args.out), train='images/train', val='images/val',
                            names=dict(enumerate(NAMES))), f, sort_keys=False)


def load_model(weights):
    from ultralytics import RTDETR, YOLO
    return RTDETR(weights) if 'rtdetr' in osp.basename(weights) else YOLO(weights)


def train(args):
    cfg = yaml.safe_load(open(args.config))
    model = load_model(cfg.pop('model'))
    if args.data:
        cfg['data'] = args.data
    model.train(**cfg, project=args.work_dir, name='train', exist_ok=True, plots=False)


def predict(args):
    model = load_model(args.weights)
    frames = read_list(args.split)
    boxes = {}
    for i in range(0, len(frames), 16):
        batch = frames[i:i + 16]
        imgs = [osp.join(args.data_root, 'image', f + '.png') for f in batch]
        for frame, r in zip(batch, model.predict(imgs, imgsz=1088, conf=0.05, iou=0.7, verbose=False)):
            b = r.boxes
            boxes[frame] = [[int(c) + 1, int(y1), int(x1), int(y2 + 0.999), int(x2 + 0.999), float(s)]
                            for (x1, y1, x2, y2), c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())]
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    json.dump(dict(weights=args.weights, format='[class, y1, x1, y2, x2, score], ROI pixels', boxes=boxes),
              open(args.out, 'w'))


def box_iou(a, b):
    y1, x1, y2, x2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if y2 <= y1 or x2 <= x1:
        return 0.0
    inter = (y2 - y1) * (x2 - x1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def box_counts(det, data_root, frames, thr):
    tp = fp = fn = 0
    for frame in frames:
        gts = gt_boxes(load_lane9(data_root, frame))
        preds = sorted((b for b in det.get(frame, []) if b[5] >= thr), key=lambda b: -b[5])
        matched = set()
        for b in preds:
            best, k_best = 0.0, -1
            for k, g in enumerate(gts):
                if k not in matched and g[0] == b[0]:
                    v = box_iou(b[1:5], g[1:5])
                    if v > best:
                        best, k_best = v, k
            if best >= 0.5:
                tp += 1
                matched.add(k_best)
            else:
                fp += 1
        fn += len(gts) - len(matched)
    return tp, fp, fn


def select(args):
    det = json.load(open(args.boxes))['boxes']
    frames = read_list(args.split)
    rows = []
    for thr in np.round(np.arange(0.05, 0.951, 0.05), 2):
        tp, fp, fn = box_counts(det, args.data_root, frames, thr)
        rows.append(dict(thr=float(thr), tp=tp, fp=fp, fn=fn, F1=2 * tp / max(1, 2 * tp + fp + fn)))
    best = max(rows, key=lambda r: (r['F1'], -abs(r['thr'] - 0.5)))
    for r in rows:
        print(f"{r['thr']:.2f}  F1 {r['F1']:.3f}")
    print(f"selected threshold {best['thr']:.2f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--data-root', required=True)
    b.add_argument('--train', required=True)
    b.add_argument('--val', required=True)
    b.add_argument('--out', required=True)
    t = sub.add_parser('train')
    t.add_argument('config')
    t.add_argument('--work-dir', required=True)
    t.add_argument('--data', help='dataset yaml, overrides the one in the config')
    q = sub.add_parser('predict')
    q.add_argument('weights')
    q.add_argument('--data-root', required=True)
    q.add_argument('--split', required=True)
    q.add_argument('--out', required=True)
    s = sub.add_parser('select')
    s.add_argument('boxes')
    s.add_argument('--data-root', required=True)
    s.add_argument('--split', required=True)
    args = p.parse_args()
    dict(build=build, train=train, predict=predict, select=select)[args.cmd](args)


if __name__ == '__main__':
    main()
