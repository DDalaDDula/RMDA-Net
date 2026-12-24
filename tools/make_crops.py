"""Training crops of the per-crop LMDA-Net baseline.

Each GT box (tools/boxes.py) is padded, made square and resized to 256x256. For every crop the
script writes the image, the binary marking label (lane_binary), the painted-marking target of
Eq. (2) (painted) and a crop list. Data layout as in tools/eval_damage.py.

Example:
    python tools/make_crops.py --data-root data/roi --split splits/frame/train.txt --out data/lmda_crops/train
"""
import argparse
import os
import os.path as osp

import numpy as np
from PIL import Image

from boxes import REMAP, gt_boxes, square
from derive_painted_target import painted_target


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--pad', type=int, default=20)
    p.add_argument('--size', type=int, default=256)
    args = p.parse_args()

    for sub in ('image', 'lane_binary', 'painted'):
        os.makedirs(osp.join(args.out, sub), exist_ok=True)
    names = []
    for frame in [s.strip() for s in open(args.split) if s.strip()]:
        img = np.array(Image.open(osp.join(args.data_root, 'image', frame + '.png')).convert('RGB'))
        label = np.array(Image.open(osp.join(args.data_root, 'label', frame + '.png')))
        damage = np.array(Image.open(osp.join(args.data_root, 'label_damage', frame + '.png')))
        painted = painted_target(label, damage)
        h, w = label.shape
        for k, (c, y1, x1, y2, x2) in enumerate(gt_boxes(REMAP[label.clip(0, 9)]), 1):
            sy1, sx1, sy2, sx2 = square(y1, x1, y2, x2, h, w, args.pad)
            name = f'{frame}__{k:03d}_c{c}'
            out = {
                'image': Image.fromarray(img[sy1:sy2, sx1:sx2]).resize((args.size, args.size), Image.BILINEAR),
                'lane_binary': Image.fromarray((label[sy1:sy2, sx1:sx2] > 0).astype(np.uint8)),
                'painted': Image.fromarray(painted[sy1:sy2, sx1:sx2]),
            }
            for sub, im in out.items():
                if sub != 'image':
                    im = im.resize((args.size, args.size), Image.NEAREST)
                im.save(osp.join(args.out, sub, name + '.png'))
            names.append(name)
    with open(osp.join(args.out, 'list.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')
    print(f'{len(names)} crops')


if __name__ == '__main__':
    main()
