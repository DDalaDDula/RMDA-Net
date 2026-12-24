"""Derive the painted-marking target (Eq. (2) of the paper) from the intended-marking label and the damage annotation.

painted = 255 (ignore) where the damage annotation is ignore
          1   where the annotation is not damaged and the intended label is a marking
          0   elsewhere

Intended labels: class index per pixel (0 = background).
Damage annotations: 0 = not damaged, 255 = damaged, 128 = ignore.

Example:
  python tools/derive_painted_target.py \
      --label-dir data/MVLaneMonitorDataset_core10/label/train/cam0 \
      --damage-dir data/MVLaneMonitorDataset_core10/label_damage/train/cam0 \
      --out-dir data/MVLaneMonitorDataset_core10/painted_label/train/cam0
"""
import argparse
import os

import numpy as np
from PIL import Image

IGNORE = 128


def painted_target(label, damage):
    out = np.zeros(label.shape, dtype=np.uint8)
    out[(damage == 0) & (label > 0)] = 1
    out[damage == IGNORE] = 255
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label-dir', required=True)
    ap.add_argument('--damage-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(args.label_dir) if f.endswith('.png'))
    for name in names:
        label = np.array(Image.open(os.path.join(args.label_dir, name)))
        damage_path = os.path.join(args.damage_dir, name)
        if os.path.exists(damage_path):
            damage = np.array(Image.open(damage_path))
        else:
            damage = np.zeros_like(label)
        Image.fromarray(painted_target(label, damage)).save(os.path.join(args.out_dir, name))
    print(f'{len(names)} masks written to {args.out_dir}')


if __name__ == '__main__':
    main()
