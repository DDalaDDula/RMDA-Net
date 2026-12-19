"""Derive the painted-marking target from the intended-marking label and the damage mask.

painted = 1   where the intended label is a marking and the pixel is not damaged
          0   elsewhere
          255 (ignore) on a ring of `--ring` pixels around the damaged regions

Intended labels: class index per pixel (0 = background).
Damage masks: 255 = damaged.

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
from scipy.ndimage import binary_dilation


def painted_target(label, damage, ring=2):
    damaged = damage == 255
    ignore = binary_dilation(damaged, iterations=ring) & ~damaged
    out = np.zeros(label.shape, dtype=np.uint8)
    out[(label > 0) & ~damaged & ~ignore] = 1
    out[ignore] = 255
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label-dir', required=True)
    ap.add_argument('--damage-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--ring', type=int, default=2)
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
        Image.fromarray(painted_target(label, damage, args.ring)).save(os.path.join(args.out_dir, name))
    print(f'{len(names)} masks written to {args.out_dir}')


if __name__ == '__main__':
    main()
