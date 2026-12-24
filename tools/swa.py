"""Average the last three iteration checkpoints of a work dir (the SWA rule used for all reported models).

Floating-point tensors are averaged; integer buffers are taken from the last checkpoint.

Example:
    python tools/swa.py work_dirs/stage2_r101          # writes work_dirs/stage2_r101/iter_swa.pth
"""
import argparse
import os
import os.path as osp
import re

import torch


def last_iters(work_dir, k=3):
    its = sorted(int(m.group(1)) for f in os.listdir(work_dir) for m in [re.match(r'iter_(\d+)\.pth$', f)] if m)
    if len(its) < k:
        raise SystemExit(f'{work_dir}: found {len(its)} iteration checkpoints, need {k}')
    return its[-k:]


def average(paths):
    sds = [torch.load(p, map_location='cpu', weights_only=False)['state_dict'] for p in paths]
    out = {}
    for key, v in sds[-1].items():
        out[key] = (sum(s[key].float() for s in sds) / len(sds)).to(v.dtype) if v.is_floating_point() else v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('work_dir')
    p.add_argument('--out', help='default: <work_dir>/iter_swa.pth')
    args = p.parse_args()
    its = last_iters(args.work_dir)
    out = args.out or osp.join(args.work_dir, 'iter_swa.pth')
    torch.save({'state_dict': average([osp.join(args.work_dir, f'iter_{i}.pth') for i in its]),
                'meta': {'swa_iters': its}}, out)
    print(f'{out}: mean of iterations {its}')


if __name__ == '__main__':
    main()
