"""GT boxes of the per-crop baseline, from a 9-class intended-marking label."""
import numpy as np
from scipy.ndimage import binary_closing
from scipy.ndimage import label as cc_label

REMAP = np.array([0, 1, 2, 3, 4, 5, 8, 6, 7, 8], dtype=np.uint8)
ARROW, SLOW_DOWN, CROSSWALK, WHITE_LINE, YELLOW_LINE, TEXT, SPEED_BUMP, OTHERS = range(1, 9)
MIN_AREA, TEXT_CLOSING = 50, 20


def _iou(a, b):
    y1, x1, y2, x2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if y2 < y1 or x2 < x1:
        return 0
    inter = (y2 - y1) * (x2 - x1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def gt_boxes(lane9):
    """Boxes (class, y1, x1, y2, x2) from a 9-class label.

    One box covers all crosswalk components, text components are merged by closing, and
    overlapping line components (IoU >= 0.3) are merged. Components under MIN_AREA pixels are dropped.
    """
    boxes = []
    cw = lane9 == CROSSWALK
    if cw.sum() >= MIN_AREA:
        cc, n = cc_label(cw)
        kept = np.zeros_like(cw)
        for i in range(1, n + 1):
            if (cc == i).sum() >= MIN_AREA:
                kept |= cc == i
        if kept.any():
            ys, xs = np.where(kept)
            boxes.append((CROSSWALK, ys.min(), xs.min(), ys.max() + 1, xs.max() + 1))
    txt = lane9 == TEXT
    if txt.sum() >= MIN_AREA:
        cc, n = cc_label(binary_closing(txt, iterations=TEXT_CLOSING))
        for i in range(1, n + 1):
            if ((cc == i) & txt).sum() < MIN_AREA:
                continue
            ys, xs = np.where(cc == i)
            boxes.append((TEXT, ys.min(), xs.min(), ys.max() + 1, xs.max() + 1))
    for c in (ARROW, SLOW_DOWN, WHITE_LINE, YELLOW_LINE, SPEED_BUMP, OTHERS):
        cm = lane9 == c
        if cm.sum() < MIN_AREA:
            continue
        cc, n = cc_label(cm)
        bbs = []
        for i in range(1, n + 1):
            m = cc == i
            if m.sum() >= MIN_AREA:
                ys, xs = np.where(m)
                bbs.append([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1])
        if c in (WHITE_LINE, YELLOW_LINE) and len(bbs) > 1:
            merged, used = [], [False] * len(bbs)
            for i in range(len(bbs)):
                if used[i]:
                    continue
                cur = list(bbs[i])
                for j in range(i + 1, len(bbs)):
                    if not used[j] and _iou(cur, bbs[j]) >= 0.30:
                        cur = [min(cur[0], bbs[j][0]), min(cur[1], bbs[j][1]),
                               max(cur[2], bbs[j][2]), max(cur[3], bbs[j][3])]
                        used[j] = True
                used[i] = True
                merged.append(cur)
            bbs = merged
        boxes += [(c, *b) for b in bbs]
    return boxes


def square(y1, x1, y2, x2, h, w, pad):
    """Pad a box, make it square and keep it inside the h x w frame."""
    y1, x1, y2, x2 = max(0, y1 - pad), max(0, x1 - pad), min(h, y2 + pad), min(w, x2 + pad)
    side = max(y2 - y1, x2 - x1)
    cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
    y1 = max(0, cy - side // 2)
    y2 = min(h, y1 + side)
    y1 = max(0, y2 - side)
    x1 = max(0, cx - side // 2)
    x2 = min(w, x1 + side)
    x1 = max(0, x2 - side)
    return y1, x1, y2, x2
