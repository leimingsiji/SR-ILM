"""Five-class VisDrone scoring with integer rectangle-union coverage.

The ignore union is intersected with each query on a compressed grid. No
benchmark images, annotations or MATLAB source are included here.
"""
from collections import defaultdict
import numpy as np

CATEGORIES = (1, 4, 5, 6, 9)


# Convert zero-based tracking labels to one-based VisDrone task IDs.
def map_prediction_task_categories(predictions):
    keep = np.isin(predictions[:, 7], (0, 3, 4, 5, 8))
    rows = predictions[keep].copy()
    rows[:, 7] += 1
    return rows


def filter_ground_truth_after_drop_objects(rows):
    return rows[(rows[:, 1] > 0) & (rows[:, 6] == 1) & np.isin(rows[:, 7], CATEGORIES)]


def filter_canonical_task_classes_after_drop_objects(rows):
    return rows[np.isin(rows[:, 7], CATEGORIES)]


def union_in_query(boxes, x, y, right, bottom):
    # Cover the half-open rectangle [x,right) x [y,bottom) with disjoint slabs.
    pieces = []
    for a, b, c, d in boxes:
        left, top = max(x, a), max(y, b)
        end, base = min(right, c), min(bottom, d)
        if left < end and top < base:
            pieces.append((left, top, end, base))
    if not pieces:
        return 0
    # Merge vertical intervals within each slab so overlapping ignore regions count once.
    cuts = sorted({u for p in pieces for u in (p[0], p[2])})
    area = 0
    for lo, hi in zip(cuts, cuts[1:]):
        intervals = sorted((b, d) for a, b, c, d in pieces if a <= lo < c)
        previous = y
        for top, end in intervals:
            area += (hi-lo) * max(0, end-max(top, previous))
            previous = max(previous, end)
    return area


def drop_objects(detections, ground_truth, *, img_height, img_width):
    w, h = int(img_width), int(img_height)
    ignores = defaultdict(list)
    # An inclusive, one-based ignore rectangle starts at (a-1, b-1) on the
    # zero-based grid. The protocol excludes the first query row and column.
    for row in ground_truth[np.isin(ground_truth[:, 7], (0, 11))]:
        a, b, width, height = np.maximum(1, np.floor(row[2:6]+.5)).astype(int)
        ignores[int(row[0])].append((a-1, b-1, min(w, a+width), min(h, b+height)))
    rows = detections[~np.isin(detections[:, 7], (0, 11))]
    # Round only for coverage tests. Keep the original boxes for scoring.
    xywh = np.maximum(1, np.floor(rows[:, 2:6]+.5)).astype(np.int64)
    keep = np.ones(len(rows), dtype=bool)
    for i, frame in enumerate(rows[:, 0]):
        boxes = ignores.get(int(frame))
        if not boxes:
            continue
        x, y, width, height = map(int, xywh[i])
        x, y = min(w, x), min(h, y)
        covered = union_in_query(boxes, x, y, min(w, x+width), min(h, y+height))
        # Drop boxes whose ignore coverage reaches half the rounded box area.
        keep[i] = 2 * covered < width * height
    selected = rows[keep]
    return selected[np.argsort(selected[:, 0], kind='stable')]
