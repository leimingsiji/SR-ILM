from __future__ import annotations
import math
import numpy as np

CARS = {3, 4, 5, 8}

def mot_row(row: tuple[int, int, list[float], float, int]) -> str:
    frame_id, track_id, bbox, score, class_id = row
    x, y, w, h = bbox
    return f'{frame_id},{track_id},{x:.3f},{y:.3f},{w:.3f},{h:.3f},{score:.6f},{class_id},-1,-1'

def align(row, rule, W, H, projected):
    ln = mot_row(row)
    # Keep the propagated geometry of projected boxes.
    if projected:
        return ln
    cells = ln.split(',')
    x, y, w, h = map(float, cells[2:6])
    # Choose the fitted scale pair by class and area bin at output precision.
    key = cells[7] + '_' + str(int(w * h >= 1024))
    coeff = rule.get(key)
    if coeff:
        ww = w * coeff[0]
        hh = h * coeff[1]
        # Rescale about the measured center and reject boxes that leave the image.
        xx = x + (w - ww) / 2
        yy = y + (h - hh) / 2
        if 0 <= xx and xx + ww <= W and (0 <= yy) and (yy + hh <= H):
            cells[2:6] = [f'{v:.3f}' for v in (xx, yy, ww, hh)]
    return ','.join(cells)

def center(b):
    return b[:2] + 0.5 * b[2:]

def overlap(b, arr):
    if not len(arr):
        return np.empty(0)
    lo = np.maximum(arr[:, :2], b[:2])
    hi = np.minimum(arr[:, :2] + arr[:, 2:], b[:2] + b[2:])
    ins = np.maximum(hi - lo, 0.0).prod(1)
    return ins / np.maximum(1e-09, arr[:, 2:].prod(1) + np.prod(b[2:]) - ins)

def box(r, offset, other):
    b = np.array(r['box'])
    p = b.copy()
    # Convert the predicted fractional shift to a pixel offset.
    p[:2] += np.clip(offset, -0.25, 0.25) * b[2:]
    h, w = r['hw']
    if np.any(p[:2] < 0) or p[0] + p[2] > w or p[1] + p[3] > h:
        return b
    p = np.round(p, 3)
    # Reject a correction that loses self-overlap or creates a competing overlap.
    if overlap(b, p[None, :])[0] < 0.5 or (len(other) and overlap(p, other).max() >= 0.5):
        return b
    return p

def center_measurements(s, pub, raw, gm, routes, sizes, minimum_score):
    records = []
    refs = {}
    old = {}
    batch = (yield None)
    while True:
        t, ids, tags = batch
        h, w = sizes[t]
        cars = {int(v[1]): v for v in pub[t] if int(v[7]) in CARS}
        keys = list(cars)
        rects = np.asarray([cars[k][2:6] for k in keys], float).reshape(-1, 4)
        refs[t] = (np.array(keys, int), rects)
        aff = gm.get(str(t))
        m = np.vstack([np.asarray(aff).reshape(2, 3), [0, 0, 1]]) if aff is not None else None
        valid = m is not None and np.isfinite(m).all() and (abs(np.linalg.det(m[:2, :2])) > 1e-06)
        new = {}
        for u, r in zip(ids, raw[t], strict=True):
            u = int(u)
            k = int(r[1])
            c = int(r[7])
            token = (u, k, c)
            if k not in cars or c not in CARS or tags[u] != 'main' or (r[6] < minimum_score):
                continue
            # Map previous centers into the current frame before computing displacement.
            hist = [(f, m @ p) for f, p in old.get(token, []) if t - f <= 2] if valid else []
            new[token] = hist[-1:] + [(t, np.r_[center(np.array(r[2:6])), 1.0])]
            # Require three consecutive primary measurements of the same ID and class.
            if len(hist) != 2 or [f for f, _ in hist] != [t - 2, t - 1]:
                continue
            b = np.asarray(cars[k][2:6])
            cx = center(b)
            if np.any(b[:2] < 0) or b[0] + b[2] > w or b[1] + b[3] > h or (min(b[2:]) <= 0):
                continue
            # The overlap vector includes the current vehicle itself.
            if np.count_nonzero(overlap(b, rects) >= 0.5) > 1:
                continue
            # Compare the observed center with a constant-velocity extrapolation.
            vel = hist[1][1][:2] - hist[0][1][:2]
            resid = (hist[1][1][:2] + vel - cx) / b[2:]
            records.append(dict(s=s, t=t, k=k, u=u, hw=[h, w], box=b.tolist(), geom=[float(r[6]), cx[0] / w, cx[1] / h, np.log(b[2] / w), np.log(b[3] / h), *resid, *vel / b[2:]]))
        old = new
        batch = (yield (records, refs))
        records.clear()
        refs.clear()

def edits(rows, refs, params):
    if not rows:
        return {}
    n = len(params['mean'])
    x = np.array([r['geom'][:n] for r in rows])
    # Apply the normalization and two-axis coefficients stored together in the JSON.
    pred = (x - np.array(params['mean'])) / params['scale'] @ np.array(params['coef']).T + params['bias']
    actions = {}
    for r, off in zip(rows, pred, strict=True):
        t, k = (r['t'], r['k'])
        ids, allboxes = refs[t]
        b = box(r, off, allboxes[ids != k])
        v = [format(z, '.3f') for z in b]
        if v != [format(z, '.3f') for z in r['box']]:
            actions[t, k] = v
    return actions

class VehicleCenter:

    def __init__(self, gm, readouts):
        self.readouts = readouts
        self.pub = {}
        self.raw = {}
        self.sz = {}
        self.roles = {}
        self.gm = gm
        args = ('', self.pub, self.raw, gm, None, self.sz)
        # The two histories use different score requirements for primary observations.
        self.strong = center_measurements(*args, minimum_score=0.65)
        self.flex = center_measurements(*args, minimum_score=float('-inf'))
        next(self.strong)
        next(self.flex)

    def step(self, t, hw, rows, rt):
        ids = [int(v[1]) for v in rows]
        self.roles[t] = {int(v[1]): v[6] >= 0.65 for v in rows if rt[int(v[1])] == 'main'}
        for book in [self.raw, self.pub, self.sz, self.roles]:
            book.pop(t - 3, None)
        self.raw[t] = rows
        self.sz[t] = hw
        out = rows
        for label, gen in [('temporal', self.strong), ('variable', self.flex)]:
            self.pub[t] = out
            rec, refs = gen.send((t, ids, rt))
            # Skip the variable-score model if either adjacent pair has two strong observations.
            if label == 'variable':
                rec = [r for r in rec if not (self.roles[t - 2][r['k']] and self.roles[t - 1][r['k']] or (self.roles[t - 1][r['k']] and self.roles[t][r['k']]))]
            acts = edits(rec, refs, self.readouts[label])
            if acts:
                out = [v[:2] + list(map(float, acts[t, int(v[1])])) + v[6:] if (t, int(v[1])) in acts else v for v in out]
        return out

# Keep this feature order aligned with the frozen tree indices.
def vector(r):
    return [float(r['score']), math.log1p(int(r['high_count'])),math.log1p(int(r['real_count'])),float(r['high_age']),math.log1p(int(r['low_streak'])),float(r['feasible']),float(r['other_high']),float(r['assigned']),float(r['assigned'])-float(r['best_other'])]


def scale_vector(r):
    return vector(r) + [math.log(max(float(r['w']) * float(r['h']), 1e-08)) / 2]

# Split nodes store feature, cutoff and two children. Leaves hold rejection probability.
def prob(tree, x):
    while len(tree) > 1:
        tree = tree[2] if x[tree[0]] <= tree[1] else tree[3]
    return tree[0]
