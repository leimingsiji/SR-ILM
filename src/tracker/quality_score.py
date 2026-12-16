from __future__ import annotations
import math
from typing import Any, Mapping, Sequence
import numpy as np
EPS = 1e-09

def _cfg_get(cfg: Mapping[str, Any] | None, key: str, default: float) -> float:
    if cfg is None:
        return default
    return float(cfg.get(key, default))

def _bbox_xywh(obj: Mapping[str, Any] | Any) -> list[float]:
    if isinstance(obj, Mapping):
        if 'bbox_xywh' in obj:
            return [float(v) for v in obj['bbox_xywh']]
        if 'bbox' in obj:
            return [float(v) for v in obj['bbox']]
        if 'bbox_xyxy' in obj:
            x1, y1, x2, y2 = [float(v) for v in obj['bbox_xyxy']]
            return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
    for name in ('bbox_xywh', 'bbox', 'pred_bbox_xywh'):
        if hasattr(obj, name):
            return [float(v) for v in getattr(obj, name)]
    raise KeyError(f'Cannot extract xywh bbox from {obj!r}')

def _score(det: Mapping[str, Any]) -> float:
    return float(det.get('score', det.get('confidence', det.get('conf', 0.0))))

def _logit(x: float) -> float:
    # Keep the logit finite at confidence values of 0 and 1.
    x = min(max(float(x), 1e-06), 1.0 - 1e-06)
    return math.log(x / (1.0 - x))

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)

def iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    ax2, ay2 = (ax + max(0.0, aw), ay + max(0.0, ah))
    bx2, by2 = (bx + max(0.0, bw), by + max(0.0, bh))
    ix1, iy1 = (max(ax, bx), max(ay, by))
    ix2, iy2 = (min(ax2, bx2), min(ay2, by2))
    iw, ih = (max(0.0, ix2 - ix1), max(0.0, iy2 - iy1))
    inter = iw * ih
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return 0.0 if union <= 0.0 else inter / union

def compute_detection_quality(det, img_hw, small_stats, cfg) -> float:
    conf = min(max(_score(det), 1e-06), 1.0 - 1e-06)
    return float(_sigmoid(_logit(conf)))

def compute_motion_consistency(det, track, cmc_state=None, cfg=None) -> float:
    det_box = _bbox_xywh(det)
    trk_box = _bbox_xywh(track)
    iou = iou_xywh(det_box, trk_box)
    dcx = det_box[0] + det_box[2] / 2.0
    dcy = det_box[1] + det_box[3] / 2.0
    tcx = trk_box[0] + trk_box[2] / 2.0
    tcy = trk_box[1] + trk_box[3] / 2.0
    # Normalize center distance by the square root of the track area.
    scale = math.sqrt(max(trk_box[2] * trk_box[3], 1.0))
    dist = math.sqrt((dcx - tcx) ** 2 + (dcy - tcy) ** 2) / scale
    motion_score = math.exp(-0.5 * dist * dist)
    lam = _cfg_get(cfg, 'motion_lambda', 0.5)
    return float(lam * motion_score + (1.0 - lam) * iou)

# Lifecycle applies scale consistency and class compatibility to this base score.
def compute_pair_quality(det, track, cmc_state, cfg) -> float:
    q_det = compute_detection_quality(det, None, None, cfg)
    motion = compute_motion_consistency(det, track, cmc_state, cfg)
    gamma = _cfg_get(cfg, 'gamma', 0.6)
    return float(q_det ** gamma * max(motion, EPS) ** (1.0 - gamma))

# Rows index detections and columns index tracks.
def build_quality_matrix(dets, tracks, cmc_state, cfg) -> np.ndarray:
    mat = np.zeros((len(dets), len(tracks)), dtype=float)
    for di, det in enumerate(dets):
        for ti, track in enumerate(tracks):
            mat[di, ti] = compute_pair_quality(det, track, cmc_state, cfg)
    return mat
