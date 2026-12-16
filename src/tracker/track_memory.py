from __future__ import annotations
import math
from collections import deque
from typing import Any, Mapping, Sequence
import numpy as np

def _bbox_xywh(obj: Mapping[str, Any] | Any) -> list[float]:
    if isinstance(obj, Mapping):
        if 'bbox_xywh' in obj:
            return [float(v) for v in obj['bbox_xywh']]
        if 'bbox' in obj:
            return [float(v) for v in obj['bbox']]
    for name in ('bbox_xywh', 'bbox'):
        if hasattr(obj, name):
            return [float(v) for v in getattr(obj, name)]
    raise KeyError(f'Cannot extract bbox from {obj!r}')

def _center(bbox: Sequence[float]) -> tuple[float, float]:
    x, y, w, h = [float(v) for v in bbox]
    return (x + w / 2.0, y + h / 2.0)

class TrackMemory:

    def __init__(self, short_term_length=10, tau_update=0.6) -> None:
        self.short_term = deque(maxlen=short_term_length)
        self.tau_update = tau_update
        self.scale_log_area = None
        self.scale_aspect = None

    def update_short_term(self, track_state, quality):
        bbox = _bbox_xywh(track_state)
        center = _center(bbox)
        # The first observation initializes the center with zero displacement.
        prev_center = self.short_term[-1]['center'] if self.short_term else center
        velocity = (center[0] - prev_center[0], center[1] - prev_center[1])
        record = {'bbox': bbox, 'center': center, 'velocity': velocity, 'scale': max(bbox[2] * bbox[3], 0.0), 'quality': float(quality), 'covariance': getattr(track_state, 'covariance', None) if not isinstance(track_state, Mapping) else track_state.get('covariance')}
        self.short_term.append(record)
        return record

    def update_scale(self, bbox, quality):
        # The published update threshold gives a minimum quality of 0.30 for scale memory.
        if float(quality) < max(0.2, self.tau_update * 0.5):
            return False
        x, y, w, h = [float(v) for v in bbox]
        area = max(w * h, 1e-09)
        aspect = w / max(h, 1e-09)
        log_area = math.log(area)
        # Smooth log area and aspect ratio separately for each identity.
        if self.scale_log_area is None:
            self.scale_log_area = log_area
            self.scale_aspect = aspect
        else:
            self.scale_log_area = 0.9 * self.scale_log_area + 0.1 * log_area
            self.scale_aspect = 0.9 * float(self.scale_aspect) + 0.1 * aspect
        return True

    def quality_gated_update(self, det, track_state, quality):
        bbox = _bbox_xywh(det if det is not None else track_state)
        self.update_short_term(track_state, quality)
        self.update_scale(bbox, quality)
