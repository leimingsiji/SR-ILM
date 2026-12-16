from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.optimize import linear_sum_assignment

@dataclass
class StageResult:
    matched_pairs: list[tuple[int, int]]
    unmatched_tracks: list[int]
    unmatched_dets: list[int]

class ProgressiveMatcher:

    # Lifecycle supplies the published thresholds via ASSOCIATION.
    def __init__(self, cfg: dict | None=None) -> None:
        cfg = cfg or {}
        self.stage1_threshold = float(cfg.get('stage1_threshold', 0.35))
        self.stage2_threshold = float(cfg.get('stage2_threshold', 0.2))
        self.stage3_threshold = float(cfg.get('stage3_threshold', 0.18))

    @staticmethod
    def _match(track_indices: Sequence[int], det_indices: Sequence[int], qmat: np.ndarray, threshold: float) -> StageResult:
        track_indices = list(track_indices)
        det_indices = list(det_indices)
        if not track_indices or not det_indices:
            return StageResult([], track_indices, det_indices)
        scores = np.zeros((len(track_indices), len(det_indices)), dtype=float)
        for r, ti in enumerate(track_indices):
            for c, di in enumerate(det_indices):
                scores[r, c] = qmat[di, ti]
        # Maximize total score first, then reject assignments below the stage threshold.
        rows, cols = linear_sum_assignment(-scores)
        matches: list[tuple[int, int]] = []
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for r, c in zip(rows, cols):
            if scores[r, c] < threshold:
                continue
            ti = track_indices[int(r)]
            di = det_indices[int(c)]
            matches.append((ti, di))
            used_tracks.add(ti)
            used_dets.add(di)
        return StageResult(matches, [ti for ti in track_indices if ti not in used_tracks], [di for di in det_indices if di not in used_dets])

    def match(self, active_tracks, lost_tracks, dets, memories, qmat):
        qmat = np.asarray(qmat, dtype=float)
        active_indices = list(range(len(active_tracks)))
        det_indices = list(range(len(dets)))
        stage1 = self._match(active_indices, det_indices, qmat, self.stage1_threshold)
        matches = [('active', ti, di, 1) for ti, di in stage1.matched_pairs]
        unmatched_active = stage1.unmatched_tracks
        unmatched_dets = stage1.unmatched_dets
        # Retry only the unmatched rows and columns from the first pass.
        stage2 = self._match(unmatched_active, unmatched_dets, qmat, self.stage2_threshold)
        matches.extend((('active', ti, di, 2) for ti, di in stage2.matched_pairs))
        unmatched_active = stage2.unmatched_tracks
        unmatched_dets = stage2.unmatched_dets
        if lost_tracks:
            # Lost-track columns start after the active tracks in the shared score matrix.
            lost_offset_qmat = np.zeros((len(dets), len(lost_tracks)), dtype=float)
            for di in range(len(dets)):
                for li in range(len(lost_tracks)):
                    src_col = len(active_tracks) + li
                    lost_offset_qmat[di, li] = qmat[di, src_col] if src_col < qmat.shape[1] else 0.0
            stage3_local = self._match(range(len(lost_tracks)), unmatched_dets, lost_offset_qmat, self.stage3_threshold)
            matches.extend((('lost', li, di, 3) for li, di in stage3_local.matched_pairs))
            unmatched_lost = stage3_local.unmatched_tracks
            unmatched_dets = stage3_local.unmatched_dets
        else:
            stage3_local = StageResult([], list(range(len(lost_tracks))), unmatched_dets)
            unmatched_lost = stage3_local.unmatched_tracks
        return {'matches': matches, 'stage1': stage1, 'stage2': stage2, 'stage3': stage3_local, 'unmatched_active_tracks': unmatched_active, 'unmatched_lost_tracks': unmatched_lost, 'unmatched_dets': unmatched_dets}
