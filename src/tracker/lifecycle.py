from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np
import math
from scipy.optimize import linear_sum_assignment
from .progressive_matcher import ProgressiveMatcher
from .quality_score import build_quality_matrix, compute_detection_quality
from .track_memory import TrackMemory

# The measured box stays fixed between observations. The camera anchor can move.
@dataclass
class TrackState:
    track_id: int
    bbox_xywh: list[float]
    score: float
    class_id: int
    last_frame: int
    lost: int = 0
    image_size: tuple[int, int] | None = None
    vel_cx: float = 0.0
    vel_cy: float = 0.0
    confirmed_hits: int = 1
    birth_frame: int = 0
    tentative_origin: bool = False

# A tentative serial is local to the candidate pool. It is never a published ID.
@dataclass
class TentativeBirthState:
    candidate_serial: int
    bbox_xywh: list[float]
    score: float
    quality: float
    class_id: int
    first_frame: int
    last_observation_frame: int
    hit_frames: list[int]
    image_size: tuple[int, int] | None = None

def _iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1 = (float(a[0]) + float(a[2]), float(a[1]) + float(a[3]))
    bx1, by1 = (float(b[0]) + float(b[2]), float(b[1]) + float(b[3]))
    iw = max(0.0, min(ax1, bx1) - max(float(a[0]), float(b[0])))
    ih = max(0.0, min(ay1, by1) - max(float(a[1]), float(b[1])))
    inter = iw * ih
    ua = float(a[2]) * float(a[3]) + float(b[2]) * float(b[3]) - inter
    return inter / ua if ua > 0 else 0.0

# All four corners can define the enclosing box after rotation.
def _warp_xywh(M: 'np.ndarray', box: Sequence[float]) -> list[float]:
    x, y, width, height = [float(value) for value in box]
    corners = np.asarray([[x, y, 1.0], [x + width, y, 1.0], [x, y + height, 1.0], [x + width, y + height, 1.0]], dtype=float)
    warped = (M @ corners.T).T
    x_min = float(np.min(warped[:, 0]))
    x_max = float(np.max(warped[:, 0]))
    y_min = float(np.min(warped[:, 1]))
    y_max = float(np.max(warped[:, 1]))
    return [x_min, y_min, max(x_max - x_min, 1.0), max(y_max - y_min, 1.0)]

def _thresholded_linear_assignment(iou_matrix: 'np.ndarray', threshold: float) -> list[tuple[int, int]]:
    if iou_matrix.size == 0:
        return []
    # Mask weak edges before assignment when matching tentative candidates.
    eligible = np.where(iou_matrix >= float(threshold), iou_matrix, 0.0)
    rows, columns = linear_sum_assignment(-eligible)
    return [(int(row), int(column)) for row, column in zip(rows, columns) if eligible[int(row), int(column)] > 0.0]
QUALITY = {'alpha': 1.0, 'beta': 0.0, 'gamma': 0.6, 'bias': 0.0, 'motion_lambda': 0.5, 'tau_high': 0.65, 'new_track_thresh': 0.65, 'tau_buffer': 0.2, 'tau_update': 0.6, 'min_conf': 0.45, 'max_dets_per_frame': 80, 'use_scale_quality': False, 'use_motion_quality': True}
ASSOCIATION = {'stage1_threshold': 0.7, 'stage2_threshold': 0.42, 'stage3_threshold': 0.25}
CLASS_GROUPS = [[3, 4, 5, 8], [0, 1], [2, 6, 7, 9]]

class Lifecycle:

    def __init__(self):
        self.quality_cfg = QUALITY.copy()
        # Pass the Table 1 thresholds explicitly for active, retry and lost matching.
        self.matcher = ProgressiveMatcher(ASSOCIATION)
        self.class_group_lookup = {c: -(i + 2) for i, group in enumerate(CLASS_GROUPS) for c in group}
        self.gmc_warps = {}
        self.cam_anchor = {}
        self._duplicate_overlap_frames = {}
        self.tracks = []
        self.lost_tracks = []
        self.tentative_births = []
        self.memories = {}
        self.next_id = 1
        self._next_tentative_candidate_serial = 1
        self.tau_buffer = 0.2
        self.tau_update = 0.6
        self.new_track_thresh = 0.65
        self.min_conf = 0.45
        self.max_dets_per_frame = 80
        self.max_lost_age = 30
        self.tau_low = 0.1
        self.low_iou_thresh = 0.25
        self.low_seeded_confirmation_min_height = 24.0
        self.low_max_lost = 30
        self.tentative_quality_low = 0.45
        self.tentative_quality_high = 0.65
        self.tentative_confirmation_hits = 2
        self.tentative_window_frames = 3
        self.tentative_iou_threshold = 0.45
        self.owner_support_hits = 10
        self.tentative_confirmed_candidate_inherit_iou_threshold = 0.25
        self.duplicate_iou_threshold = 0.8
        self.duplicate_confirmation_hits = 2
        self.duplicate_window_frames = 3

    def _new_memory(self) -> TrackMemory:
        return TrackMemory(short_term_length=10, tau_update=self.tau_update)

    @staticmethod
    def _scale_consistency(det_bbox: Sequence[float], memory: TrackMemory | None) -> float:
        # Missing scale history leaves the pair score unchanged.
        if memory is None or memory.scale_log_area is None:
            return 1.0
        _, _, w, h = [float(v) for v in det_bbox]
        log_area = math.log(max(w * h, 1e-09))
        aspect = w / max(h, 1e-09)
        area_score = math.exp(-abs(log_area - float(memory.scale_log_area)))
        if memory.scale_aspect is None:
            aspect_score = 1.0
        else:
            aspect_score = math.exp(-abs(math.log(max(aspect, 1e-09) / max(float(memory.scale_aspect), 1e-09))))
        return float(0.5 + 0.5 * max(0.0, min(1.0, area_score * aspect_score)))

    def _apply_memory_consistency(self, qmat: np.ndarray, dets: Sequence[dict]) -> np.ndarray:
        if qmat.size == 0:
            return qmat
        # Matrix columns follow active tracks first, then lost tracks.
        states = self.tracks + self.lost_tracks
        adjusted = qmat.copy()
        for ti, state in enumerate(states):
            memory = self.memories.get(state.track_id)
            for di, det in enumerate(dets):
                adjusted[di, ti] *= self._scale_consistency(det['bbox_xywh'], memory)
        return adjusted

    def _apply_class_consistency(self, qmat: np.ndarray, dets: Sequence[dict]) -> np.ndarray:
        if qmat.size == 0:
            return qmat
        states = self.tracks + self.lost_tracks
        adjusted = qmat.copy()
        for det_index, det in enumerate(dets):
            det_class = int(det.get('class_id', -1))
            for track_index, state in enumerate(states):
                track_class = int(state.class_id)
                if det_class >= 0 and track_class >= 0 and (self._class_group(det_class) != self._class_group(track_class)):
                    adjusted[det_index, track_index] = 0.0
        return adjusted

    def _class_group(self, class_id: int) -> int:
        if class_id in self.class_group_lookup:
            return self.class_group_lookup[class_id]
        return class_id

    @staticmethod
    def _frame_id(frame) -> int:
        if isinstance(frame, Mapping):
            return int(frame.get('frame_id', 0))
        return int(frame)

    @staticmethod
    def _img_hw(frame, detections: Sequence[dict]) -> tuple[int, int]:
        if isinstance(frame, Mapping) and 'image_size' in frame:
            hw = frame['image_size']
            return (int(hw[0]), int(hw[1]))
        if detections and 'image_size' in detections[0]:
            hw = detections[0]['image_size']
            return (int(hw[0]), int(hw[1]))
        return (1, 1)

    def _quality_filter(self, detections: Sequence[dict], img_hw: tuple[int, int]) -> list[dict]:
        small_stats = self.quality_cfg.get('small_stats')
        kept: list[dict] = []
        for det in detections:
            if float(det.get('score', det.get('confidence', det.get('conf', 0.0)))) < self.min_conf:
                continue
            if det.get('bbox_xywh', [0, 0, 0, 0])[2] <= 0 or det.get('bbox_xywh', [0, 0, 0, 0])[3] <= 0:
                continue
            q = compute_detection_quality(det, img_hw, small_stats, self.quality_cfg)
            if q < self.tau_buffer:
                continue
            copied = dict(det)
            copied['quality'] = q
            copied['image_size'] = img_hw
            kept.append(copied)
        # Apply the detection cap after quality filtering.
        kept.sort(key=lambda d: float(d['quality']), reverse=True)
        return kept[:self.max_dets_per_frame]

    def _state_as_track(self, state: TrackState) -> dict:
        return {'bbox_xywh': state.bbox_xywh, 'score': state.score, 'class_id': state.class_id, 'image_size': state.image_size or (1, 1)}

    def _update_track(self, state: TrackState, det: dict, frame_id: int) -> None:
        dt = max(frame_id - state.last_frame, 1)
        old_cx = float(state.bbox_xywh[0]) + float(state.bbox_xywh[2]) / 2.0
        old_cy = float(state.bbox_xywh[1]) + float(state.bbox_xywh[3]) / 2.0
        new_cx = float(det['bbox_xywh'][0]) + float(det['bbox_xywh'][2]) / 2.0
        new_cy = float(det['bbox_xywh'][1]) + float(det['bbox_xywh'][3]) / 2.0
        state.vel_cx = (new_cx - old_cx) / dt
        state.vel_cy = (new_cy - old_cy) / dt
        state.bbox_xywh = [float(v) for v in det['bbox_xywh']]
        self.cam_anchor[state.track_id] = list(state.bbox_xywh)
        state.score = float(det.get('score', det.get('quality', 0.0)))
        state.class_id = int(det.get('class_id', 0))
        state.last_frame = frame_id
        state.lost = 0
        state.confirmed_hits += 1
        state.image_size = tuple(det.get('image_size', state.image_size or (1, 1)))
        if state.track_id in self.memories:
            self.memories[state.track_id].quality_gated_update(det, {'bbox_xywh': state.bbox_xywh}, float(det['quality']))

    def _low_conf_sustain(self, low_dets: list[dict], frame_id: int, matched_active: set[int], matched_lost: set[int]) -> set[int]:
        # Only unmatched identities can receive a low-score continuation.
        cand_act = [i for i, st in enumerate(self.tracks) if i not in matched_active and st.last_frame != frame_id]
        max_lost = self.low_max_lost
        cand_lost = [i for i, st in enumerate(self.lost_tracks) if i not in matched_lost and st.lost < max_lost]
        cand = [('active', i) for i in cand_act] + [('lost', i) for i in cand_lost]
        if not cand or not low_dets:
            return set()
        M = np.zeros((len(low_dets), len(cand)), dtype=float)
        for di, det in enumerate(low_dets):
            db = det['bbox_xywh']
            for ci, (kind, idx) in enumerate(cand):
                st = self.tracks[idx] if kind == 'active' else self.lost_tracks[idx]
                if self._class_group(int(det.get('class_id', -1))) != self._class_group(int(st.class_id)):
                    continue
                # Use the propagated anchor when available, otherwise the last measured box.
                if st.track_id in self.cam_anchor:
                    tb = self.cam_anchor[st.track_id]
                else:
                    tb = st.bbox_xywh
                M[di, ci] = _iou_xywh(db, tb)
        # Apply the IoU cutoff after the one-to-one assignment.
        rows, columns = linear_sum_assignment(-M)
        accepted = [(int(di), int(ci)) for di, ci in zip(rows, columns) if M[int(di), int(ci)] >= self.low_iou_thresh]
        self.observe_low(cand, M, accepted)
        for di, ci in accepted:
            kind, idx = cand[ci]
            det = low_dets[di]
            if kind == 'active':
                st = self.tracks[idx]
                matched_active.add(idx)
            else:
                st = self.lost_tracks[idx]
                matched_lost.add(idx)
                self.tracks.append(st)
            bbox = det['bbox_xywh']
            new_cx = float(bbox[0]) + float(bbox[2]) / 2.0
            new_cy = float(bbox[1]) + float(bbox[3]) / 2.0
            # A weak match resets the miss count without increasing confirmed support.
            st.bbox_xywh = [float(v) for v in det['bbox_xywh']]
            st.score = float(det.get('score', 0.0))
            st.class_id = int(det.get('class_id', st.class_id))
            st.last_frame = frame_id
            st.lost = 0
            self.cam_anchor[st.track_id] = list(st.bbox_xywh)
        # Reserve these detections so they cannot also confirm a candidate.
        return {int(di) for di, _ci in accepted}

    def _arbitrate_duplicates(self, frame_id: int) -> None:
        current = sorted((state for state in self.tracks if state.last_frame == frame_id), key=lambda state: state.track_id)
        live_ids = {state.track_id for state in self.tracks + self.lost_tracks}
        # Keep duplicate evidence only within the rolling three-frame window.
        window_start = frame_id - self.duplicate_window_frames + 1
        for pair in list(self._duplicate_overlap_frames):
            if pair[0] not in live_ids or pair[1] not in live_ids:
                self._duplicate_overlap_frames.pop(pair, None)
                continue
            kept = [value for value in self._duplicate_overlap_frames[pair] if value >= window_start]
            if kept:
                self._duplicate_overlap_frames[pair] = kept
            else:
                self._duplicate_overlap_frames.pop(pair, None)
        # Collect proposals before removing any track from a competing pair.
        proposals: dict[int, tuple[int, int, int]] = {}
        for left in range(len(current)):
            state_a = current[left]
            for right in range(left + 1, len(current)):
                state_b = current[right]
                if self._class_group(state_a.class_id) != self._class_group(state_b.class_id):
                    continue
                overlap = _iou_xywh(state_a.bbox_xywh, state_b.bbox_xywh)
                if overlap < self.duplicate_iou_threshold:
                    continue
                pair = tuple(sorted((state_a.track_id, state_b.track_id)))
                history = self._duplicate_overlap_frames.setdefault(pair, [])
                if not history or history[-1] != frame_id:
                    history.append(frame_id)
                # Rank by confirmed support. For equal support, check age and birth route.
                if state_a.birth_frame < state_b.birth_frame and state_a.confirmed_hits > state_b.confirmed_hits:
                    owner, duplicate = (state_a, state_b)
                elif state_b.birth_frame < state_a.birth_frame and state_b.confirmed_hits > state_a.confirmed_hits:
                    owner, duplicate = (state_b, state_a)
                elif state_a.birth_frame == state_b.birth_frame:
                    owner, duplicate = (min((state_a, state_b), key=lambda state: (-state.confirmed_hits, state.track_id)), max((state_a, state_b), key=lambda state: (-state.confirmed_hits, state.track_id)))
                elif state_a.birth_frame != state_b.birth_frame and state_a.confirmed_hits != state_b.confirmed_hits:
                    owner, duplicate = (min((state_a, state_b), key=lambda state: (-state.confirmed_hits, state.birth_frame, state.track_id)), max((state_a, state_b), key=lambda state: (-state.confirmed_hits, state.birth_frame, state.track_id)))
                elif state_a.birth_frame != state_b.birth_frame and state_a.confirmed_hits == state_b.confirmed_hits:
                    older, younger = (state_a, state_b) if state_a.birth_frame < state_b.birth_frame else (state_b, state_a)
                    if older.tentative_origin or not younger.tentative_origin:
                        continue
                    owner, duplicate = (older, younger)
                else:
                    continue
                # A qualifying owner can suppress a tentative-origin duplicate on the first overlap.
                confirmed_duplicate = bool(duplicate.tentative_origin and (not owner.tentative_origin or owner.confirmed_hits >= self.owner_support_hits))
                required_hits = 1 if confirmed_duplicate else self.duplicate_confirmation_hits
                if len(history) < required_hits:
                    continue
                owner_rank = (-owner.confirmed_hits, owner.birth_frame, owner.track_id)
                prior = proposals.get(duplicate.track_id)
                if prior is None or owner_rank < prior:
                    proposals[duplicate.track_id] = owner_rank
        if not proposals:
            return
        drop_ids = set(proposals)
        self.tracks = [state for state in self.tracks if state.track_id not in drop_ids]
        for track_id in drop_ids:
            self.memories.pop(track_id, None)
            self.cam_anchor.pop(track_id, None)
        for pair in list(self._duplicate_overlap_frames):
            if pair[0] in drop_ids or pair[1] in drop_ids:
                self._duplicate_overlap_frames.pop(pair, None)

    def _inherit_lost_owner_after_candidate_confirmation(self, candidate: TentativeBirthState, det: dict, frame_id: int) -> bool:
        eligible: list[tuple[float, int, int]] = []
        for index, state in enumerate(self.lost_tracks):
            anchor = self.cam_anchor.get(state.track_id)
            if anchor is None:
                continue
            if self._class_group(int(det.get('class_id', -1))) != self._class_group(state.class_id):
                continue
            overlap = _iou_xywh(det['bbox_xywh'], anchor)
            if overlap >= self.tentative_confirmed_candidate_inherit_iou_threshold:
                eligible.append((overlap, int(state.track_id), index))
        if not eligible:
            return False
        # Recover the lost ID with highest anchor IoU. Smaller IDs break ties.
        _overlap, _track_id, selected_index = min(eligible, key=lambda row: (-row[0], row[1]))
        state = self.lost_tracks.pop(selected_index)
        self._update_track(state, det, frame_id)
        self.tracks.append(state)
        return True

    def _advance_tentative_births(self, frame_id: int) -> None:
        if not self.tentative_births:
            return
        warp = self.gmc_warps.get(frame_id)
        if warp is None:
            return
        for candidate in self.tentative_births:
            candidate.bbox_xywh = _warp_xywh(warp, candidate.bbox_xywh)

    def _process_tentative_births(self, dets: list[dict], matched_dets: set[int], frame_id: int, img_hw: tuple[int, int], formal_owner_by_det: Mapping[int, int] | None=None, low_dets: list[dict] | None=None, matched_low_dets: set[int] | None=None) -> set[int]:
        # Expiry is measured from the first observation, even if a frame was missed.
        retained: list[TentativeBirthState] = []
        for candidate in self.tentative_births:
            if not frame_id - candidate.first_frame >= self.tentative_window_frames:
                retained.append(candidate)
        self.tentative_births = retained
        # Each primary match can absorb at most one redundant candidate.
        if self.tentative_births and matched_dets:
            formal_indices = sorted((int(index) for index in matched_dets))
            if formal_owner_by_det is None or any((index not in formal_owner_by_det for index in formal_indices)):
                raise RuntimeError('Formal ownership absorption requires explicit det-to-track mapping')
            ownership_iou = np.zeros((len(formal_indices), len(self.tentative_births)), dtype=float)
            for row, det_index in enumerate(formal_indices):
                det = dets[det_index]
                for column, candidate in enumerate(self.tentative_births):
                    if self._class_group(int(det.get('class_id', -1))) != self._class_group(candidate.class_id):
                        continue
                    ownership_iou[row, column] = _iou_xywh(det['bbox_xywh'], candidate.bbox_xywh)
            ownership_matches = _thresholded_linear_assignment(ownership_iou, self.tentative_iou_threshold)
            absorbed_columns: set[int] = set()
            for row, column in ownership_matches:
                absorbed_columns.add(column)
                candidate = self.tentative_births[column]
            if absorbed_columns:
                self.tentative_births = [candidate for column, candidate in enumerate(self.tentative_births) if column not in absorbed_columns]
        available = [di for di, det in enumerate(dets) if di not in matched_dets and float(det['quality']) >= self.tentative_quality_low]
        consumed: set[int] = set()
        matched_candidate_to_det: dict[int, int] = {}
        if self.tentative_births and available:
            iou_matrix = np.zeros((len(available), len(self.tentative_births)), dtype=float)
            for row, det_index in enumerate(available):
                det = dets[det_index]
                for column, candidate in enumerate(self.tentative_births):
                    if self._class_group(int(det.get('class_id', -1))) != self._class_group(candidate.class_id):
                        continue
                    iou_matrix[row, column] = _iou_xywh(det['bbox_xywh'], candidate.bbox_xywh)
            for row, column in _thresholded_linear_assignment(iou_matrix, self.tentative_iou_threshold):
                det_index = available[int(row)]
                matched_candidate_to_det[int(column)] = det_index
                consumed.add(det_index)
        # Low-score boxes may confirm existing candidates but cannot seed new ones.
        matched_candidate_to_low_det: dict[int, int] = {}
        if low_dets:
            unavailable_low = matched_low_dets or set()
            available_low = [index for index in range(len(low_dets)) if index not in unavailable_low]
            candidate_columns = [index for index in range(len(self.tentative_births)) if index not in matched_candidate_to_det]
            if available_low and candidate_columns:
                low_iou = np.zeros((len(available_low), len(candidate_columns)), dtype=float)
                low_raw_iou = np.zeros_like(low_iou)
                for row, low_index in enumerate(available_low):
                    det = low_dets[low_index]
                    for column, candidate_index in enumerate(candidate_columns):
                        candidate = self.tentative_births[candidate_index]
                        if self._class_group(int(det.get('class_id', -1))) != self._class_group(candidate.class_id):
                            continue
                        # Penalize score disagreement for matching. Keep raw IoU for ambiguity checks.
                        raw_overlap = _iou_xywh(det['bbox_xywh'], candidate.bbox_xywh)
                        low_raw_iou[row, column] = raw_overlap
                        affinity = raw_overlap
                        affinity -= abs(float(det.get('score', 0.0)) - float(candidate.score))
                        if affinity >= self.tentative_iou_threshold and float(det['bbox_xywh'][3]) < self.low_seeded_confirmation_min_height:
                            affinity = 0.0
                        low_iou[row, column] = max(affinity, 0.0)
                for row in range(low_raw_iou.shape[0]):
                    for column in range(low_raw_iou.shape[1]):
                        if low_iou[row, column] < self.tentative_iou_threshold:
                            continue
                        # Reject competing alternatives on either side of the proposed match.
                        row_alternatives = np.delete(low_raw_iou[row, :], column)
                        column_alternatives = np.delete(low_raw_iou[:, column], row)
                        row_second = float(np.max(row_alternatives)) if row_alternatives.size else 0.0
                        column_second = float(np.max(column_alternatives)) if column_alternatives.size else 0.0
                        if row_second >= self.low_iou_thresh or column_second >= self.low_iou_thresh:
                            low_iou[row, column] = 0.0
                for row, column in _thresholded_linear_assignment(low_iou, self.tentative_iou_threshold):
                    candidate_index = candidate_columns[int(column)]
                    low_index = available_low[int(row)]
                    matched_candidate_to_low_det[candidate_index] = low_index
        next_candidates: list[TentativeBirthState] = []
        for candidate_index, candidate in enumerate(self.tentative_births):
            det_index = matched_candidate_to_det.get(candidate_index)
            low_det_index = matched_candidate_to_low_det.get(candidate_index)
            if det_index is None and low_det_index is None:
                next_candidates.append(candidate)
                continue
            det = dets[det_index] if det_index is not None else low_dets[low_det_index]
            candidate.bbox_xywh = [float(v) for v in det['bbox_xywh']]
            candidate.score = float(det.get('score', det['quality']))
            candidate.quality = float(det['quality'])
            candidate.class_id = int(det.get('class_id', candidate.class_id))
            candidate.last_observation_frame = frame_id
            candidate.image_size = img_hw
            # Count distinct supporting frames within the confirmation window.
            if not candidate.hit_frames or candidate.hit_frames[-1] != frame_id:
                candidate.hit_frames.append(frame_id)
            if len(candidate.hit_frames) < self.tentative_confirmation_hits:
                next_candidates.append(candidate)
                continue
            # Try a lost ID before allocating a new one.
            if self._inherit_lost_owner_after_candidate_confirmation(candidate, det, frame_id):
                continue
            state = TrackState(track_id=self.next_id, bbox_xywh=list(candidate.bbox_xywh), score=candidate.score, class_id=candidate.class_id, last_frame=frame_id, image_size=img_hw, confirmed_hits=len(candidate.hit_frames), birth_frame=frame_id, tentative_origin=True)
            self.memories[state.track_id] = self._new_memory()
            self.memories[state.track_id].quality_gated_update(det, {'bbox_xywh': state.bbox_xywh}, float(det['quality']))
            self.cam_anchor[state.track_id] = list(state.bbox_xywh)
            self.tracks.append(state)
            self.next_id += 1
            confirmation_gap = frame_id - candidate.first_frame
        # Only unused mid-quality primary detections seed new candidates.
        for det_index in available:
            if det_index in consumed:
                continue
            det = dets[det_index]
            quality = float(det['quality'])
            if not self.tentative_quality_low <= quality < self.tentative_quality_high:
                continue
            next_candidates.append(TentativeBirthState(candidate_serial=self._next_tentative_candidate_serial, bbox_xywh=[float(v) for v in det['bbox_xywh']], score=float(det.get('score', quality)), quality=quality, class_id=int(det.get('class_id', 0)), first_frame=frame_id, last_observation_frame=frame_id, hit_frames=[frame_id], image_size=img_hw))
            self._next_tentative_candidate_serial += 1
        self.tentative_births = next_candidates
        return consumed

    def _formal_lost_limit(self, state: TrackState) -> int:
        return self.max_lost_age

    def _one_frame_gmc_coast_outputs(self, frame_id: int) -> list[tuple[int, int, list[float], float, int]]:
        # A first-miss projection neither refreshes the track nor adds a measured hit.
        if frame_id not in self.gmc_warps:
            return []
        outputs = [(frame_id, state.track_id, list(self.cam_anchor[state.track_id]), state.score, state.class_id) for state in self.lost_tracks if state.lost == 1 and state.confirmed_hits >= self.tentative_confirmation_hits and (state.track_id in self.cam_anchor)]
        return outputs

    def update(self, frame, detections):
        frame_id = self._frame_id(frame)
        img_hw = self._img_hw(frame, detections)
        Mw = self.gmc_warps.get(frame_id)
        # Advance anchors and tentative boxes into the current frame.
        if self.cam_anchor and Mw is not None:
            for tid in list(self.cam_anchor):
                self.cam_anchor[tid] = _warp_xywh(Mw, self.cam_anchor[tid])
        self._advance_tentative_births(frame_id)

        def _sc(d):
            return float(d.get('score', d.get('confidence', d.get('conf', 0.0))))
        raw = list(detections)
        raw_high = [d for d in raw if _sc(d) >= self.min_conf]
        low_pool = [dict(d) for d in raw if self.tau_low <= _sc(d) < self.min_conf and d.get('bbox_xywh', [0, 0, 0, 0])[2] > 0 and (d.get('bbox_xywh', [0, 0, 0, 0])[3] > 0)]
        small_stats = self.quality_cfg.get('small_stats')
        for det in low_pool:
            det['quality'] = compute_detection_quality(det, img_hw, small_stats, self.quality_cfg)
        dets = self._quality_filter(raw_high, img_hw)
        # Primary matching uses the last measured track boxes.
        all_tracks = [self._state_as_track(t) for t in self.tracks + self.lost_tracks]
        qmat = build_quality_matrix(dets, all_tracks, None, self.quality_cfg) if dets and all_tracks else np.zeros((len(dets), len(all_tracks)))
        qmat = self._apply_memory_consistency(qmat, dets)
        qmat = self._apply_class_consistency(qmat, dets)
        match_info = self.matcher.match(self.tracks, self.lost_tracks, dets, self.memories, qmat)
        matched_active: set[int] = set()
        matched_lost: set[int] = set()
        matched_dets: set[int] = set()
        formal_owner_by_det: dict[int, int] = {}
        for source, ti, di, _stage in match_info['matches']:
            if source == 'active':
                state = self.tracks[ti]
                matched_active.add(ti)
            else:
                state = self.lost_tracks[ti]
                matched_lost.add(ti)
                self.tracks.append(state)
            self._update_track(state, dets[di], frame_id)
            matched_dets.add(di)
            formal_owner_by_det[int(di)] = int(state.track_id)
        matched_low_dets: set[int] = set()
        if low_pool:
            matched_low_dets = self._low_conf_sustain(low_pool, frame_id, matched_active, matched_lost)
        # Age unmatched identities once, skipping lost tracks already reactivated.
        new_lost: list[TrackState] = []
        remaining_active: list[TrackState] = []
        for idx, state in enumerate(self.tracks):
            if state.last_frame == frame_id:
                remaining_active.append(state)
                continue
            state.lost += 1
            lost_limit = self._formal_lost_limit(state)
            if state.lost <= lost_limit:
                new_lost.append(state)
            else:
                self.cam_anchor.pop(state.track_id, None)
        self.tracks = remaining_active
        for idx, state in enumerate(self.lost_tracks):
            if idx in matched_lost:
                continue
            state.lost += 1
            lost_limit = self._formal_lost_limit(state)
            if state.lost <= lost_limit:
                new_lost.append(state)
            else:
                self.cam_anchor.pop(state.track_id, None)
        self.lost_tracks = new_lost
        # Process candidate confirmations before direct births can claim the same detection.
        matched_dets.update(self._process_tentative_births(dets, matched_dets, frame_id, img_hw, formal_owner_by_det, low_pool, matched_low_dets))
        for di, det in enumerate(dets):
            if di in matched_dets or float(det['quality']) < self.new_track_thresh:
                continue
            state = TrackState(track_id=self.next_id, bbox_xywh=[float(v) for v in det['bbox_xywh']], score=float(det.get('score', det['quality'])), class_id=int(det.get('class_id', 0)), last_frame=frame_id, image_size=img_hw, birth_frame=frame_id)
            self.memories[state.track_id] = self._new_memory()
            self.memories[state.track_id].quality_gated_update(det, {'bbox_xywh': state.bbox_xywh}, float(det['quality']))
            self.cam_anchor[state.track_id] = list(state.bbox_xywh)
            self.tracks.append(state)
            self.next_id += 1
        # Resolve duplicates before adding eligible projections to the output.
        self._arbitrate_duplicates(frame_id)
        outputs = [(frame_id, t.track_id, t.bbox_xywh, t.score, t.class_id) for t in self.tracks if t.last_frame == frame_id]
        outputs.extend(self._one_frame_gmc_coast_outputs(frame_id))
        return outputs
