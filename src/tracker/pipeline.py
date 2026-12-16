from collections import Counter
import numpy as np
from .lifecycle import Lifecycle
from .readout import VehicleCenter, align, mot_row, prob, scale_vector
# Record low-score competitors before the lifecycle updates their states.
def observe_low(self, candidates, matrix, accepted):
    states = [(self.tracks if kind == 'active' else self.lost_tracks)[j] for kind, j in candidates]
    for di, ci in accepted:
        u = states[ci].track_id
        self.routes[u] = 'low'
        if int(states[ci].class_id) != 0:
            continue
        others = [j for j in np.flatnonzero(matrix[di] >= self.low_iou_thresh) if j != ci]
        b = max(others, key=lambda j: matrix[di, j]) if others else None
        # Store the feasible count, rival support flag, assigned IoU and best rival IoU.
        self.edge[u] = (len(others) + 1, int(b is not None and self.hits.get(states[b].track_id, 0) > 0), float(matrix[di, ci]), float(matrix[di, b]) if b is not None else 0.0)

class ObservedLifecycle(Lifecycle):
    observe_low = observe_low

    def _update_track(self, state, det, *a, **kw):
        self.routes[state.track_id] = 'main'
        return super()._update_track(state, det, *a, **kw)

    def _one_frame_gmc_coast_outputs(self, *a, **kw):
        rr = super()._one_frame_gmc_coast_outputs(*a, **kw)
        for row in rr:
            self.routes[row[1]] = 'projection'
        return rr

    def _inherit_lost_owner_after_candidate_confirmation(self, *a, **kw):
        # Recovery also calls _update_track, so replace its provisional primary label.
        ok = super()._inherit_lost_owner_after_candidate_confirmation(*a, **kw)
        if ok:
            self.routes[self.tracks[-1].track_id] = 'recover'
        return ok

class Pipeline:
    def __init__(self, domain, gated, readouts):
        self.domain = domain
        self.gated = gated
        self.readouts = readouts
        self.tr = ObservedLifecycle()
        self.gm = {}
        self.tr.hits = Counter()
        self.real = Counter()
        self.last = {}
        self.streak = {}
        self.wait = set()
        self.inside = {}
        self.geometry = VehicleCenter(self.gm, readouts) if domain == 'uav' and gated else None

    def step(self, fr, M):
        t = int(fr['frame_id'])
        h, w = fr['image_size']
        tr = self.tr
        if M is not None:
            self.gm[str(t)] = M
            tr.gmc_warps[t] = np.asarray(M)
        # Routes and competition features belong to the current frame only.
        tr.routes = {}
        tr.edge = {}
        ds = fr['detections']
        rr = tr.update(dict(frame_id=t, image_size=(h, w)), ds)
        states = {z.track_id: z for z in tr.tracks}
        out = []
        routes = {}
        for rec in rr:
            _, u, (x, y, bw, bh), score, c = rec
            route = tr.routes.get(u)
            # Births have no preceding match event. Use the track's origin to distinguish them.
            if route is None:
                route = 'candidate_new' if states[u].tentative_origin else 'direct'
            rt = route != 'projection'
            edge_x = x <= 1 or x + bw >= w - 1
            edge_y = y <= 1 or y + bh >= h - 1
            emit = True
            if self.gated:
                # Delay a weak boundary birth until a reliable or interior measurement arrives.
                if route == 'candidate_new' and (edge_x or edge_y) and (score < 0.65):
                    self.wait.add(u)
                if rt and (score >= 0.65 or not (edge_x or edge_y)):
                    self.wait.discard(u)
                if u in self.wait:
                    emit = False
                # Compare the clipped dimension with the last reliable interior observation.
                if route in ('main', 'low') and u in self.inside:
                    aw, ah = self.inside[u]
                    if edge_x and bw <= aw / 2 or (edge_y and bh <= ah / 2):
                        emit = False
            last_n, st = self.streak.get(u, (-2, 0))
            st = (st + 1 if last_n == t - 1 else 1) if route == 'low' else 0
            # Only low-score pedestrian continuations use the frozen rejection forest.
            if self.gated and (route == 'low') and (c == 0):
                f, o, a, b = tr.edge.get(u, (0, 0, 0, 0))
                last = self.last.get(u)
                vec = scale_vector(dict(score=score, high_count=tr.hits[u], real_count=self.real[u], high_age=t - last if last is not None else -1, low_streak=st, feasible=f, other_high=o, assigned=a, best_other=b, w=bw, h=bh))
                if np.mean([prob(tree, vec) for tree in self.readouts['pedestrian_forest']]) >= 0.6:
                    emit = False
            # Keep observation history even if this row is suppressed.
            self.streak[u] = (t, st)
            if rt:
                self.real[u] += 1
            if rt and score >= 0.65:
                self.last[u] = t
                tr.hits[u] += 1
                if not (edge_x or edge_y):
                    self.inside[u] = (bw, bh)
            if not emit:
                continue
            ln = align(rec, self.readouts['shape'], w, h, not rt) if self.domain == 'vis' and self.gated else mot_row(rec)
            out.append(list(map(float, ln.split(','))))
            routes[u] = route
        # UAVDT center correction checks overlap against all surviving vehicle boxes.
        if self.geometry and self.gated:
            out = self.geometry.step(t, (h, w), out, routes)
        return (out, routes)

def formatrow(v):
    return ','.join([str(int(v[0])), str(int(v[1])), *[f'{x:.3f}' for x in v[2:6]], f'{v[6]:.6f}', str(int(v[7])), str(int(v[8])), str(int(v[9]))])
