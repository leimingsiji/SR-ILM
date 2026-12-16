from collections import Counter
import numpy as np
import cv2

class Embed:

    def __init__(self, device, weights, config):
        import torch
        from fastreid.config import get_cfg
        from fastreid.modeling.meta_arch import build_model
        from fastreid.utils.checkpoint import Checkpointer
        self.device = torch.device(device)
        cfg = get_cfg()
        cfg.merge_from_file(str(config))
        cfg.merge_from_list(['MODEL.WEIGHTS', str(weights), 'MODEL.DEVICE', str(self.device)])
        cfg.MODEL.BACKBONE.PRETRAIN = False
        cfg.freeze()
        self.model = build_model(cfg).eval().float()
        Checkpointer(self.model).load(str(weights))

    # Keep reference crops first and current crops second throughout the batch.
    def run(self, items):
        import torch
        pics = []
        for im, box in items:
            h, w = im.shape[:2]
            x, y, ww, hh = box
            a, b, c, d = np.round([x, y, x + ww, y + hh]).astype(int)
            a, c = np.clip([a, c], 0, w)
            b, d = np.clip([b, d], 0, h)
            if c <= a or d <= b:
                return None
            pics.append(cv2.resize(cv2.cvtColor(im[b:d, a:c], cv2.COLOR_BGR2RGB), (128, 384)).transpose(2, 0, 1))
        tensor = torch.from_numpy(np.stack(pics)).to(device=self.device, dtype=torch.float32)
        # With unit-length embeddings, a dot product gives cosine similarity.
        with torch.inference_mode():
            return torch.nn.functional.normalize(self.model(tensor), dim=1).cpu().numpy()

def boxes_iou(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    zz = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    inter = np.maximum(zz, 0).prod(2)
    area = a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None, :] - inter
    return inter / np.maximum(area, 1e-12)

class Arbitration:

    def __init__(self, encoder):
        self.ref = {}
        self.mapped = {}
        self.enc = encoder
        self.last_pair = {}
        self.count = Counter()

    def step(self, t, rows, routes, path, readim, aux):
        ids = [int(x[1]) for x in rows]
        pool = [v for v in rows if routes[int(v[1])] == 'main' and v[6] >= 0.45]
        seen = set()
        if len(pool) > 1:
            xy = [v[2:6] for v in pool]
            mat = boxes_iou(xy, xy)
            np.fill_diagonal(mat, 0)
            cs = np.asarray([int(v[7]) for v in pool])
            # Only same-class pairs with a single mutual competitor qualify.
            good = (cs[:, None] == cs[None, :]) & (mat >= 0.1) & (mat <= 0.75)
            for i, j in zip(*np.where(np.triu(good, 1))):
                a, b = (int(pool[i][1]), int(pool[j][1]))
                # Contested observations must not replace reliable references.
                seen.update([a, b])
                if good[i].sum() != 1 or good[j].sum() != 1:
                    continue
                pair = tuple(sorted((a, b)))
                old = self.last_pair.get(pair, -1000)
                # Each new encounter restarts the 12-frame exclusion window.
                self.last_pair[pair] = t
                if t - old <= 12 or a not in self.ref or b not in self.ref:
                    continue
                if any((t - self.ref[u][0] > 12 for u in pair)):
                    continue
                self.count['eligible_pairs'] += 1
                det = aux()
                det = det[det[:, 5] == cs[i]]
                if len(det) < 2:
                    continue
                boxes = det[:, :4].copy()
                boxes[:, 2:] -= boxes[:, :2]
                ov = boxes_iou([xy[i], xy[j]], boxes)
                best = ov.argmax(1)
                # Both tracks need distinct, well-aligned auxiliary detections.
                if best[0] == best[1] or min(ov[0, best[0]], ov[1, best[1]]) < 0.7:
                    continue
                refs = [(self.ref[u][1], self.ref[u][2]) for u in (a, b)]
                im = readim()
                vec = self.enc.run([(cv2.imread(p), bb) for p, bb in refs] + [(im, boxes[k]) for k in best])
                if vec is None:
                    continue
                self.count['encoded_pairs'] += 1
                # Swap IDs only if the crossed similarity sum wins by the margin.
                M = vec[:2] @ vec[2:].T
                if M[0, 1] + M[1, 0] - M[0, 0] - M[1, 1] > 0.15:
                    self.mapped[a], self.mapped[b] = (self.mapped.get(b, b), self.mapped.get(a, a))
                    self.count['swaps'] += 1
        # Update references after comparison to avoid matching a crop to itself.
        for row in pool:
            u = int(row[1])
            if u not in seen and row[6] >= 0.65:
                self.ref[u] = (t, str(path), row[2:6])
        new = []
        rt = {}
        for v, u in zip(rows, ids):
            k = self.mapped.get(u, u)
            new.append([v[0], k, *v[2:]])
            rt[k] = routes[u]
        assert len(rt) == len(new)
        return (new, rt)
