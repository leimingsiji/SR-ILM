"""Dataset-specific annotation selection and pooled TrackEval metrics."""
from collections import defaultdict
from pathlib import Path
import numpy as np


def _read(path, min_cols, exact=False):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not path.read_bytes().strip():
        return np.empty((0, min_cols))
    rows = np.loadtxt(path, delimiter=",", ndmin=2, encoding="utf-8-sig")
    if rows.shape[1] < min_cols or (exact and rows.shape[1] != min_cols) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid row in {path}")
    return rows


def _one(paths, label):
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(f"{label}: searched " + ", ".join(map(str, paths)))


def _uavdt(root, annotations, seq, pred):
    dirs = [annotations] if annotations else [root / "UAV-benchmark-MOTD_v1.0/GT", root / "GT", root]
    mot = root / seq / "gt/gt.txt"
    # Converted MOT annotations take precedence over the native UAVDT files.
    if mot.is_file():
        gt = _read(mot, 8)
        gt = gt[(gt[:, 1] > 0) & (gt[:, 6] > 0) & np.isin(gt[:, 7], [1, 2, 3])]
    else:
        path = _one([d / (seq + "_gt_whole.txt") for d in dirs], "UAVDT annotations")
        raw = _read(path, 9)
        gt = raw[(raw[:, 1] > 0) & np.isin(raw[:, 8], [1, 2, 3])]
    ignore = _read(_one([d / (seq + "_gt_ignore.txt") for d in dirs], "UAVDT ignore regions"), 6)
    regions = defaultdict(list)
    for row in ignore:
        regions[int(row[0])].append(row[2:6])
    accepted = []
    # UAVDT excludes strictly enclosed predictions. Edge contact alone does not qualify.
    for row in pred[np.isin(pred[:, 7], [3, 4, 5, 8])]:
        x, y, w, h = row[2:6]
        if not any(x > gx and y > gy and x + w < gx + gw and y + h < gy + gh
                   for gx, gy, gw, gh in regions[int(row[0])]):
            accepted.append(row)
    return gt, np.asarray(accepted).reshape(-1, 10)


def _visdrone(root, annotations, seq, pred, shape):
    from visdrone_preprocess import (drop_objects, filter_canonical_task_classes_after_drop_objects,
                                     filter_ground_truth_after_drop_objects, map_prediction_task_categories)
    raw = _read((annotations or root / "annotations") / (seq + ".txt"), 10, exact=True)
    pred = map_prediction_task_categories(pred)
    # Tag rows so GT and predictions can be separated after joint ignore filtering.
    both = np.concatenate((raw, pred))
    both[:, 9] = np.arange(len(both))
    surviving = drop_objects(both, raw, img_height=shape[0], img_width=shape[1])
    keep = np.zeros(len(both), dtype=bool)
    keep[surviving[:, 9].astype(int)] = True
    return (filter_ground_truth_after_drop_objects(raw[keep[:len(raw)]]),
            filter_canonical_task_classes_after_drop_objects(pred[keep[len(raw):]]))


def _trackeval():
    # NumPy removed these names after the pinned TrackEval revision.
    for name, typ in (("int", int), ("float", float), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    import trackeval
    return trackeval


def measures():
    m = _trackeval().metrics
    # The 0.5 IoU threshold applies to Identity and CLEAR. HOTA uses its own threshold grid.
    options = {"THRESHOLD": .5, "PRINT_CONFIG": False}
    return {"HOTA": m.HOTA(), "Identity": m.Identity(options), "CLEAR": m.CLEAR(options)}


def _check(rows, frames, name):
    keys = rows[:, :2]
    if len(rows) and (np.any(keys != np.floor(keys)) or np.any(keys[:, 0] < 1)
                      or np.any(keys[:, 0] > frames) or np.any(keys[:, 1] < 1)
                      or np.any(rows[:, 4:6] <= 0) or len(np.unique(keys, axis=0)) != len(rows)):
        raise ValueError(f"Invalid frame, identity or geometry in {name}")


# Remap GT and prediction IDs independently within each video.
def _group(rows):
    groups = defaultdict(list)
    ids = {value: i for i, value in enumerate(np.unique(rows[:, 1]))}
    for row in rows:
        groups[int(row[0])].append(row)
    return ids, groups


def score_sequence(metrics, args, entry, tracks, shape):
    _trackeval()
    from trackeval.datasets._base_dataset import _BaseDataset
    seq, frames = entry["sequence"], entry["frames"]
    pred = _read(Path(tracks), 10, exact=True)
    _check(pred, frames, tracks)
    if args.dataset == "VisDrone":
        gt, pred = _visdrone(args.data_root, args.annotations, seq, pred, shape)
    else:
        gt, pred = _uavdt(args.data_root, args.annotations, seq, pred)
    _check(gt, frames, seq)
    # Check the denominator after applying the dataset's ignore and class rules.
    if len(gt) != entry["eligible_GT"]:
        raise ValueError(f"{seq}: eligible GT {len(gt)} differs from membership {entry['eligible_GT']}")
    gt_ids, gt_rows = _group(gt)
    pr_ids, pr_rows = _group(pred)
    data = dict(gt_ids=[], tracker_ids=[], similarity_scores=[], num_gt_ids=len(gt_ids),
                num_tracker_ids=len(pr_ids), num_gt_dets=len(gt), num_tracker_dets=len(pred),
                num_timesteps=frames)
    # Include empty frames to preserve the complete timeline.
    for t in range(1, frames + 1):
        a = np.asarray(gt_rows[t]).reshape(-1, gt.shape[1])
        b = np.asarray(pr_rows[t]).reshape(-1, pred.shape[1])
        data["gt_ids"].append(np.asarray([gt_ids[k] for k in a[:, 1]], dtype=int))
        data["tracker_ids"].append(np.asarray([pr_ids[k] for k in b[:, 1]], dtype=int))
        data["similarity_scores"].append(_BaseDataset._calculate_box_ious(a[:, 2:6], b[:, 2:6]))
    return {name: metric.eval_sequence(data) for name, metric in metrics.items()}


# Use each metric's own sequence combiner instead of averaging video scores.
def pooled(metrics, results):
    return {k: m.combine_sequences({s: r[k] for s, r in results.items()}) for k, m in metrics.items()}


def summary(result):
    hota, clear, identity = result["HOTA"], result["CLEAR"], result["Identity"]
    values = {k: float(np.mean(hota[k]) * 100) for k in ("HOTA", "AssA", "DetA", "LocA")}
    values.update(IDF1=float(identity["IDF1"] * 100), MOTA=float(clear["MOTA"] * 100))
    for key, field in (("TP", "CLR_TP"), ("FP", "CLR_FP"), ("FN", "CLR_FN"),
                       ("IDSW", "IDSW"), ("Frag", "Frag")):
        values[key] = int(clear[field])
    values["errors"] = values["FP"] + values["FN"] + values["IDSW"]
    values["GT"] = values["TP"] + values["FN"]
    return values
