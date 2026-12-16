"""Evaluate SR-ILM and Core on the official split, optionally with appearance."""
import csv
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from run_timing import keep_visible_devices
from score_tracks import measures, pooled, score_sequence, summary
from tracker.motion import CameraMotion
from tracker.pipeline import Pipeline
from video_input import SCOPES, frame_paths, frames, mot_text, parser, setup, split_entries

METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN")


def record(index, image, boxes):
    items = []
    for x, y, right, bottom, score, category in boxes.astype(float).tolist():
        items.append(dict(bbox_xyxy=[x, y, right, bottom],
                          bbox_xywh=[x, y, max(0., right-x), max(0., bottom-y)],
                          score=score, class_id=int(category)))
    return dict(frame_id=index, image_size=image.shape[:2], detections=items)


# Reset track state for each video while sharing the detector across videos.
def evaluate_video(args, entry, detector, params, encoder, metrics):
    seq = entry["sequence"]
    paths = frame_paths(args.data_root, seq, entry["frames"])
    domain = "vis" if args.dataset == "VisDrone" else "uav"
    camera = CameraMotion()
    cv2.setRNGSeed(20261205)
    # Both pipelines receive the same detections and camera transform.
    full = Pipeline(domain, True, params)
    core = Pipeline(domain, False, params)
    names = ["SR-ILM", "SR-ILM Core"]
    if encoder is not None:
        from tracker.appearance import Arbitration
        arbitration = Arbitration(encoder)
        names.append("SR-ILM + ReID")

    # Score at the paper's MOT text precision and release each video's files.
    with TemporaryDirectory(dir=args.output) as tmp:
        files = {name: Path(tmp) / (name + ".txt") for name in names}
        shape = None
        with ExitStack() as stack:
            streams = {k: stack.enter_context(p.open("x", encoding="utf-8")) for k, p in files.items()}
            images = frames(args, detector, paths, seq)
            for t, (path, image, boxes, aux) in enumerate(images, 1):
                if shape is None:
                    shape = image.shape[:2]
                if image.shape[:2] != shape:
                    raise ValueError(f"Frame dimensions changed in {seq}")
                frame = record(t, image, boxes)
                transform = camera.step(image)
                rows, routes = full.step(frame, transform)
                baseline, _ = core.step(frame, transform)
                text = mot_text(rows)
                streams["SR-ILM"].write(text)
                streams["SR-ILM Core"].write(mot_text(baseline))
                if encoder is not None:
                    # Pass the scorer's rounded coordinates to ReID.
                    observed = [list(map(float, line.split(","))) for line in text.splitlines()]
                    adjusted, _ = arbitration.step(t, observed, routes, path, lambda: image, lambda: aux)
                    streams["SR-ILM + ReID"].write(mot_text(adjusted))
        return {k: score_sequence(metrics, args, entry, p, shape) for k, p in files.items()}


def main():
    cli = parser(__doc__)
    cli.add_argument("--with-reid", action="store_true", help="Also evaluate the optional appearance encoder")
    cli.add_argument("--annotations", type=Path, help="Override the native annotation directory")
    args = cli.parse_args()
    args.method = "SR-ILM + ReID" if args.with_reid else "SR-ILM"
    if args.dataset == "UAVDT" and not Path(os.environ.get("SRILM_DENSE_PYTHON", "")).is_file():
        cli.error("Set SRILM_DENSE_PYTHON before evaluating UAVDT. See weights/README.md.")
    scope = SCOPES[args.dataset][0]
    entries = split_entries(args.dataset, scope)
    params = json.loads(args.readouts.read_text(encoding="utf-8-sig"))
    metrics = measures()
    args.output.mkdir(parents=True, exist_ok=False)
    detector = setup(args, opencv_threads=1)
    encoder = None
    if args.with_reid:
        from tracker.appearance import Embed
        encoder = Embed(args.device, args.reid_weights, args.reid_config)
    results = {}
    for i, entry in enumerate(entries, 1):
        scored = evaluate_video(args, entry, detector, params, encoder, metrics)
        for name, values in scored.items():
            results.setdefault(name, {})[entry["sequence"]] = values
        print(f"{scope} {i}/{len(entries)} {entry['sequence']}", flush=True)

    target = args.output / "metrics.csv"
    with target.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "method", *METRICS])
        for name, values in results.items():
            # Pool TrackEval statistics before converting scores to percentages.
            row = summary(pooled(metrics, values))
            writer.writerow([scope, name, *(row[k] for k in METRICS)])
    print(target.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    with keep_visible_devices():
        main()

