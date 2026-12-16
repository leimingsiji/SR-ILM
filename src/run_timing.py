"""Measure complete live sequences on the registered panels or a named test video."""
import argparse
import gc
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from video_input import (METHODS, Detector, PANEL, SCOPES, configure, decode, frame_paths,
                         mot_text, new_tracker, parser, split_entries)


METHOD_ORDER = ("SR-ILM", "SR-ILM Core", "SR-ILM + ReID")
FOLDERS = dict(zip(METHOD_ORDER, ("motion", "core", "reid")))
STAGES = ("decode", "front", "gmc", "core", "publication", "geometry", "appearance", "serialize")


@contextmanager
def keep_visible_devices():
    """Keep Ultralytics' device selection inside the process's original GPU assignment."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        yield
        return
    from ultralytics.engine import predictor
    select = predictor.select_device

    def select_and_restore(*args, **kwargs):
        try:
            return select(*args, **kwargs)
        finally:
            os.environ["CUDA_VISIBLE_DEVICES"] = mask

    with patch.object(predictor, "select_device", select_and_restore):
        yield


# Each call starts with fresh tracking state, including after warm-up.
def measure(args, detector, paths, destination, device):
    import torch
    tracker = new_tracker(args)
    stages = dict.fromkeys(STAGES, 0)
    parts = {}
    installed = []

    def instrument(obj, attribute, name):
        original = getattr(obj, attribute)

        def measured(*a, **kw):
            start = time.perf_counter_ns()
            result = original(*a, **kw)
            parts[name] = time.perf_counter_ns() - start
            return result

        setattr(obj, attribute, measured)
        installed.append((obj, attribute))

    instrument(tracker.motion, "step", "gmc")
    instrument(tracker.pipeline.tr, "update", "core")
    if tracker.pipeline.geometry is not None:
        instrument(tracker.pipeline.geometry, "step", "geometry")
    if tracker.arbitration is not None:
        instrument(tracker.arbitration, "step", "appearance")

    latency = []
    if device is not None:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        for frame, path in enumerate(paths, 1):
            parts.clear()
            # Synchronize at stage boundaries to include queued GPU work.
            start = time.perf_counter_ns()
            im = decode(path)
            decoded = time.perf_counter_ns()
            primary, aux = detector(im)
            if device is not None:
                torch.cuda.synchronize(device)
            detected = time.perf_counter_ns()
            rows = tracker.step(frame, im, primary, image_path=path, aux_detections=aux)
            if device is not None:
                torch.cuda.synchronize(device)
            tracked = time.perf_counter_ns()
            handle.write(mot_text(rows))
            end = time.perf_counter_ns()
            # Charge the remaining tracker time to publication to avoid double counting.
            parts.update(decode=decoded-start, front=detected-decoded,
                         serialize=end-tracked, publication=tracked-detected-sum(parts.values()))
            for key, ns in parts.items():
                stages[key] += ns
            latency.append(end-start)
    peak = None if device is None else torch.cuda.max_memory_allocated(device) / 2**20
    # A timed closure holds a bound method. Detach it before the next warm-up
    # or video so an expired FastReID encoder cannot contribute to its peak.
    for obj, attribute in installed:
        delattr(obj, attribute)
    return latency, stages, peak, im.shape[:2]


# Take the median of three pass rates. Pool all frame latencies for P50 and P95.
def timing_stats(repeats):
    import numpy as np
    if len(repeats) != 3 or not all(len(r) == len(repeats[0]) > 0 for r in repeats):
        raise ValueError("Expected three equal-length measured passes")
    rates = [float(1000 / np.mean(rep)) for rep in repeats]
    frames = np.concatenate(repeats)
    return dict(FPS_median=float(np.median(rates)), FPS_mean=float(np.mean(rates)),
                FPS_sd=float(np.std(rates, ddof=1)), trial_FPS=rates,
                mean_ms=float(np.mean(frames)), P50_ms=float(np.median(frames)),
                P95_ms=float(np.percentile(frames, 95)))


def score_pass(args, entries, trial):
    from score_tracks import measures, pooled, score_sequence, summary
    metrics = measures()
    scored = {seq: score_sequence(metrics, args, entries[seq], path, shape)
              for seq, path, shape in trial}
    return summary(pooled(metrics, scored))["HOTA"]


def run(args, methods, panel, entries, paths, device):
    import numpy as np
    import torch
    import cv2
    reports = {}
    per_method = {method: [] for method in methods}
    # Rotate the starting video and method across passes.
    for index in range(3):
        order = panel[index % len(panel):] + panel[:index % len(panel)]
        for method in methods[index % len(methods):] + methods[:index % len(methods)]:
            directory = args.output / FOLDERS[method] if args.all_methods else args.output
            trial_dir = directory / f"repeat_{index+1}"
            trial_dir.mkdir(parents=True)
            cfg = argparse.Namespace(**vars(args))
            cfg.method, cfg.output = method, trial_dir
            detector = Detector(cfg)
            # Loading Ultralytics can reset OpenCV to serial execution.
            # The paper benchmark set the thread count AFTER loading it.
            cv2.setNumThreads(4)
            if cv2.getNumThreads() != 4:
                raise RuntimeError("The published timing protocol requires four OpenCV threads")
            print("Timing", method, index + 1, "OpenCV threads", cv2.getNumThreads(), flush=True)
            latency, peak, sources, stages = [], [], [], Counter()
            for seq in order:
                # Discard warm-up timings and restart the full video at frame 1.
                measure(cfg, detector, paths[seq][:32], trial_dir / f"{seq}_warmup.txt", device)
                if cv2.getNumThreads() != 4:
                    raise RuntimeError("OpenCV thread count changed during warm-up")
                gc.collect()  # outside all frame timers
                target = trial_dir / (seq + ".txt")
                ns, stage_ns, memory, shape = measure(cfg, detector, paths[seq], target, device)
                (trial_dir / (seq + ".timing.json")).write_text(json.dumps(
                    dict(sequence=seq, frames=len(ns), opencv_threads=cv2.getNumThreads(),
                         stages_ns=stage_ns, elapsed_ns=sum(ns), peak_MiB=memory),
                    allow_nan=False, indent=2)+"\n", encoding="utf-8")
                gc.collect()
                latency.extend(ns)
                stages.update(stage_ns)
                if memory is not None:
                    peak.append(memory)
                sources.append((seq, target, shape))
            per_method[method].append((np.asarray(latency, dtype=np.int64), stages, peak, sources))
            del detector
            gc.collect()
            if device is not None:
                torch.cuda.empty_cache()
    for method, trials in per_method.items():
        times, stages, peaks, sources = zip(*trials)
        count = sum(map(len, times))
        totals = Counter()
        for counts in stages:
            totals.update(counts)
        duration = sum(totals.values())
        peak = [value for trial in peaks for value in trial]
        info = dict(dataset=args.dataset, scope=SCOPES[args.dataset][0], method=method, sequences=panel,
                    repetitions=3, frames_per_repeat=len(times[0]), warmup_frames=32,
                    device="CPU" if device is None else torch.cuda.get_device_name(device),
                    opencv_threads=4, peak_torch_MiB=max(peak) if peak else None,
                    stage_ms={s: totals[s] / count / 1e6 for s in STAGES},
                    stage_pct={s: 100 * totals[s] / duration for s in STAGES},
                    **timing_stats([trial / 1e6 for trial in times]))
        # Score the selected panel after timing has finished.
        if args.score or args.annotations:
            info["trial_HOTA"] = [score_pass(args, entries, sample) for sample in sources]
            info["timed_HOTA"] = float(np.median(info["trial_HOTA"]))
        directory = args.output / FOLDERS[method] if args.all_methods else args.output
        (directory / "timing.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")
        reports[method] = info
    return reports


def main():
    p = parser(__doc__)
    p.add_argument("--method", choices=METHODS, default="SR-ILM")
    p.add_argument("--sequence", help="Time a single official test sequence, e.g. UAVDT M0701")
    p.add_argument("--all-methods", action="store_true", help="Alternate all three published methods across repeats")
    p.add_argument("--score", action="store_true", help="Score saved tracks after timing with TrackEval")
    p.add_argument("--annotations", type=Path, help="Alternative annotations directory; also enables scoring")
    args = p.parse_args()
    methods = METHOD_ORDER if args.all_methods else (args.method,)
    scope = SCOPES[args.dataset][0]
    entries = {r["sequence"]: r for r in split_entries(args.dataset, scope)}
    if args.sequence and args.sequence not in entries:
        p.error(f"{args.sequence} is outside {scope}")
    panel = (args.sequence,) if args.sequence else PANEL[args.dataset]
    paths = {s: frame_paths(args.data_root, s, entries[s]["frames"]) for s in panel}
    if any(len(frames) < 32 for frames in paths.values()):
        raise ValueError("A timing sequence is shorter than the 32 warm-up frames")
    configure(args, opencv_threads=4)
    import torch
    device = None if args.device == "cpu" else torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    with keep_visible_devices():
        reports = run(args, methods, panel, entries, paths, device)
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
