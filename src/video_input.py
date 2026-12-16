"""Image sequences, fixed detector and common command-line options."""
import argparse
import io
import os
import subprocess
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace
import numpy as np
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("SR-ILM", "SR-ILM + ReID", "SR-ILM Core")
SCOPES = {
    "UAVDT": ("UAVDT official test",),
    "VisDrone": ("VisDrone test-dev",),
}
# Timing uses three videos per dataset. Accuracy uses the complete split.
PANEL = {
    "UAVDT": ("M0205", "M0209", "M1007"),
    "VisDrone": ("uav0000073_00600_v", "uav0000073_04464_v", "uav0000119_02301_v"),
}
# Map COCO labels to zero-based tracking categories for the VisDrone protocol.
VISDRONE_CLASSES = {0: 0, 1: 2, 2: 3, 3: 9, 5: 8, 7: 5}


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", choices=SCOPES, required=True)
    p.add_argument("--data-root", type=Path, required=True,
                   help="Extracted VisDrone split, UAVDT root or MOT-format split")
    p.add_argument("--weights", type=Path, required=True, help="Local primary detector weights")
    p.add_argument("--output", type=Path, required=True, help="New results directory")

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--readouts", type=Path, default=ROOT / "configs/frozen_readouts.json")
    p.add_argument("--reid-weights", type=Path)
    p.add_argument("--reid-config", type=Path)
    return p


def configure(args, opencv_threads):
    import cv2
    import torch
    files = [args.weights, args.readouts]
    # Only the appearance variant requires the extra checkpoint and configuration.
    if args.method == "SR-ILM + ReID" or getattr(args, "all_methods", False):
        if not args.reid_weights or not args.reid_config:
            raise ValueError("Supply --reid-weights and --reid-config for SR-ILM + ReID")
        files += [args.reid_weights, args.reid_config]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(opencv_threads)
    if args.device != "cpu":
        torch.cuda.set_device(torch.device(args.device))


def setup(args, opencv_threads):
    configure(args, opencv_threads)
    return Detector(args)


def new_tracker(args):
    import cv2
    from tracker import SequenceTracker
    # Reset the OpenCV seed for each independent sequence.
    cv2.setRNGSeed(20261205)
    return SequenceTracker(dataset=args.dataset, method=args.method, readouts=args.readouts,
                           reid_weights=args.reid_weights, reid_config=args.reid_config,
                           device=args.device)


def split_entries(dataset, scope):
    if scope not in SCOPES[dataset]:
        raise ValueError(f"Choose a scope for {dataset} from {SCOPES[dataset]}")
    items = json.loads((ROOT / "configs/sequence_membership.json").read_text(encoding="utf-8-sig"))
    selected = [row for row in items if row["scope"] == scope]
    if not selected or len({r["sequence"] for r in selected}) != len(selected):
        raise ValueError(f"Invalid sequence membership for {scope}")
    return selected


def frame_paths(root, seq, total):
    # Both the extracted public data and MOT-format image folders are accepted.
    locations = [root / "sequences" / seq, root / "UAV-benchmark-M" / seq,
                 root / "UAV-benchmark-MOTD_v1.0" / "UAV-benchmark-M" / seq,
                 root / seq / "img1", root / seq]
    for location in locations:
        if not location.is_dir():
            continue
        frames = {}
        for path in location.iterdir():
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            m = re.fullmatch(r"(?:img)?(\d+)", path.stem, flags=re.IGNORECASE)
            if not m:
                raise ValueError(f"Unsupported frame filename {path.name}")
            i = int(m.group(1))
            if i in frames:
                raise ValueError(f"Duplicate frame {i} in {location}")
            frames[i] = path
        if not frames:
            continue
        # Require one image per annotated frame in numerical order.
        if set(frames) != set(range(1, total + 1)):
            raise ValueError(f"{seq}: expected consecutive frames 1..{total}; found {len(frames)}")
        return [frames[i] for i in range(1, total + 1)]
    raise FileNotFoundError(f"Frame folder for {seq} below {root}")


class Detector:
    def __init__(self, args):
        from ultralytics import YOLO
        from ultralytics.models.yolo.detect.predict import DetectionPredictor
        from ultralytics.utils import nms
        self.model = YOLO(str(args.weights))
        # VisDrone uses COCO weights. UAVDT uses the ten-class VisDrone detector.
        coco = args.dataset == "VisDrone"
        self.mapping = VISDRONE_CLASSES if coco else dict(enumerate(range(10)))
        expected_classes = 80 if coco else 10
        if len(self.model.names) != expected_classes:
            raise ValueError(f"{args.dataset} requires the {expected_classes}-class detector")
        self.options = dict(imgsz=1536, conf=.001, iou=.70, max_det=1000, batch=1,
                            half=False, augment=False, verbose=False, device=args.device,
                            save=False, project=str(args.output / "detector"))
        auxiliary = args.method == "SR-ILM + ReID"

        class Predictor(DetectionPredictor):
            def postprocess(self, preds, img, orig_imgs, **kwargs):
                self.aux_result = None
                # Run auxiliary NMS on a copy so ReID leaves the primary predictions unchanged.
                if auxiliary:
                    raw = preds[0] if isinstance(preds, (tuple, list)) else preds
                    boxes = nms.non_max_suppression(
                        raw.clone(), .10, .80, self.args.classes, self.args.agnostic_nms,
                        max_det=self.args.max_det, nc=0,
                        end2end=getattr(self.model, "end2end", False), rotated=False)
                    self.aux_result = self.construct_results(boxes, img, orig_imgs)
                return super().postprocess(preds, img, orig_imgs, **kwargs)
        self.predictor = Predictor

    # Return pixel-space xyxy, confidence and class, including an empty (0, 6) array.
    def mapped(self, result):
        import numpy as np
        rows = result.boxes.data.detach().cpu().numpy()
        return np.asarray([[*r[:5], self.mapping[int(r[5])]]
                           for r in rows if int(r[5]) in self.mapping],
                          dtype=np.float32).reshape(-1, 6)

    def __call__(self, image):
        primary = self.model.predict(source=image, predictor=self.predictor, **self.options)[0]
        extra = self.model.predictor.aux_result
        return self.mapped(primary), None if extra is None else self.mapped(extra[0])


def decode(path):
    import cv2
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Cannot decode {path}")
    return image


# Use the same coordinate and score precision for evaluation and timing.
def mot_text(rows):
    lines = []
    for frame, tid, x, y, w, h, score, cls, a, b in rows:
        lines.append(f"{int(frame)},{int(tid)},{x:.3f},{y:.3f},{w:.3f},{h:.3f},"
                     f"{score:.6f},{int(cls)},{int(a)},{int(b)}\n")
    return "".join(lines)


def _uavdt_worker():
    """Run M0701 detection in the separate batch-16 CUDA environment."""
    # Reserve stdout for length-prefixed arrays and send diagnostics to stderr.
    stream = sys.stdout.buffer
    def send(arr):
        msg = io.BytesIO()
        np.save(msg,arr,allow_pickle=False)
        stream.write(len(msg.getvalue()).to_bytes(8,"little") + msg.getvalue())
    with redirect_stdout(sys.stderr):
        from ultralytics.engine import predictor
        from unittest.mock import patch
        import torch
        import cv2
        import ultralytics
        spec = json.load(sys.stdin)
        paths = spec.pop('paths')
        spec['output'] = Path(spec['output'])
        print('M0701 detector',torch.__version__,ultralytics.__version__,cv2.__version__,'batch 16',
              len(paths),'frames',flush=True)
        if not torch.__version__.startswith('1.13.1') or ultralytics.__version__!='8.4.71':
            raise RuntimeError('Use the M0701 detector environment')
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        # Bind CUDA before Ultralytics can replace a UUID mask with logical index 0.
        dev = torch.device(spec["device"])
        if dev.type=="cuda":
            torch.cuda.set_device(dev)
            torch.cuda.init()
            context_tensor = torch.empty(1, device=dev)
            torch.cuda.synchronize(dev)
            mask=os.environ.get("CUDA_VISIBLE_DEVICES","")
            if mask.startswith("GPU-") and "," not in mask:
                visible=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader"],text=True)
                if not any(line.split(",")[0].strip()==str(os.getpid()) and line.split(",")[1].strip()==mask for line in visible.splitlines()):
                    raise RuntimeError("Unexpected physical device binding")
                print("Physical GPU mask confirmed",flush=True)
        detector = Detector(SimpleNamespace(**spec))
        # The legacy Torch NVML device counter does not parse UUID masks.
        # Keep the already initialized device throughout model setup.
        with patch.object(predictor, 'select_device', return_value=dev):
            for start in range(0,len(paths),16):
                chunk = paths[start:start+16]
                batch = detector.model.predict(source=chunk,predictor=detector.predictor,**detector.options)
                if len(batch)!=len(chunk):
                    raise RuntimeError('Incomplete image batch')
                aux = detector.model.predictor.aux_result
                for i,row in enumerate(batch):
                    send(detector.mapped(row))
                    if aux is not None:
                        send(detector.mapped(aux[i]))
                stream.flush()


def frames(args, detector, paths, sequence):
    """Yield one decoded BGR image plus fresh primary/auxiliary arrays at a time."""
    # Only M0701 accuracy uses the separate batch-16 detector environment.
    if args.dataset=='UAVDT' and sequence=='M0701':
        python = os.environ.get('SRILM_DENSE_PYTHON')
        if not python or not Path(python).is_file():
            raise RuntimeError('Set SRILM_DENSE_PYTHON to the second environment interpreter for M0701')
        spec = dict(paths=list(map(str,paths)),dataset=args.dataset,weights=str(args.weights),
                    device=args.device,method=args.method,output=str(args.output))
        env = dict(os.environ)
        env.pop('PYTHONPATH',None)
        with subprocess.Popen([python,'-B',str(Path(__file__).resolve())],env=env,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
            def receive():
                size=int.from_bytes(proc.stdout.read(8),"little")
                if size<1 or size>100000:
                    raise ValueError("Unexpected detection record size")
                return np.load(io.BytesIO(proc.stdout.read(size)),allow_pickle=False)
            proc.stdin.write(json.dumps(spec).encode('utf-8'))
            proc.stdin.close()
            try:
                # Read the primary and optional auxiliary arrays in the worker's write order.
                for path in paths:
                    boxes = receive()
                    aux = receive() if args.method=='SR-ILM + ReID' else None
                    yield path,decode(path),boxes,aux
                if proc.stdout.read(1) or proc.wait()!=0:
                    raise RuntimeError('Unexpected M0701 detector termination')
            finally:
                if proc.poll() is None:
                    proc.terminate()
        return
    # Batch detection for throughput while yielding frames to the tracker in order.
    batch_size = 4
    for start in range(0,len(paths),batch_size):
        chunk = paths[start:start+batch_size]
        batch = detector.model.predict(source=list(map(str,chunk)),predictor=detector.predictor,**detector.options)
        aux = detector.model.predictor.aux_result
        if len(batch)!=len(chunk):
            raise RuntimeError('Incomplete detector pass')
        for i,prediction in enumerate(batch):
            yield chunk[i],prediction.orig_img,detector.mapped(prediction),None if aux is None else detector.mapped(aux[i])


if __name__=='__main__':
    _uavdt_worker()
