"""Per-sequence online inference for the three published SR-ILM configurations."""

import json
from pathlib import Path

import numpy as np

from .motion import CameraMotion
from .pipeline import Pipeline, formatrow


class SequenceTracker:
    """Consume frames in order. Detection rows use x1, y1, x2, y2, score, class."""

    def __init__(self, dataset, method="SR-ILM", readouts=None, reid_weights=None,
                 reid_config=None, device="cpu"):
        domains = {"visdrone": "vis", "vis": "vis", "uavdt": "uav", "uav": "uav"}
        try:
            domain = domains[dataset.lower()]
        except KeyError as exc:
            raise ValueError(f"Unknown dataset {dataset!r}") from exc
        if method not in {"SR-ILM", "SR-ILM Core", "SR-ILM + ReID"}:
            raise ValueError(f"Unknown tracking method {method!r}")
        if readouts is None:
            readouts = Path(__file__).resolve().parents[2] / "configs/frozen_readouts.json"
        parameters = json.loads(Path(readouts).read_text(encoding="utf-8-sig"))
        self.domain = domain
        # Core shares the lifecycle but bypasses publication gates and geometry correction.
        self.pipeline = Pipeline(domain, method != "SR-ILM Core", parameters)
        self.motion = CameraMotion()
        self.previous_frame = None
        self.arbitration = None
        if method == "SR-ILM + ReID":
            if not reid_weights or not reid_config:
                raise ValueError("SR-ILM + ReID requires FastReID weights and a model configuration")
            from .appearance import Arbitration, Embed
            self.arbitration = Arbitration(Embed(device, reid_weights, reid_config))

    def step(self, frame_id, image_bgr, detections, image_path=None, aux_detections=None):
        """Return current-frame MOT rows, using IDs maintained across earlier calls.

        Classes must already be mapped to the tracking taxonomy. For ReID, pass the
        frame path and auxiliary detections obtained from the same head predictions.
        """
        # Pass empty frames too. Miss counters and camera motion require consecutive inputs.
        frame_id = int(frame_id)
        if self.previous_frame is not None and frame_id != self.previous_frame + 1:
            raise ValueError("Supply each frame in order; construct a tracker for each sequence")
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("A BGR image is required")
        if self.arbitration is not None and (image_path is None or aux_detections is None):
            raise ValueError("SR-ILM + ReID requires a frame path and auxiliary detections")
        # Array inputs use xyxy. The lifecycle stores top-left xywh in image pixels.
        detection_records = []
        for row in detections:
            if isinstance(row, dict):
                detection_records.append(row)
            else:
                x1, y1, x2, y2, score, cls = map(float, row)
                if not np.isfinite([x1, y1, x2, y2, score, cls]).all() or cls != int(cls):
                    raise ValueError("Invalid coordinates, confidence or class")
                if not 0 <= score <= 1 or (self.domain == 'vis' and (x2 <= x1 or y2 <= y1)):
                    raise ValueError("Invalid box extent or confidence")
                detection_records.append({
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox_xywh": [x1, y1, max(0.0, x2-x1), max(0.0, y2-y1)],
                    "score": score, "class_id": int(cls),
                })
        record = dict(frame_id=frame_id, image_size=image_bgr.shape[:2], detections=detection_records)
        motion = self.motion.step(image_bgr)
        observations, routes = self.pipeline.step(record, motion)
        if self.arbitration is not None:
            # Apply appearance arbitration to the published rows at MOT output precision.
            observations = [list(map(float, formatrow(row).split(","))) for row in observations]
            aux = np.asarray(aux_detections, dtype=np.float32).reshape(-1, 6)
            observations, _ = self.arbitration.step(frame_id, observations, routes, image_path,
                                                   lambda: image_bgr, lambda: aux)
        self.previous_frame = frame_id
        return observations
