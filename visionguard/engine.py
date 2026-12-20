"""The core pipeline: detect -> track -> measure -> evaluate mode -> filter alerts.

One ``Detector`` (the heavy YOLO model) is shared by everyone. Each user
session gets its own lightweight ``Session`` with its own tracker, motion
history, camera calibration and alert cooldowns, so two people using the
web app at once never mix up each other's object IDs.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from .alerts import AlertManager
from .config import DEFAULT_CONFIDENCE, DEFAULT_IMGSZ, DEFAULT_MODEL, KNOWN_HEIGHTS_M
from .geometry import Camera, bearing_to_side, is_truncated
from .modes import MODES, Mode
from .tracking import MotionTracker, time_to_collision
from .types import Detection, FrameResult

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def resolve_model(name: str) -> str:
    """Prefer a local copy in models/; otherwise let Ultralytics download it."""
    local = MODELS_DIR / name
    return str(local) if local.exists() else name


class Detector:
    """Thread-safe wrapper around a YOLO model."""

    def __init__(
        self, model: str = DEFAULT_MODEL, device: str | None = None, imgsz: int = DEFAULT_IMGSZ,
        fp16: bool | None = None,  # None = measure and pick the faster precision
    ):
        import torch
        from ultralytics import YOLO

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.imgsz = imgsz
        self.model_name = model
        self.model = YOLO(resolve_model(model))
        self.names: dict[int, str] = self.model.names
        self._lock = threading.Lock()
        self.half = False
        self._prec: dict = {}
        self.timings_ms: dict[str, float] = {}
        if self.device.startswith("cuda"):
            self.half = self._pick_precision(fp16)
            self._prec = precision_kwargs(self.half)
        # Warm-up so the first real frame is not slow.
        self.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8), conf=0.5)

    def _pick_precision(self, fp16: bool | None) -> bool:
        """Use FP16 only if it is actually faster on this GPU.

        FP16 helps on GPUs with Tensor Cores (RTX, A100...) but is ~2x slower
        on e.g. a GTX 1650, so measure instead of assuming.
        """
        if fp16 is not None:
            return fp16
        frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        for half in (False, True):
            kw = precision_kwargs(half)
            for _ in range(5):  # warm-up
                self.model.predict(frame, imgsz=self.imgsz, device=self.device, verbose=False, **kw)
            t0 = time.perf_counter()
            for _ in range(15):
                self.model.predict(frame, imgsz=self.imgsz, device=self.device, verbose=False, **kw)
            self.timings_ms["fp16" if half else "fp32"] = (time.perf_counter() - t0) / 15 * 1000
        return self.timings_ms["fp16"] < self.timings_ms["fp32"] * 0.95

    def predict(self, frame_bgr: np.ndarray, conf: float = DEFAULT_CONFIDENCE):
        with self._lock:
            return self.model.predict(
                frame_bgr, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False, **self._prec
            )[0]


def _new_bytetracker(frame_rate: int = 15):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    try:
        return BYTETracker(args=cfg, frame_rate=frame_rate)  # Ultralytics < 8.4
    except TypeError:
        return BYTETracker(args=cfg)  # newer versions dropped frame_rate


def precision_kwargs(fp16: bool) -> dict:
    """FP16 inference flag; Ultralytics renamed ``half`` to ``quantize`` in 8.4."""
    if not fp16:
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT

    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


class Session:
    """Per-user state wrapped around a shared Detector."""

    def __init__(self, detector: Detector, mode: str = "assist", confidence: float = DEFAULT_CONFIDENCE):
        self.detector = detector
        self.confidence = confidence
        self.camera: Camera | None = None
        self.tracker = _new_bytetracker()
        self.motion = MotionTracker()
        self.alerts = AlertManager()
        self.modes: dict[str, Mode] = {k: cls() for k, cls in MODES.items()}
        self.mode_name = mode

    # ----- settings -------------------------------------------------------
    @property
    def mode(self) -> Mode:
        return self.modes[self.mode_name]

    def set_mode(self, name: str) -> None:
        if name not in self.modes:
            raise ValueError(f"unknown mode {name!r}; choose from {sorted(self.modes)}")
        if name != self.mode_name:
            self.mode_name = name
            self.alerts.reset()

    def calibrate(self, focal_px: float, ref_width: int) -> None:
        self.camera = Camera(focal_px=focal_px, ref_width=ref_width)
        self.motion.reset()

    def reset(self) -> None:
        self.tracker = _new_bytetracker()
        self.motion.reset()
        self.alerts.reset()

    # ----- pipeline -------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, t: float | None = None) -> FrameResult:
        t = time.monotonic() if t is None else t
        h, w = frame_bgr.shape[:2]
        if self.camera is None:
            self.camera = Camera.from_fov(w)

        t0 = time.perf_counter()
        res = self.detector.predict(frame_bgr, conf=self.confidence)
        infer_ms = (time.perf_counter() - t0) * 1000

        boxes = res.boxes.cpu().numpy()
        track_ids: dict[int, int] = {}
        if len(boxes):
            tracks = self.tracker.update(boxes, frame_bgr)
            # Each row: x1, y1, x2, y2, track_id, score, cls, index-into-boxes
            for row in tracks:
                track_ids[int(row[7])] = int(row[4])

        dets: list[Detection] = []
        for i in range(len(boxes)):
            x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i])
            cls = self.detector.names[int(boxes.cls[i])]
            d = Detection(cls=cls, conf=float(boxes.conf[i]), box=(x1, y1, x2, y2), track_id=track_ids.get(i))
            d.bearing_deg = self.camera.bearing_deg((x1 + x2) / 2, w)
            d.side = bearing_to_side(d.bearing_deg)
            d.truncated = is_truncated(y1, y2, h)

            real_h = KNOWN_HEIGHTS_M.get(cls)
            if real_h:
                raw = self.camera.distance_m(real_h, y2 - y1, w)
                if raw is not None and d.track_id is not None and not d.truncated:
                    d.distance_m, d.speed_mps = self.motion.update(d.track_id, t, raw)
                    d.ttc_s = time_to_collision(d.distance_m, d.speed_mps)
                else:
                    # A cut-off box looks shorter than it is, so the distance is an
                    # over-estimate: the object is at most this far away.
                    d.distance_m = raw
            dets.append(d)
        self.motion.prune(t)

        mode = self.mode
        alerts = self.alerts.filter(mode.evaluate(dets, w, h), now=t)
        return FrameResult(
            detections=dets, alerts=alerts, width=w, height=h, inference_ms=infer_ms,
            mode=mode.name, summary=mode.summarize(dets),
        )
