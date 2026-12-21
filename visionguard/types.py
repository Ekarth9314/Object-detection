"""Plain data types shared by the engine, modes and server."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    track_id: int | None = None
    distance_m: float | None = None
    speed_mps: float | None = None  # negative = approaching
    ttc_s: float | None = None
    bearing_deg: float | None = None
    side: str | None = None  # left / ahead / right
    truncated: bool = False
    distance_src: str | None = None  # "depth" (model) or "size" (known height)
    flagged: bool = False  # set by a mode when this object caused an alert

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre of the box: where the object touches the ground."""
        x1, _, x2, y2 = self.box
        return (x1 + x2) / 2, y2


@dataclass
class Alert:
    level: str  # info / warning / danger
    kind: str  # e.g. obstacle, zone_intrusion, collision
    message: str  # human-readable; also what gets spoken
    key: str  # de-duplication key for cooldowns
    speak: bool = True
    track_id: int | None = None
    cooldown_s: float | None = None  # overrides the AlertManager default for this alert


@dataclass
class FrameResult:
    detections: list[Detection]
    alerts: list[Alert]
    width: int
    height: int
    inference_ms: float
    mode: str
    summary: str = ""
    extras: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        for det in d["detections"]:
            det["box"] = [round(v, 1) for v in det["box"]]
            for k in ("distance_m", "speed_mps", "ttc_s", "bearing_deg"):
                if det[k] is not None:
                    det[k] = round(det[k], 2)
            det["conf"] = round(det["conf"], 3)
        d["inference_ms"] = round(d["inference_ms"], 1)
        return d
