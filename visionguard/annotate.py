"""Draw results onto frames (used for uploaded images/videos and snapshots).

The live web view draws boxes in the browser instead, so only JSON
travels over the network.
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import FrameResult

OK = (80, 200, 120)  # BGR
FLAG = (60, 60, 235)
ZONE = (0, 190, 255)


def _label(det) -> str:
    parts = [det.cls]
    if det.track_id is not None:
        parts[0] += f" #{det.track_id}"
    if det.distance_m is not None:
        parts.append(f"{'<' if det.truncated else ''}{det.distance_m:.1f}m")
    if det.ttc_s is not None:
        parts.append(f"TTC {det.ttc_s:.1f}s")
    return " ".join(parts)


def draw(frame: np.ndarray, result: FrameResult, zones: list | None = None) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.5, w / 1280)

    for zone in zones or []:
        pts = np.array([[x * w, y * h] for x, y in zone.get("points", [])], dtype=np.int32)
        if len(pts) >= 3:
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], ZONE)
            out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
            cv2.polylines(out, [pts], True, ZONE, 2)

    for d in result.detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = FLAG if d.flagged else OK
        cv2.rectangle(out, (x1, y1), (x2, y2), color, max(2, int(2 * scale)))
        text = _label(d)
        fs = 0.55 * scale
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, text, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)

    if result.alerts:
        top = result.alerts[0]
        banner = FLAG if top.level == "danger" else (0, 160, 255)
        cv2.rectangle(out, (0, 0), (w, int(40 * scale)), banner, -1)
        cv2.putText(out, top.message, (10, int(28 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out
