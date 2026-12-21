"""Metric monocular depth: real distances in metres for every pixel.

Uses Depth Anything V2 (Metric). The indoor variant is trained for rooms
(up to ~20 m); the outdoor variant for streets (up to ~80 m). Unlike the
pinhole/known-height method it does not care whether an object is cut off by
the frame edge or is an unusual size, which is exactly where height-based
estimates go badly wrong (e.g. a person sitting close to a laptop webcam).
"""

from __future__ import annotations

import threading

import numpy as np

REPOS = {
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DepthEstimator:
    """Thread-safe wrapper; one instance per scene type, shared by all sessions."""

    def __init__(self, scene: str = "indoor", device: str | None = None, short_side: int = 308):
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch = torch
        self.scene = scene
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.short_side = short_side  # multiple of 14 (ViT patch size)
        self.model = AutoModelForDepthEstimation.from_pretrained(REPOS[scene]).to(self.device).eval()
        self._lock = threading.Lock()

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Depth map in metres, same height/width as the input frame."""
        import cv2

        h, w = frame_bgr.shape[:2]
        s = self.short_side / min(h, w)
        H, W = max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        with self._lock, self.torch.inference_mode():
            t = self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
            d = self.model(pixel_values=t).predicted_depth[0].float().cpu().numpy()
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)


def box_depth(depth: np.ndarray, box: tuple[float, float, float, float]) -> float | None:
    """Robust distance to the object inside a box.

    Uses the central part of the box (edges usually contain background) and a
    low percentile rather than the median: the visible surface of an object is
    the *nearest* thing in its box, while background pixels are farther away.
    """
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx1, cx2 = int(max(0, x1 + 0.3 * bw)), int(min(w, x2 - 0.3 * bw))
    cy1, cy2 = int(max(0, y1 + 0.2 * bh)), int(min(h, y2 - 0.2 * bh))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    patch = depth[cy1:cy2, cx1:cx2]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    if patch.size == 0:
        return None
    return float(np.percentile(patch, 30))
