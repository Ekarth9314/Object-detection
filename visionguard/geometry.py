"""Camera geometry: focal length, distance, bearing."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import DEFAULT_HFOV_DEG


@dataclass
class Camera:
    """Pinhole camera model.

    ``focal_px`` is the focal length in pixels *at the reference width*.
    When frames arrive at a different resolution it is rescaled, so a
    calibration done at 1280px still works on a 640px stream.
    """

    focal_px: float
    ref_width: int

    @classmethod
    def from_fov(cls, frame_width: int, hfov_deg: float = DEFAULT_HFOV_DEG) -> "Camera":
        focal = (frame_width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return cls(focal_px=focal, ref_width=frame_width)

    def focal_for(self, frame_width: int) -> float:
        return self.focal_px * frame_width / self.ref_width

    def distance_m(self, real_height_m: float, pixel_height: float, frame_width: int) -> float | None:
        """Distance = real_height * focal / pixel_height."""
        if pixel_height <= 1:
            return None
        return real_height_m * self.focal_for(frame_width) / pixel_height

    def bearing_deg(self, x_center: float, frame_width: int) -> float:
        """Horizontal angle of a point; negative = left, positive = right."""
        return math.degrees(math.atan((x_center - frame_width / 2) / self.focal_for(frame_width)))


def calibrate_focal(pixel_height: float, known_distance_m: float, real_height_m: float) -> float:
    """Focal length (px) from one observation of an object at a known distance."""
    if pixel_height <= 0 or known_distance_m <= 0 or real_height_m <= 0:
        raise ValueError("pixel_height, known_distance_m and real_height_m must be positive")
    return pixel_height * known_distance_m / real_height_m


def bearing_to_side(bearing_deg: float, ahead_half_angle: float = 12.0) -> str:
    if bearing_deg < -ahead_half_angle:
        return "left"
    if bearing_deg > ahead_half_angle:
        return "right"
    return "ahead"


def bearing_to_clock(bearing_deg: float) -> int:
    """Map a bearing to a clock position (12 = straight ahead, 30 degrees per hour)."""
    hour = round(bearing_deg / 30) % 12
    return 12 if hour == 0 else hour


def is_truncated(y1: float, y2: float, frame_height: int, margin: int = 4) -> bool:
    """A box touching the top or bottom edge is cut off, so its height under-reports size."""
    return y1 <= margin or y2 >= frame_height - margin
