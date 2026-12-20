"""Per-object motion history: smoothed distance, approach speed, time-to-collision."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class TrackState:
    history: deque = field(default_factory=lambda: deque(maxlen=30))  # (t, distance)
    smoothed: float | None = None
    last_seen: float = 0.0


class MotionTracker:
    """Keeps a short distance history for each tracker ID.

    Speed is the least-squares slope of distance over the last ``window_s``
    seconds, which is far less jittery than differencing two frames.
    """

    def __init__(self, alpha: float = 0.4, window_s: float = 1.0, forget_s: float = 2.0):
        self.alpha = alpha
        self.window_s = window_s
        self.forget_s = forget_s
        self._tracks: dict[int, TrackState] = {}

    def update(self, track_id: int, t: float, distance: float) -> tuple[float, float | None]:
        """Record a measurement. Returns (smoothed_distance, speed_m_per_s or None).

        Negative speed means the object is getting closer.
        """
        st = self._tracks.setdefault(track_id, TrackState())
        st.smoothed = distance if st.smoothed is None else self.alpha * distance + (1 - self.alpha) * st.smoothed
        st.history.append((t, st.smoothed))
        st.last_seen = t
        return st.smoothed, self._slope(st, t)

    def _slope(self, st: TrackState, now: float) -> float | None:
        pts = [(t, d) for t, d in st.history if now - t <= self.window_s]
        if len(pts) < 4 or pts[-1][0] - pts[0][0] < 0.3:
            return None
        n = len(pts)
        mt = sum(t for t, _ in pts) / n
        md = sum(d for _, d in pts) / n
        var = sum((t - mt) ** 2 for t, _ in pts)
        if var == 0:
            return None
        return sum((t - mt) * (d - md) for t, d in pts) / var

    def prune(self, now: float) -> None:
        stale = [k for k, s in self._tracks.items() if now - s.last_seen > self.forget_s]
        for k in stale:
            del self._tracks[k]

    def reset(self) -> None:
        self._tracks.clear()


def time_to_collision(distance: float | None, speed: float | None, min_speed: float = 0.3) -> float | None:
    """Seconds until contact if the object keeps approaching at its current speed."""
    if distance is None or speed is None or speed > -min_speed:
        return None
    return distance / -speed
