"""Assist mode: spoken obstacle guidance for blind and low-vision users."""

from __future__ import annotations

from ..config import is_obstacle
from ..geometry import bearing_to_clock
from ..types import Alert, Detection
from .base import Mode, fmt_m, plural


class AssistMode(Mode):
    name = "assist"
    title = "Vision Assist"
    description = "Spoken guidance about obstacles: what, how far, and which side."
    defaults = {
        "alert_distance": 2.5,  # metres: warn about anything ahead closer than this
        "side_distance": 1.5,  # metres: warn about things to the side closer than this
        "approach_speed": 0.8,  # m/s: announce things moving toward the user faster than this
        "announce_distance": 4.0,  # metres: name newly seen objects within this range (0 = off)
    }
    ANNOUNCE_COOLDOWN_S = 20.0

    def evaluate(self, dets, width, height):
        p = self.params
        alerts: list[Alert] = []
        obstacles = [d for d in dets if is_obstacle(d.cls) and d.distance_m is not None]

        # Closest thing straight ahead gets priority: it is what you will walk into.
        ahead = sorted((d for d in obstacles if d.side == "ahead"), key=lambda d: d.distance_m)
        if ahead and ahead[0].distance_m < p["alert_distance"]:
            d = ahead[0]
            d.flagged = True
            level = "danger" if d.distance_m < p["alert_distance"] / 2 else "warning"
            alerts.append(
                Alert(level, "obstacle", f"{d.cls.capitalize()} ahead, {fmt_m(d.distance_m)}.",
                      key="ahead", track_id=d.track_id)
            )

        for d in obstacles:
            if d.side in ("left", "right") and d.distance_m < p["side_distance"]:
                d.flagged = True
                alerts.append(
                    Alert("warning", "obstacle", f"{d.cls.capitalize()} on your {d.side}, {fmt_m(d.distance_m)}.",
                          key=f"side:{d.side}", track_id=d.track_id)
                )
            if d.speed_mps is not None and d.speed_mps < -p["approach_speed"] and d.distance_m < 6:
                d.flagged = True
                where = "ahead" if d.side == "ahead" else f"from your {d.side}"
                alerts.append(
                    Alert("danger", "approaching", f"{d.cls.capitalize()} approaching {where}.",
                          key=f"approach:{d.side}", track_id=d.track_id)
                )

        # Calm, low-priority announcements so the user knows what is around them,
        # not only when something is about to be walked into. Each object type and
        # direction is announced at most once per ANNOUNCE_COOLDOWN_S.
        if p["announce_distance"] > 0:
            for d in sorted(obstacles, key=lambda d: d.distance_m):
                if d.flagged or d.distance_m >= p["announce_distance"]:
                    continue
                where = "ahead" if d.side == "ahead" else f"on your {d.side}"
                alerts.append(Alert("info", "announce", f"{d.cls.capitalize()} {where}, {fmt_m(d.distance_m)}.",
                                    key=f"announce:{d.cls}:{d.side}", track_id=d.track_id,
                                    cooldown_s=self.ANNOUNCE_COOLDOWN_S))
        return alerts

    def summarize(self, dets: list[Detection]) -> str:
        """Scene description for the 'What's around me?' button, using clock positions."""
        if not dets:
            return "I don't see anything around you."
        groups: dict[tuple[str, int], list[Detection]] = {}
        for d in dets:
            clock = bearing_to_clock(d.bearing_deg or 0.0)
            groups.setdefault((d.cls, clock), []).append(d)
        items = sorted(groups.items(), key=lambda kv: min(x.distance_m or 99 for x in kv[1]))
        parts = []
        for (cls, clock), ds in items[:5]:
            n = len(ds)
            near = min((x.distance_m for x in ds if x.distance_m), default=None)
            txt = f"{'a' if n == 1 else n} {plural(cls, n)} at {clock} o'clock"
            if near:
                txt += f", about {fmt_m(near)}"
            parts.append(txt)
        return "I see " + "; ".join(parts) + "."
