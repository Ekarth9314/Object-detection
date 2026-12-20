"""Driver mode: forward-collision and close-following warnings for road users."""

from __future__ import annotations

from ..config import ROAD_USER_CLASSES, VEHICLE_CLASSES
from ..types import Alert, Detection
from .base import Mode, fmt_m


class DriverMode(Mode):
    name = "driver"
    title = "Driver Assist"
    description = "Time-to-collision warnings, tailgating and pedestrians in your path."
    defaults = {
        "ttc_danger": 2.0,  # seconds
        "ttc_warning": 4.0,
        "follow_distance": 8.0,  # metres: vehicle ahead closer than this = too close
        "pedestrian_distance": 12.0,
    }

    def evaluate(self, dets, width, height):
        p = self.params
        alerts: list[Alert] = []
        for d in dets:
            if d.cls not in ROAD_USER_CLASSES or d.distance_m is None:
                continue
            in_path = d.side == "ahead"

            if d.ttc_s is not None and in_path and d.ttc_s < p["ttc_warning"]:
                d.flagged = True
                level = "danger" if d.ttc_s < p["ttc_danger"] else "warning"
                alerts.append(Alert(level, "collision", f"Collision warning: {d.cls} ahead, {d.ttc_s:.1f} seconds.",
                                    key="ttc", track_id=d.track_id))
            elif d.cls in VEHICLE_CLASSES and in_path and d.distance_m < p["follow_distance"]:
                d.flagged = True
                alerts.append(Alert("warning", "tailgating", f"Too close to the {d.cls} ahead: {fmt_m(d.distance_m)}.",
                                    key="follow", track_id=d.track_id))
            elif d.cls == "person" and in_path and d.distance_m < p["pedestrian_distance"]:
                d.flagged = True
                alerts.append(Alert("warning", "pedestrian", f"Pedestrian ahead, {fmt_m(d.distance_m)}.",
                                    key="pedestrian", track_id=d.track_id))
        return alerts

    def summarize(self, dets: list[Detection]) -> str:
        road = [d for d in dets if d.cls in ROAD_USER_CLASSES]
        ahead = [d for d in road if d.side == "ahead" and d.distance_m]
        if not ahead:
            return f"{len(road)} road users, path clear."
        lead = min(ahead, key=lambda d: d.distance_m)
        return f"{len(road)} road users. Nearest in path: {lead.cls} at {fmt_m(lead.distance_m)}."
