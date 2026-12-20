"""Safety mode: restricted zones, occupancy limits and PPE violations."""

from __future__ import annotations

from ..types import Alert, Detection
from .base import Mode

# Class names custom PPE models commonly use for a violation, normalised
# (lower case, '_' and ' ' turned into '-').
PPE_VIOLATIONS = {
    "no-helmet": "no helmet",
    "no-hardhat": "no hard hat",
    "without-helmet": "no helmet",
    "head": "no helmet",
    "no-vest": "no safety vest",
    "no-safety-vest": "no safety vest",
    "no-mask": "no mask",
    "no-gloves": "no gloves",
    "no-goggles": "no goggles",
}


def norm(name: str) -> str:
    return name.lower().replace("_", "-").replace(" ", "-")


def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    """Ray casting test. ``poly`` is a list of [x, y] points."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


class SafetyMode(Mode):
    name = "safety"
    title = "Workplace Safety"
    description = "Restricted-zone intrusions, occupancy limits and missing PPE."
    defaults = {
        # Zones are polygons in normalised coordinates (0..1), so they survive resolution changes.
        "zones": [],
        "max_people": 0,  # 0 = no limit
    }

    def evaluate(self, dets, width, height):
        alerts: list[Alert] = []
        people = [d for d in dets if d.cls == "person"]

        for zi, zone in enumerate(self.params["zones"]):
            pts = zone.get("points", [])
            if len(pts) < 3:
                continue
            name = zone.get("name") or f"Zone {zi + 1}"
            inside = [d for d in people if point_in_polygon(d.foot[0] / width, d.foot[1] / height, pts)]
            for d in inside:
                d.flagged = True
            if inside:
                # One alert per zone (not per person) so several people entering together
                # produce a single message. The key includes the count, so more people
                # entering re-alerts immediately.
                who = "Person" if len(inside) == 1 else f"{len(inside)} people"
                alerts.append(Alert("danger", "zone_intrusion", f"{who} in {name}.",
                                    key=f"zone:{zi}:{len(inside)}"))

        limit = int(self.params["max_people"])
        if limit and len(people) > limit:
            alerts.append(Alert("warning", "occupancy", f"Occupancy limit exceeded: {len(people)} of {limit} people.",
                                key="occupancy"))

        for d in dets:
            label = PPE_VIOLATIONS.get(norm(d.cls))
            if label:
                d.flagged = True
                alerts.append(Alert("danger", "ppe", f"PPE violation: {label}.",
                                    key=f"ppe:{norm(d.cls)}", track_id=d.track_id))
        return alerts

    def summarize(self, dets: list[Detection]) -> str:
        people = sum(d.cls == "person" for d in dets)
        violations = sum(norm(d.cls) in PPE_VIOLATIONS for d in dets)
        return f"{people} people on site, {violations} PPE violations, {len(self.params['zones'])} zones monitored."
