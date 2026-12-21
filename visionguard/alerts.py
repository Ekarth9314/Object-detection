"""Alert de-duplication so users are warned once, not 30 times a second."""

from __future__ import annotations

from .types import Alert

LEVEL_RANK = {"info": 0, "warning": 1, "danger": 2}


class AlertManager:
    def __init__(self, cooldown_s: float = 4.0, danger_cooldown_s: float = 2.0):
        self.cooldown_s = cooldown_s
        self.danger_cooldown_s = danger_cooldown_s
        self._last: dict[str, tuple[float, int]] = {}  # key -> (time, level rank)

    def filter(self, alerts: list[Alert], now: float) -> list[Alert]:
        """Drop alerts whose key fired recently, unless the level has escalated."""
        out = []
        for a in sorted(alerts, key=lambda a: -LEVEL_RANK[a.level]):
            rank = LEVEL_RANK[a.level]
            prev = self._last.get(a.key)
            cooldown = a.cooldown_s or (self.danger_cooldown_s if a.level == "danger" else self.cooldown_s)
            if prev is None or now - prev[0] >= cooldown or rank > prev[1]:
                self._last[a.key] = (now, rank)
                out.append(a)
        # Forget very old keys so the dict does not grow forever.
        if len(self._last) > 500:
            self._last = {k: v for k, v in self._last.items() if now - v[0] < 60}
        return out

    def reset(self) -> None:
        self._last.clear()
