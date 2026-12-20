from __future__ import annotations

from collections import Counter

from ..types import Alert, Detection


class Mode:
    """A mode turns enriched detections into alerts for one use case."""

    name = "base"
    title = "Base"
    description = ""
    # Default tunable parameters; the UI renders controls from these.
    defaults: dict = {}

    def __init__(self, **params):
        self.params = {**self.defaults, **{k: v for k, v in params.items() if k in self.defaults}}

    def update_params(self, **params) -> None:
        for k, v in params.items():
            if k in self.defaults:
                self.params[k] = type(self.defaults[k])(v) if not isinstance(self.defaults[k], list) else v

    def evaluate(self, dets: list[Detection], width: int, height: int) -> list[Alert]:
        raise NotImplementedError

    def summarize(self, dets: list[Detection]) -> str:
        if not dets:
            return "Nothing detected."
        counts = Counter(d.cls for d in dets)
        parts = [f"{n} {plural(c, n)}" for c, n in counts.most_common(5)]
        return ", ".join(parts) + "."


def plural(word: str, n: int) -> str:
    if n == 1:
        return word
    if word == "person":
        return "people"
    if word.endswith(("s", "sh", "ch")):
        return word + "es"
    return word + "s"


def fmt_m(d: float) -> str:
    """Speech-friendly distance: '80 centimetres', '2.5 metres', '12 metres'."""
    if d < 1:
        return f"{round(d * 100, -1):.0f} centimetres"
    if d < 10:
        v = round(d * 2) / 2
        return f"{v:g} metre" + ("" if v == 1 else "s")
    return f"{round(d):.0f} metres"
