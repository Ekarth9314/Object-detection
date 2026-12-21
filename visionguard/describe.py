"""Rich, on-demand scene descriptions for Vision Assist ("What's around me?").

Live alerts use a fast 80-class detector (YOLO26). When the user asks what is
around them, we run YOLOE prompt-free, an open-vocabulary detector with
~4,600 classes, so it can say "stop sign", "door" or "stairs" instead of
staying silent about anything outside the 80 COCO classes. Distances come
from the depth map when available.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .depth import box_depth
from .geometry import Camera, bearing_to_clock
from .modes.base import fmt_m, plural

DESCRIBER_MODEL = "yoloe-26s-seg-pf.pt"

# Open-vocabulary models also name surfaces, regions and image styles.
# These are not "things around you", so they are left out of descriptions.
NON_OBJECT_LABELS = {
    "boardwalk", "sidewalk", "road", "street", "floor", "ground", "wall", "ceiling", "sky", "grass", "field",
    "clip art", "illustration", "cartoon", "drawing", "pattern", "text", "logo", "graphic", "image", "photo",
    "balcony", "building", "facade", "city", "room", "interior", "outdoor", "indoor", "scene", "darkness",
    "shadow", "light", "sunlight", "reflection", "water", "snow", "pavement", "parking lot", "crosswalk",
}

MIN_CONF = 0.40
MIN_AREA = 0.0015  # fraction of the frame; smaller boxes are usually misreads


def filter_items(names: dict, boxes, frame_shape) -> list[dict]:
    h, w = frame_shape[:2]
    items = []
    for i in range(len(boxes.cls)):
        label = names[int(boxes.cls[i])].lower()
        conf = float(boxes.conf[i])
        x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i])
        area = (x2 - x1) * (y2 - y1) / (w * h)
        if conf < MIN_CONF or area < MIN_AREA or label in NON_OBJECT_LABELS:
            continue
        items.append({"label": label, "conf": conf, "box": (x1, y1, x2, y2)})
    return items


def describe(items: list[dict], frame_w: int, camera: Camera, depth: np.ndarray | None,
             depth_scale: float = 1.0, max_groups: int = 6) -> tuple[str, list[dict]]:
    """Turn detections into one spoken sentence, nearest things first."""
    for it in items:
        x1, _, x2, _ = it["box"]
        it["clock"] = bearing_to_clock(camera.bearing_deg((x1 + x2) / 2, frame_w))
        d = box_depth(depth, it["box"]) if depth is not None else None
        it["distance_m"] = round(d * depth_scale, 2) if d else None

    if not items:
        return "I don't see anything I recognise.", []

    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for it in items:
        groups[(it["label"], it["clock"])].append(it)
    ordered = sorted(groups.items(), key=lambda kv: min(x["distance_m"] or 99 for x in kv[1]))

    parts = []
    for (label, clock), its in ordered[:max_groups]:
        n = len(its)
        near = min((x["distance_m"] for x in its if x["distance_m"]), default=None)
        txt = f"{'a' if n == 1 else n} {plural(label, n)} at {clock} o'clock"
        if near:
            txt += f", {fmt_m(near)}"
        parts.append(txt)
    more = len(ordered) - max_groups
    text = "I see " + "; ".join(parts) + (f"; and {more} more things" if more > 0 else "") + "."
    return text, items
