"""Static configuration: object sizes, class groups, defaults."""

from __future__ import annotations

# Typical real-world HEIGHT of objects, in metres.
# Height is used (not width) because it barely changes with viewing angle:
# a car is ~1.5 m tall whether you see it from the side or from behind.
KNOWN_HEIGHTS_M: dict[str, float] = {
    "person": 1.70,
    "bicycle": 1.05,
    "car": 1.50,
    "vehicle": 1.60,  # generic class used by the custom best.pt model
    "motorcycle": 1.10,
    "bus": 3.10,
    "truck": 3.00,
    "traffic light": 0.90,
    "fire hydrant": 0.75,
    "stop sign": 0.75,
    "bench": 0.85,
    "dog": 0.55,
    "cat": 0.25,
    "backpack": 0.45,
    "umbrella": 0.90,
    "handbag": 0.30,
    "suitcase": 0.65,
    "bottle": 0.25,
    "cup": 0.10,
    "chair": 0.90,
    "couch": 0.85,
    "potted plant": 0.60,
    "bed": 0.60,
    "dining table": 0.75,
    "toilet": 0.75,
    "tv": 0.60,
    "laptop": 0.25,
    "cell phone": 0.15,
    "book": 0.23,
    "refrigerator": 1.75,
}

# Classes relevant to each mode (COCO names).
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle", "vehicle"}
ROAD_USER_CLASSES = VEHICLE_CLASSES | {"person", "dog"}
# Small or hand-held things that are never worth announcing as obstacles.
NON_OBSTACLE_CLASSES = {
    "cell phone", "book", "cup", "laptop", "tv", "remote", "mouse", "keyboard", "fork", "knife", "spoon",
    "toothbrush", "scissors", "hair drier", "wine glass", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "tie", "frisbee", "sports ball", "kite",
}


def is_obstacle(cls: str) -> bool:
    return cls.lower() not in NON_OBSTACLE_CLASSES

# Typical webcam horizontal field of view, used when the camera is not calibrated.
DEFAULT_HFOV_DEG = 70.0

DEFAULT_CONFIDENCE = 0.35
DEFAULT_IMGSZ = 640
DEFAULT_MODEL = "yolo26n.pt"  # newest generation; more accurate and faster than yolov8n
