from .assist import AssistMode
from .base import Mode
from .driver import DriverMode
from .safety import SafetyMode

MODES: dict[str, type[Mode]] = {
    "assist": AssistMode,
    "safety": SafetyMode,
    "driver": DriverMode,
}

__all__ = ["MODES", "Mode", "AssistMode", "SafetyMode", "DriverMode"]
