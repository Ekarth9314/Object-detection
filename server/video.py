"""Write annotated video that every browser can play.

Preferred: H.264 through the FFmpeg binary bundled with ``imageio-ffmpeg``
(~3 ms/frame). Fallback: OpenCV's MPEG-4 writer (download-only in most
browsers). OpenCV's own VP8/H.264 writers are either very slow (~80 ms/frame)
or missing on Windows, which is why they are not used.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np


class VideoSink:
    def __init__(self, path_stem: Path, fps: float, width: int, height: int):
        self.size = (width, height)
        self._proc = None
        self._cv = None
        try:
            import imageio_ffmpeg

            self.path = path_stem.with_suffix(".mp4")
            self._proc = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE,
            )
            self.browser_playable = True
        except (ImportError, OSError):
            self.path = path_stem.with_suffix(".mp4")
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
            self.browser_playable = False

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size)
        if self._proc:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._proc:
            self._proc.stdin.close()
            if self._proc.wait(timeout=120) != 0:
                raise RuntimeError("ffmpeg failed to encode the video")
        elif self._cv:
            self._cv.release()
