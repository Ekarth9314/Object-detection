"""Find a subject in long CCTV footage from one photo.

Two stages, so searching is instant after a one-off indexing pass:

1. **Index** the video: sample frames, detect people/vehicles/bags, track them
   with ByteTrack, and store a few appearance embeddings per track (DINOv2,
   which is strong at telling *this* person or car apart from similar ones).
2. **Query** with a photo: crop the subject, embed it, and rank every track by
   similarity. One result per track gives "this subject is visible from
   02:14 to 02:31", which is what a person scrubbing footage by hand is after.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# Things people usually search CCTV for.
SEARCHABLE = {
    "person", "car", "truck", "bus", "motorcycle", "bicycle", "vehicle",
    "backpack", "handbag", "suitcase", "dog",
}
EMBED_MODEL = "facebook/dinov2-small"


class Embedder:
    """Appearance embeddings (L2-normalised) for image crops."""

    def __init__(self, device: str | None = None, size: int = 224):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.size = size
        self.model = AutoModel.from_pretrained(EMBED_MODEL).to(self.device).eval()
        self._lock = threading.Lock()
        self.dim = self.model.config.hidden_size

    def _prep(self, crop_bgr: np.ndarray) -> np.ndarray:
        import cv2

        # Pad to a square instead of stretching, so a tall person keeps their proportions.
        h, w = crop_bgr.shape[:2]
        side = max(h, w)
        canvas = np.full((side, side, 3), 124, dtype=np.uint8)
        canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop_bgr
        rgb = cv2.cvtColor(cv2.resize(canvas, (self.size, self.size), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        return rgb.transpose(2, 0, 1).astype(np.float32)

    def embed(self, crops: list[np.ndarray], flip_tta: bool = False) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), dtype=np.float32)
        x = np.stack([self._prep(c) for c in crops])
        with self._lock, self.torch.inference_mode():
            t = self.torch.from_numpy(x).to(self.device)
            out = self.model(pixel_values=t)
            emb = out.pooler_output
            if flip_tta:  # mirror image: the subject may face the other way in the footage
                emb = emb + self.model(pixel_values=self.torch.flip(t, dims=[3])).pooler_output
            emb = self.torch.nn.functional.normalize(emb.float(), dim=1)
        return emb.cpu().numpy()


@dataclass
class Track:
    id: int
    cls: str
    first_t: float
    last_t: float
    boxes: list = field(default_factory=list)  # [t, x1, y1, x2, y2] normalised 0..1
    embs: list = field(default_factory=list)
    last_embed_t: float = -1e9
    thumb: bytes | None = None  # JPEG of the largest crop seen
    thumb_area: float = 0.0


@dataclass
class VideoIndex:
    duration_s: float
    fps: float
    sample_fps: float
    tracks: dict[int, Track]
    preview: str | None = None  # path of browser-playable preview video

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for t in self.tracks.values():
            counts[t.cls] = counts.get(t.cls, 0) + 1
        return {"duration_s": round(self.duration_s, 1), "tracks": len(self.tracks), "by_class": counts}


def _crop(frame: np.ndarray, box, pad: float = 0.05) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    if x2 - x1 < 12 or y2 - y1 < 24:
        return None
    return frame[y1:y2, x1:x2]


def build_index(
    video_path: str,
    detector,
    embedder: Embedder,
    sample_fps: float = 4.0,
    max_seconds: float = 3600,
    conf: float = 0.4,
    embed_every_s: float = 0.75,
    max_embs_per_track: int = 12,
    preview_sink=None,
    preview_every: int = 1,
    progress: Callable[[float], None] | None = None,
) -> VideoIndex:
    import cv2

    from .engine import _new_bytetracker

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, round(fps / sample_fps))
    limit = int(min(total or 1e12, max_seconds * fps))
    tracker = _new_bytetracker()
    tracks: dict[int, Track] = {}
    i = 0
    t = 0.0
    try:
        while i < limit:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            if preview_sink is not None and i % preview_every == 0:
                preview_sink.write(frame)
            if i % step == 0:
                _index_frame(frame, t, detector, embedder, tracker, tracks, conf, embed_every_s, max_embs_per_track)
            i += 1
            if progress and i % 50 == 0:
                progress(i / max(1, limit if total else i + 1))
    finally:
        cap.release()
    # Tracks that were seen once are usually false detections.
    tracks = {k: v for k, v in tracks.items() if len(v.boxes) >= 2 and v.embs}
    return VideoIndex(duration_s=t, fps=fps, sample_fps=fps / step, tracks=tracks)


def _index_frame(frame, t, detector, embedder, tracker, tracks, conf, embed_every_s, max_embs):
    import cv2

    h, w = frame.shape[:2]
    res = detector.predict(frame, conf=conf)
    boxes = res.boxes.cpu().numpy()
    if not len(boxes):
        tracker.update(boxes, frame)  # let the tracker age out lost tracks
        return
    rows = tracker.update(boxes, frame)
    todo, owners = [], []
    for row in rows:
        idx, tid = int(row[7]), int(row[4])
        cls = detector.names[int(boxes.cls[idx])]
        if cls.lower() not in SEARCHABLE:
            continue
        x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[idx])
        tr = tracks.get(tid)
        if tr is None:
            tr = tracks[tid] = Track(id=tid, cls=cls, first_t=t, last_t=t)
        tr.last_t = t
        tr.boxes.append([round(t, 2), round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)])
        crop = _crop(frame, (x1, y1, x2, y2))
        if crop is None:
            continue
        area = (x2 - x1) * (y2 - y1)
        if area > tr.thumb_area:
            ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                tr.thumb, tr.thumb_area = jpg.tobytes(), area
        if t - tr.last_embed_t >= embed_every_s and len(tr.embs) < max_embs:
            todo.append(crop)
            owners.append(tr)
    if todo:
        for tr, e in zip(owners, embedder.embed(todo)):
            tr.embs.append(e)
            tr.last_embed_t = t


def query_crop(image: np.ndarray, detector) -> tuple[np.ndarray, str | None]:
    """The subject in a query photo: the largest searchable object, or the whole image."""
    res = detector.predict(image, conf=0.3)
    boxes = res.boxes.cpu().numpy()
    best, best_area, best_cls = None, 0.0, None
    for i in range(len(boxes)):
        cls = detector.names[int(boxes.cls[i])]
        if cls.lower() not in SEARCHABLE:
            continue
        x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i])
        if (a := (x2 - x1) * (y2 - y1)) > best_area:
            best, best_area, best_cls = (x1, y1, x2, y2), a, cls
    if best is not None and best_area > 0.05 * image.shape[0] * image.shape[1]:
        crop = _crop(image, best)
        if crop is not None:
            return crop, best_cls
    return image, None  # the user probably uploaded a tight crop already


def rank_tracks(index: VideoIndex, query_emb: np.ndarray, query_cls: str | None, top_k: int = 30) -> list[dict]:
    """Score each track by its best few appearance matches against the query."""
    results = []
    for tr in index.tracks.values():
        if query_cls and tr.cls != query_cls:
            continue  # a photo of a person should never match a car
        sims = np.asarray(tr.embs) @ query_emb
        best = np.sort(sims)[::-1][:3]
        results.append((float(best.mean()), tr))
    results.sort(key=lambda r: -r[0])
    if not results:
        return []
    # How far each score stands out from the typical (median) track. Only
    # meaningful with enough tracks; with a handful it is mostly noise.
    scores = np.array([s for s, _ in results])
    median = float(np.median(scores))
    spread = float(np.median(np.abs(scores - median))) or 0.02
    many = len(results) >= MIN_TRACKS_FOR_OUTLIER_TEST
    out = []
    for s, tr in results[:top_k]:
        z = (s - median) / (1.4826 * spread)
        out.append({
            "track_id": tr.id, "cls": tr.cls, "start": round(tr.first_t, 2), "end": round(tr.last_t, 2),
            "score": round(s, 3), "z": round(z, 2), "match": match_label(s, z if many else None),
            "boxes": tr.boxes,
        })
    return out


# DINOv2 cosine similarity between crops. Measured on a test clip: the same
# person scored 0.89 (even mirrored and re-lit); different people <= 0.60.
STRONG, POSSIBLE = 0.80, 0.65
MIN_TRACKS_FOR_OUTLIER_TEST = 15


def match_label(score: float, z: float | None = None) -> str:
    label = "strong" if score >= STRONG else "possible" if score >= POSSIBLE else "weak"
    # In a busy scene, a score that doesn't stand out from everyone else is
    # likely similar clothing rather than the same subject: downgrade it.
    if z is not None and z < 2.0 and label != "weak":
        label = "possible" if label == "strong" else "weak"
    return label
