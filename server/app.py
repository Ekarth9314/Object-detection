"""VisionGuard web server.

Run:  uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from visionguard import __version__
from visionguard.annotate import draw
from visionguard.config import DEFAULT_MODEL, KNOWN_HEIGHTS_M
from visionguard.engine import MODELS_DIR, Detector, Session
from visionguard.geometry import calibrate_focal
from visionguard.modes import MODES

from .events import SNAP_DIR, EventLog
from .video import VideoSink

log = logging.getLogger("visionguard")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_MB = int(os.getenv("VG_MAX_UPLOAD_MB", "100"))
MAX_VIDEO_SECONDS = int(os.getenv("VG_MAX_VIDEO_SECONDS", "120"))
SAVE_SNAPSHOTS = os.getenv("VG_SAVE_SNAPSHOTS", "1") == "1"

app = FastAPI(title="VisionGuard", version=__version__)
events = EventLog()

# ------------------------------------------------------------------ models
_detectors: dict[str, Detector] = {}
_det_lock = threading.Lock()


def available_models() -> list[str]:
    local = sorted(p.name for p in MODELS_DIR.glob("*.pt"))
    return local or [DEFAULT_MODEL]


def get_detector(name: str | None = None) -> Detector:
    name = name or os.getenv("VG_MODEL", DEFAULT_MODEL)
    if name not in available_models() and name != DEFAULT_MODEL:
        raise HTTPException(400, f"unknown model {name!r}")
    with _det_lock:
        if name not in _detectors:
            log.info("loading model %s", name)
            _detectors[name] = Detector(name)
        return _detectors[name]


@app.on_event("startup")
def _warm() -> None:
    d = get_detector()
    log.info("model %s ready on %s (precision %s, timings %s)", d.model_name, d.device,
             "fp16" if d.half else "fp32", {k: round(v, 1) for k, v in d.timings_ms.items()})


# ------------------------------------------------------------------ REST
@app.get("/api/health")
def health():
    d = get_detector()
    return {"status": "ok", "version": __version__, "model": d.model_name, "device": d.device,
            "precision": "fp16" if d.half else "fp32"}


@app.get("/api/meta")
def meta():
    return {
        "modes": [
            {"name": k, "title": m.title, "description": m.description, "defaults": m.defaults}
            for k, m in MODES.items()
        ],
        "models": available_models(),
        "default_model": os.getenv("VG_MODEL", DEFAULT_MODEL),
        "calibration_classes": KNOWN_HEIGHTS_M,
    }


def _decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")
    return img


async def _read_limited(file: UploadFile) -> bytes:
    data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
    return data


@app.post("/api/detect")
async def detect_image(
    file: UploadFile = File(...),
    mode: str = Query("assist"),
    confidence: float = Query(0.35, ge=0.05, le=0.95),
    model: str | None = None,
    annotate: bool = True,
):
    """Detect objects in one uploaded image. Returns JSON (and an annotated JPEG as base64)."""
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {list(MODES)}")
    img = _decode_image(await _read_limited(file))
    sess = Session(get_detector(model), mode=mode, confidence=confidence)
    result = await asyncio.to_thread(sess.process, img)
    out = result.to_dict()
    if annotate:
        ok, buf = cv2.imencode(".jpg", draw(img, result), [cv2.IMWRITE_JPEG_QUALITY, 85])
        out["image"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    return out


# ------------------------------------------------------------------ video jobs
_jobs: dict[str, dict] = {}
JOB_DIR = Path(tempfile.gettempdir()) / "visionguard_jobs"
JOB_DIR.mkdir(exist_ok=True)


def _run_video_job(job_id: str, src: Path, mode: str, confidence: float, model: str | None) -> None:
    job = _jobs[job_id]
    cap = cv2.VideoCapture(str(src))
    try:
        if not cap.isOpened():
            raise RuntimeError("could not open video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        limit = int(fps * MAX_VIDEO_SECONDS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Keep output resolution modest so files stay small.
        scale = min(1.0, 1280 / max(w, 1))
        ow, oh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
        writer = VideoSink(JOB_DIR / job_id, fps, ow, oh)

        sess = Session(get_detector(model), mode=mode, confidence=confidence)
        timeline: list[dict] = []
        counts: dict[str, int] = {}
        i = 0
        while i < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if scale < 1:
                frame = cv2.resize(frame, (ow, oh))
            t = i / fps  # video time, so speeds are correct even if processing is slow
            res = sess.process(frame, t=t)
            writer.write(draw(frame, res))
            for a in res.alerts:
                timeline.append({"t": round(t, 2), "level": a.level, "kind": a.kind, "message": a.message})
            for d in res.detections:
                counts[d.cls] = max(counts.get(d.cls, 0), sum(x.cls == d.cls for x in res.detections))
            i += 1
            if i % 10 == 0:
                job["progress"] = round(i / max(1, min(total or limit, limit)), 3)
        writer.close()
        job.update(status="done", progress=1.0, output=writer.path.name, frames=i, alerts=timeline[:500],
                   max_counts=counts, truncated=i >= limit, playable=writer.browser_playable)
    except Exception as e:  # report the failure to the client instead of hanging
        log.exception("video job failed")
        job.update(status="error", error=str(e))
    finally:
        cap.release()
        src.unlink(missing_ok=True)


@app.post("/api/video")
async def detect_video(
    file: UploadFile = File(...),
    mode: str = Query("driver"),
    confidence: float = Query(0.35, ge=0.05, le=0.95),
    model: str | None = None,
):
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {list(MODES)}")
    data = await _read_limited(file)
    job_id = uuid.uuid4().hex[:12]
    src = JOB_DIR / f"{job_id}_in{Path(file.filename or 'x.mp4').suffix[:8]}"
    src.write_bytes(data)
    _jobs[job_id] = {"id": job_id, "status": "running", "progress": 0.0, "created": time.time()}
    threading.Thread(target=_run_video_job, args=(job_id, src, mode, confidence, model), daemon=True).start()
    return {"job": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "no such job")
    return job


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str):
    job = _jobs.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(404, "video not ready")
    path = JOB_DIR / job["output"]
    media = "video/webm" if path.suffix == ".webm" else "video/mp4"
    return FileResponse(path, media_type=media, filename=f"visionguard_{job_id}{path.suffix}")


# ------------------------------------------------------------------ events
@app.get("/api/events")
def list_events(session: str = Query(..., min_length=8), limit: int = Query(50, le=500)):
    """Events for one session only: visitors never see each other's snapshots."""
    return events.recent(session=session, limit=limit)


@app.get("/api/snapshots/{name}")
def snapshot(name: str):
    path = (SNAP_DIR / name).resolve()
    if path.parent != SNAP_DIR.resolve() or not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


# ------------------------------------------------------------------ live websocket
@app.websocket("/ws")
async def live(ws: WebSocket):
    """Live protocol.

    Client -> server: binary = one JPEG frame; text = JSON command
      {"type": "config", "mode": "assist", "confidence": 0.35, "model": "yolov8n.pt", "params": {...}}
      {"type": "calibrate", "distance_m": 2.0, "cls": "person"}
      {"type": "reset"}
    Every result carries a "summary"; the client speaks it for "What's around me?".
    Server -> client: JSON {"type": "result", ...} after every frame, so the client
    sends the next frame only when the previous one is done (natural back-pressure).
    """
    await ws.accept()
    sid = ws.query_params.get("session") or uuid.uuid4().hex
    sess = Session(await asyncio.to_thread(get_detector))
    pending_calibration: dict | None = None
    last = time.perf_counter()
    fps = 0.0
    await ws.send_json({"type": "hello", "session": sid, "device": sess.detector.device,
                        "model": sess.detector.model_name})
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text"):
                cmd = json.loads(msg["text"])
                kind = cmd.get("type")
                if kind == "config":
                    if cmd.get("model") and cmd["model"] != sess.detector.model_name:
                        det = await asyncio.to_thread(get_detector, cmd["model"])
                        cam = sess.camera
                        sess = Session(det, mode=sess.mode_name, confidence=sess.confidence)
                        sess.camera = cam
                    if cmd.get("mode"):
                        sess.set_mode(cmd["mode"])
                    if cmd.get("confidence") is not None:
                        sess.confidence = float(min(0.95, max(0.05, cmd["confidence"])))
                    cal = cmd.get("calibration") or {}
                    if cal.get("focal_px") and cal.get("ref_width") and (
                        sess.camera is None or sess.camera.focal_px != float(cal["focal_px"])
                    ):
                        sess.calibrate(float(cal["focal_px"]), int(cal["ref_width"]))
                    for mname, params in (cmd.get("params") or {}).items():
                        if mname in sess.modes:
                            sess.modes[mname].update_params(**params)
                    await ws.send_json({"type": "config_ok", "mode": sess.mode_name,
                                        "model": sess.detector.model_name})
                elif kind == "calibrate":
                    pending_calibration = cmd
                elif kind == "reset":
                    sess.reset()
                continue

            data = msg.get("bytes")
            if not data:
                continue
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            res = await asyncio.to_thread(sess.process, frame)

            if pending_calibration is not None:
                await ws.send_json(_calibrate(sess, res, frame, pending_calibration))
                pending_calibration = None

            if SAVE_SNAPSHOTS and sess.mode_name == "safety":
                for a in res.alerts:
                    if a.level == "danger":
                        zones = sess.mode.params.get("zones")
                        await asyncio.to_thread(events.add, sid, sess.mode_name, a.level, a.kind, a.message,
                                                draw(frame, res, zones))
                        break

            now = time.perf_counter()
            fps = 0.8 * fps + 0.2 * (1 / max(now - last, 1e-3)) if fps else 1 / max(now - last, 1e-3)
            last = now
            out = res.to_dict()
            out.update(type="result", fps=round(fps, 1))
            await ws.send_json(out)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("websocket session %s crashed", sid)
        await ws.close(code=1011)


def _calibrate(sess: Session, res, frame, cmd) -> dict:
    cls = cmd.get("cls", "person")
    dist = float(cmd.get("distance_m", 0))
    real_h = float(cmd.get("height_m") or KNOWN_HEIGHTS_M.get(cls, 0))
    cands = [d for d in res.detections if d.cls == cls and not d.truncated]
    if not cands or dist <= 0 or real_h <= 0:
        return {"type": "calibrated", "ok": False,
                "error": f"No fully visible {cls} found. Make sure the whole {cls} is in frame."}
    target = max(cands, key=lambda d: d.box[3] - d.box[1])
    px = target.box[3] - target.box[1]
    focal = calibrate_focal(px, dist, real_h)
    sess.calibrate(focal, frame.shape[1])
    return {"type": "calibrated", "ok": True, "focal_px": round(focal, 1), "ref_width": frame.shape[1]}


# ------------------------------------------------------------------ static UI
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(Exception)
async def _unhandled(request, exc):
    log.exception("unhandled error")
    return JSONResponse({"detail": "internal error"}, status_code=500)
