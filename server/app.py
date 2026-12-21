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

# Hugging Face's Xet transfer backend can stall at 0 bytes on some networks;
# plain HTTPS downloads are reliable everywhere. Override by setting the variable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from visionguard import __version__
from visionguard.annotate import draw
from visionguard.config import DEFAULT_MODEL, KNOWN_HEIGHTS_M
from visionguard.depth import DepthEstimator, box_depth
from visionguard.describe import DESCRIBER_MODEL
from visionguard.engine import MODELS_DIR, Detector, Session
from visionguard.geometry import calibrate_focal
from visionguard.modes import MODES
from visionguard.search import EMBED_MODEL, Embedder, build_index, query_crop, rank_tracks

from .events import SNAP_DIR, EventLog
from .video import VideoSink

log = logging.getLogger("visionguard")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_MB = int(os.getenv("VG_MAX_UPLOAD_MB", "100"))
MAX_VIDEO_SECONDS = int(os.getenv("VG_MAX_VIDEO_SECONDS", "120"))
SAVE_SNAPSHOTS = os.getenv("VG_SAVE_SNAPSHOTS", "1") == "1"

app = FastAPI(title="VisionGuard", version=__version__)


@app.middleware("http")
async def _revalidate_ui(request, call_next):
    """Make browsers re-check the UI files, so an update never runs with stale JS/CSS."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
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


def get_describer() -> Detector:
    """Open-vocabulary model for 'What's around me?' (loaded on first use)."""
    return get_detector(DESCRIBER_MODEL)


# Depth: "auto" = on when a GPU is present (it is too slow on most CPUs for live use).
_depth: dict[str, DepthEstimator | None] = {}
_depth_lock = threading.Lock()


def depth_enabled() -> bool:
    flag = os.getenv("VG_DEPTH", "auto").lower()
    if flag in ("0", "false", "off"):
        return False
    if flag == "auto":
        import torch

        return torch.cuda.is_available()
    return True


_depth_loading: set[str] = set()


def _load_depth(scene: str) -> None:
    try:
        log.info("loading %s depth model", scene)
        model = DepthEstimator(scene)
        log.info("%s depth model ready", scene)
    except Exception as e:  # missing transformers, no network, etc.
        log.warning("%s depth model unavailable (%s)", scene, e)
        model = None
    with _depth_lock:
        _depth[scene] = model
        _depth_loading.discard(scene)


def get_depth(mode: str, wait: bool = False) -> DepthEstimator | None:
    """Indoor depth model for Assist/Safety, outdoor for Driver. None if disabled or unavailable.

    Models load in a background thread so a slow download never blocks requests;
    until the outdoor model is ready, the indoor one stands in for it.
    """
    if not depth_enabled():
        return None
    scene = "outdoor" if mode == "driver" else "indoor"
    if wait:
        with _depth_lock:
            need = scene not in _depth and scene not in _depth_loading
            if need:
                _depth_loading.add(scene)
        if need:
            _load_depth(scene)
    with _depth_lock:
        if scene not in _depth and scene not in _depth_loading:
            _depth_loading.add(scene)
            threading.Thread(target=_load_depth, args=(scene,), daemon=True).start()
        model = _depth.get(scene)
        return model if model is not None or scene == "indoor" else _depth.get("indoor")


def new_session(mode: str = "assist", model: str | None = None, confidence: float = 0.35,
                use_depth: bool = True) -> Session:
    return Session(get_detector(model), mode=mode, confidence=confidence,
                   depth=get_depth(mode) if use_depth else None)


@app.on_event("startup")
def _warm() -> None:
    d = get_detector()
    log.info("model %s ready on %s (precision %s, timings %s)", d.model_name, d.device,
             "fp16" if d.half else "fp32", {k: round(v, 1) for k, v in d.timings_ms.items()})
    dep = get_depth("assist", wait=True)  # indoor model is the default; load it before serving
    log.info("distance method: %s", f"depth model ({dep.scene})" if dep else "object size")


# ------------------------------------------------------------------ REST
@app.get("/api/health")
def health():
    d = get_detector()
    dep = get_depth("assist")
    return {"status": "ok", "version": __version__, "model": d.model_name, "device": d.device,
            "precision": "fp16" if d.half else "fp32",
            "distance": f"depth ({dep.scene})" if dep else "object size"}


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
        "depth_available": get_depth("assist") is not None,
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
    sess = await asyncio.to_thread(new_session, mode, model, confidence)
    result = await asyncio.to_thread(sess.process, img)
    out = result.to_dict()
    if mode == "assist":
        out["description"] = await asyncio.to_thread(sess.describe_scene, get_describer())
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

        sess = new_session(mode, model, confidence)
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


# ------------------------------------------------------------------ CCTV subject search
MAX_SEARCH_MINUTES = float(os.getenv("VG_SEARCH_MAX_MINUTES", "60"))
MAX_SEARCH_UPLOAD_MB = int(os.getenv("VG_SEARCH_MAX_UPLOAD_MB", "2000"))
_search_jobs: dict[str, dict] = {}
_embedder: Embedder | None = None
_emb_lock = threading.Lock()


def get_embedder() -> Embedder:
    global _embedder
    with _emb_lock:
        if _embedder is None:
            log.info("loading appearance embedder %s", EMBED_MODEL)
            _embedder = Embedder()
        return _embedder


def _run_index_job(job_id: str, src: Path, sample_fps: float) -> None:
    job = _search_jobs[job_id]
    try:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        scale = min(1.0, 960 / max(w, 1))
        every = max(1, round(fps / 12))  # preview at ~12 fps keeps files small
        sink = VideoSink(JOB_DIR / f"search_{job_id}", fps / every, int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
        job["status_text"] = "Loading models…"
        det, emb = get_detector(), get_embedder()
        job["status_text"] = "Indexing…"
        index = build_index(
            str(src), det, emb, sample_fps=sample_fps, max_seconds=MAX_SEARCH_MINUTES * 60,
            preview_sink=sink, preview_every=every,
            progress=lambda p: job.update(progress=round(min(p, 0.99), 3)),
        )
        sink.close()
        index.preview = str(sink.path)
        job.update(status="done", progress=1.0, index=index, summary=index.summary())
    except Exception as e:
        log.exception("index job failed")
        job.update(status="error", error=str(e))
    finally:
        src.unlink(missing_ok=True)


@app.post("/api/search/index")
async def search_index(file: UploadFile = File(...), sample_fps: float = Query(4.0, ge=1, le=15)):
    """Upload CCTV footage to index it for subject search (runs in the background)."""
    # Keep memory bounded: drop the oldest finished indexes.
    done = sorted((j for j in _search_jobs.values() if j["status"] != "running"), key=lambda j: j["created"])
    for j in done[:-4]:
        _search_jobs.pop(j["id"], None)
    job_id = uuid.uuid4().hex[:12]
    src = JOB_DIR / f"{job_id}_cctv{Path(file.filename or 'x.mp4').suffix[:8]}"
    # Stream to disk: CCTV exports are often several hundred MB.
    size = 0
    with open(src, "wb") as f:
        while chunk := await file.read(4 * 1024 * 1024):
            size += len(chunk)
            if size > MAX_SEARCH_UPLOAD_MB * 1024 * 1024:
                f.close()
                src.unlink(missing_ok=True)
                raise HTTPException(413, f"video larger than {MAX_SEARCH_UPLOAD_MB} MB")
            f.write(chunk)
    _search_jobs[job_id] = {"id": job_id, "status": "running", "progress": 0.0, "created": time.time(),
                            "status_text": "Starting…"}
    threading.Thread(target=_run_index_job, args=(job_id, src, sample_fps), daemon=True).start()
    return {"job": job_id}


def _search_job(job_id: str, ready: bool = True) -> dict:
    job = _search_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "no such search index (it may have expired)")
    if ready and job["status"] != "done":
        raise HTTPException(409, "index not ready")
    return job


@app.get("/api/search/{job_id}")
def search_status(job_id: str):
    job = _search_job(job_id, ready=False)
    return {k: v for k, v in job.items() if k != "index"}


@app.get("/api/search/{job_id}/video")
def search_video(job_id: str):
    path = Path(_search_job(job_id)["index"].preview)
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/search/{job_id}/query")
async def search_query(job_id: str, file: UploadFile = File(...), same_type_only: bool = True):
    """Find a subject (photo of a person, vehicle or bag) in an indexed video."""
    index = _search_job(job_id)["index"]
    img = _decode_image(await _read_limited(file))
    det, emb = get_detector(), get_embedder()
    crop, cls = await asyncio.to_thread(query_crop, img, det)
    q = (await asyncio.to_thread(emb.embed, [crop], True))[0]
    results = rank_tracks(index, q, cls if same_type_only else None)
    for r in results:
        thumb = index.tracks[r["track_id"]].thumb
        r["thumb"] = "data:image/jpeg;base64," + base64.b64encode(thumb).decode() if thumb else None
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {
        "subject": {"cls": cls, "thumb": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()},
        "results": results,
        "summary": index.summary(),
    }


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
    sess = await asyncio.to_thread(new_session)
    use_depth = True
    pending_calibration: dict | None = None
    last = time.perf_counter()
    fps = 0.0
    await ws.send_json({"type": "hello", "session": sid, "device": sess.detector.device,
                        "model": sess.detector.model_name,
                        "distance": f"depth ({sess.depth.scene})" if sess.depth else "object size"})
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
                        cam, scale = sess.camera, sess.depth_scale
                        sess = await asyncio.to_thread(new_session, sess.mode_name, cmd["model"], sess.confidence)
                        sess.camera, sess.depth_scale = cam, scale
                    if cmd.get("mode"):
                        sess.set_mode(cmd["mode"])
                    if "use_depth" in cmd:
                        use_depth = bool(cmd["use_depth"])
                    sess.depth = await asyncio.to_thread(get_depth, sess.mode_name) if use_depth else None
                    if cmd.get("confidence") is not None:
                        sess.confidence = float(min(0.95, max(0.05, cmd["confidence"])))
                    cal = cmd.get("calibration") or {}
                    if cal.get("focal_px") and cal.get("ref_width") and (
                        sess.camera is None or sess.camera.focal_px != float(cal["focal_px"])
                    ):
                        sess.calibrate(float(cal["focal_px"]), int(cal["ref_width"]), cal.get("depth_scale"))
                    for mname, params in (cmd.get("params") or {}).items():
                        if mname in sess.modes:
                            sess.modes[mname].update_params(**params)
                    await ws.send_json({"type": "config_ok", "mode": sess.mode_name,
                                        "model": sess.detector.model_name})
                elif kind == "calibrate":
                    pending_calibration = cmd
                elif kind == "reset":
                    sess.reset()
                elif kind == "describe":
                    desc = await asyncio.to_thread(sess.describe_scene, get_describer())
                    await ws.send_json({"type": "description", **desc})
                continue

            data = msg.get("bytes")
            if not data:
                continue
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            if use_depth:  # cheap lookup; picks up a model that finished loading in the background
                sess.depth = get_depth(sess.mode_name)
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
    with_depth = sess.last_depth is not None
    # With a depth model the object may be partly visible; without one we need its full height.
    cands = [d for d in res.detections if d.cls == cls and (with_depth or not d.truncated)]
    if not cands or dist <= 0 or real_h <= 0:
        need = "" if with_depth else "fully "
        return {"type": "calibrated", "ok": False,
                "error": f"No {need}visible {cls} found. Make sure the {cls} is in frame."}
    target = max(cands, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
    focal = sess.camera.focal_px if sess.camera else None
    if not target.truncated:
        focal = calibrate_focal(target.box[3] - target.box[1], dist, real_h)
    scale = None
    if with_depth and (raw := box_depth(sess.last_depth, target.box)):
        scale = dist / raw
        if not 0.3 < scale < 3.0:
            return {"type": "calibrated", "ok": False,
                    "error": f"The depth model measured {raw:.1f} m; that is too far from {dist} m. "
                             f"Check the distance and that the {cls} is the largest one in view."}
    ref_w = sess.camera.ref_width if sess.camera and target.truncated else frame.shape[1]
    sess.calibrate(focal or sess.camera.focal_px, ref_w, scale)
    return {"type": "calibrated", "ok": True, "focal_px": round(focal or sess.camera.focal_px, 1),
            "ref_width": ref_w, "depth_scale": round(scale, 3) if scale else None}


# ------------------------------------------------------------------ static UI
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(Exception)
async def _unhandled(request, exc):
    log.exception("unhandled error")
    return JSONResponse({"detail": "internal error"}, status_code=500)
