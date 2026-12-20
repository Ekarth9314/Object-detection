# VisionGuard

**Real-time object detection that tells you what matters: what's there, how far away, which side, and whether it's coming at you.**

VisionGuard turns a YOLOv8 detector into a product with three modes:

| Mode | For | What it does |
|---|---|---|
| **Vision Assist** | Blind and low-vision users | Spoken guidance: *"Chair ahead, 1 metre."* · *"Person approaching from your left."* A **"What's around me?"** button describes the scene in clock positions. |
| **Workplace Safety** | Factories, warehouses, sites | Draw restricted zones on the video; get alerts for intrusions, occupancy limits and missing PPE (with a PPE-trained model). Incidents are logged with snapshots. |
| **Driver Assist** | Dashcams, cyclists | Time-to-collision warnings, tailgating and pedestrian-in-path alerts. Upload dashcam footage and get an annotated video plus an alert timeline. |

![Video analysis in Driver Assist mode](docs/video-mode.jpg)

## Highlights

- **Browser camera, server GPU.** The web app captures the visitor's own camera and streams JPEG frames over a WebSocket; only JSON comes back and boxes are drawn client-side. It works on phones, and it can be deployed (unlike `cv2.VideoCapture(0)`, which reads the *server's* camera).
- **Multi-object tracking (ByteTrack)** gives every object a stable ID, so the app can measure **approach speed** (least-squares slope over a 1 s window) and **time-to-collision**.
- **Distance estimation** with a pinhole camera model, using object **height** (stable across viewing angles, unlike width). There's an in-app **calibration** step (stand a person at a known distance) and the calibration scales with stream resolution. Boxes cut off by the frame edge are marked as upper bounds (`<3.2m`).
- **Alerts that don't nag:** keyed on *what and where* ("vehicle ahead", not tracker ID #17), with cooldowns and **instant escalation** from warning to danger. Speech never queues stale messages.
- **Per-user sessions:** one shared GPU model, separate tracker, calibration and alert state per visitor.
- **Hardware-aware precision:** at startup the server times FP32 vs FP16 and picks the faster one (see the benchmarks below for why).
- **Fast video export:** H.264 through FFmpeg at ~3 ms/frame, 30× faster than OpenCV's VP8 writer and browser-playable.

## Benchmarks

Measured with `scripts/benchmark.py` on a laptop **NVIDIA GTX 1650 (4 GB)**: 640px input, 200 runs, end-to-end including pre- and post-processing.

| Model | FP32 | FP16 |
|---|---:|---:|
| YOLOv8n | **11.5 ms (87 FPS)** | 22.2 ms (45 FPS) |
| YOLOv8s | **15.5 ms (65 FPS)** | 47.8 ms (21 FPS) |

**Finding:** FP16 is 2–3× *slower* on this GPU. Turing GTX cards have no Tensor Cores, so half precision doesn't pay off. Assuming "FP16 is always faster" cost 50% of throughput, which is why the server now measures instead of assuming. Live result after the fix: **40 FPS end-to-end** over the WebSocket (26 ms round trip), up from 28 FPS.

| Pipeline stage (per frame) | Before | After |
|---|---:|---:|
| Video encoding (OpenCV VP8 → FFmpeg H.264) | 79 ms | 2.5 ms |
| 4 s test clip, total processing | 13.6 s | 4.0 s |
| Output size | 6.7 MB | 0.5 MB |

## Architecture

```
 Browser (index.html + app.js)                         Server (FastAPI)
 ┌──────────────────────────────┐   JPEG frames    ┌──────────────────────────────────────────┐
 │ getUserMedia camera          │ ───────────────► │ /ws  WebSocket (one Session per visitor) │
 │ canvas overlay: boxes, zones │ ◄─────────────── │   Detector (YOLOv8, shared, thread-safe) │
 │ speech + beep alerts         │   JSON results   │   → ByteTrack → distance / bearing       │
 │ image & video upload         │                  │   → MotionTracker (speed, TTC)           │
 └──────────────────────────────┘                  │   → Mode.evaluate → AlertManager         │
                                                   │ /api/detect   image → JSON + annotated   │
                                                   │ /api/video    background job → H.264     │
                                                   │ /api/events   SQLite log + snapshots     │
                                                   └──────────────────────────────────────────┘
```

```
visionguard/            core library (no web code)
  engine.py             Detector + per-user Session pipeline
  geometry.py           pinhole model, calibration, bearing, clock positions
  tracking.py           smoothed distance, approach speed, time-to-collision
  alerts.py             cooldowns and escalation
  modes/                assist.py · safety.py · driver.py
  annotate.py           drawing for exported images and videos
server/                 FastAPI app, video encoder, event log, static web UI
scripts/benchmark.py    FP32 / FP16 / ONNX / TensorRT benchmark → Markdown table
tests/                  unit tests for geometry, tracking, alerts and every mode
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # or /whl/cpu
pip install -r requirements.txt
uvicorn server.app:app --port 8000
```

Open http://localhost:8000. Browsers only allow camera access on `localhost` or HTTPS.

| Env var | Default | Meaning |
|---|---|---|
| `VG_MODEL` | `yolov8n.pt` | default model (any `.pt` in `models/` is selectable in the UI) |
| `VG_SAVE_SNAPSHOTS` | `1` | save snapshots for Safety-mode danger events |
| `VG_MAX_UPLOAD_MB` | `100` | upload size limit |
| `VG_MAX_VIDEO_SECONDS` | `120` | longest video section processed |

### Docker

```bash
docker build -t visionguard .
docker run -p 7860:7860 visionguard
```

The image is CPU-only and runs as a non-root user on port 7860, so it deploys to **Hugging Face Spaces** (Docker SDK), Render or Railway as-is.

## Tests

```bash
pytest -q        # 20 tests: geometry, tracking, alert cooldowns, all three modes
```

CI (GitHub Actions) runs the linter and tests on every push.

## Limitations and roadmap

- Distance comes from a single camera and assumes typical object heights, so it's an **estimate** and is less accurate for unusual sizes (children, small cars). Accuracy hasn't been measured against ground truth yet; next step is a tape-measure evaluation at 1–10 m, then fusing with a monocular depth model (Depth Anything V2).
- PPE alerts need a PPE-trained model in `models/`; the bundled `best.pt` is a single-class vehicle detector.
- TensorRT export is supported by the benchmark script but not yet wired into the server.
- **Not a certified safety device.** Use it as an aid, never as the only safeguard.
