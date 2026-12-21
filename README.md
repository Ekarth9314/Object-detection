# VisionGuard

**Real-time object detection that tells you what matters: what's there, how far away, which side, and whether it's coming at you.**

VisionGuard combines **YOLO26** detection, **ByteTrack** tracking and **Depth Anything V2** metric depth into a product with three modes:

| Mode | For | What it does |
|---|---|---|
| **Vision Assist** | Blind and low-vision users | Spoken guidance: *"Chair ahead, 1 metre."* · *"Person approaching from your left."* A **"What's around me?"** button uses an open-vocabulary model (~4,600 object types) to describe the scene in clock positions: *"a stop sign at 11 o'clock, 9.5 metres"*. |
| **Workplace Safety** | Factories, warehouses, sites | Draw restricted zones on the video; get alerts for intrusions, occupancy limits and missing PPE (with a PPE-trained model). Incidents are logged with snapshots. |
| **Driver Assist** | Dashcams, cyclists | Time-to-collision warnings, tailgating and pedestrian-in-path alerts. Upload dashcam footage and get an annotated video plus an alert timeline. |
| **CCTV Subject Search** | Security teams, investigators | Upload hours of footage once, then upload a **photo of a person, vehicle or bag** and get every time it appears, ranked, with a clickable timeline. Replaces scrubbing through recordings by hand. |

![CCTV subject search: both appearances of the subject found and highlighted](docs/cctv-search.jpg)

## Highlights

- **Browser camera, server GPU.** The web app captures the visitor's own camera and streams JPEG frames over a WebSocket; only JSON comes back and boxes are drawn client-side. It works on phones, and it can be deployed (unlike `cv2.VideoCapture(0)`, which reads the *server's* camera).
- **Multi-object tracking (ByteTrack)** gives every object a stable ID, so the app can measure **approach speed** (least-squares slope over a 1 s window) and **time-to-collision**.
- **Metric depth estimation** (Depth Anything V2, indoor or outdoor variant per mode) gives a distance in metres for *every* object, including ones cut off by the frame edge. The old approach (pinhole model with a typical object height) badly misjudges a person sitting at a laptop, because only their head and shoulders are visible; it remains as a fallback when depth is off or on CPU. An in-app **calibration** step corrects the depth scale (or focal length) for your camera.
- **Two detectors, each where it's best:** fast YOLO26n (80 classes) for live alerts, and YOLOE-26 prompt-free (~4,600 classes, filtered for confidence and non-object labels like "floor" or "clip art") on demand for scene descriptions.
- **Alerts that don't nag:** keyed on *what and where* ("vehicle ahead", not tracker ID #17), with cooldowns and **instant escalation** from warning to danger. Speech never queues stale messages.
- **CCTV subject search (re-identification):** the video is indexed once (YOLO26 detection, ByteTrack tracking, and DINOv2 appearance embeddings for a few crops per track), so each query is a fast similarity ranking (~0.2 s). One result per track gives time ranges, not single frames. A query photo of a person is only compared with people, and a car only with vehicles. Large uploads stream to disk, and a browser-playable H.264 preview is generated during indexing.
- **Per-user sessions:** one shared GPU model, separate tracker, calibration and alert state per visitor.
- **Hardware-aware precision:** at startup the server times FP32 vs FP16 and picks the faster one (see the benchmarks below for why).
- **Fast video export:** H.264 through FFmpeg at ~3 ms/frame, 30× faster than OpenCV's VP8 writer and browser-playable.

## Model choice

Detector comparison on COCO128 (`scripts/compare_models.py`, GTX 1650, batch 1). COCO128 is a small sample drawn from COCO's training set, so treat this as a sanity check rather than an official benchmark:

| Model | mAP50 | mAP50-95 | Inference (ms) | Params (M) |
|---|---:|---:|---:|---:|
| YOLOv8n | 0.605 | 0.450 | 21.6 | 3.2 |
| **YOLO26n** (default) | **0.654** | **0.490** | **18.9** | **2.6** |
| YOLOv8s | 0.766 | 0.590 | 38.0 | 11.2 |
| YOLO26s | 0.753 | 0.571 | 33.0 | 10.0 |

YOLO26n beats YOLOv8n on accuracy *and* speed with fewer parameters, so it's the default. Depth Anything V2 Metric Small adds ~45 ms/frame at 308 px; depth is refreshed every 2nd frame, giving **~19 FPS end-to-end** with depth on and ~40 FPS with it off.

### Search accuracy check

A test clip with known ground truth (7 appearances of 6 people; subject A appears twice, the second time mirrored and walking the other way, with sensor noise and H.264 compression) was searched using a *different, brightened and re-cropped* photo of A:

| Track | True subject? | Similarity | Label |
|---|---|---:|---|
| 0:02 – 0:07 | ✅ A | 0.85 | strong |
| 0:22 – 0:27 | ✅ A (mirrored) | 0.83 | strong |
| best other person | ❌ | 0.59 | weak |

Both appearances ranked first and second, with a clear gap to everyone else. This is one synthetic clip, not a benchmark: real CCTV (low resolution, top-down angles, uniforms, night IR) will be harder, and an evaluation on a public re-ID dataset (e.g. Market-1501) is on the roadmap.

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
| `VG_MODEL` | `yolo26n.pt` | default model (any `.pt` in `models/` is selectable in the UI) |
| `VG_DEPTH` | `auto` | depth model for distance: `auto` = on with a GPU, `1` = always, `0` = off (size-based) |
| `VG_SAVE_SNAPSHOTS` | `1` | save snapshots for Safety-mode danger events |
| `VG_MAX_UPLOAD_MB` | `100` | upload size limit |
| `VG_MAX_VIDEO_SECONDS` | `120` | longest video section processed (Video tab) |
| `VG_SEARCH_MAX_MINUTES` | `60` | longest CCTV footage indexed for search |
| `VG_SEARCH_MAX_UPLOAD_MB` | `2000` | CCTV upload size limit |

### Docker

```bash
docker build -t visionguard .
docker run -p 7860:7860 visionguard
```

The image is CPU-only and runs as a non-root user on port 7860, so it deploys to **Hugging Face Spaces** (Docker SDK), Render or Railway as-is.

## Tests

```bash
pytest -q        # 24 tests: geometry, tracking, alerts, all modes, depth, descriptions, search ranking
```

CI (GitHub Actions) runs the linter and tests on every push.

## Limitations and roadmap

- Distance comes from a single camera, so it's an **estimate**. Accuracy hasn't been measured against ground truth yet; next step is a tape-measure evaluation at 1–10 m, comparing depth-model and size-based distances before and after calibration.
- CCTV search matches on appearance: someone who changes clothes between sightings won't be matched. Search by text description ("man in a red jacket") is a natural next step.
- PPE alerts need a PPE-trained model in `models/`; the bundled `best.pt` is a single-class vehicle detector.
- TensorRT export is supported by the benchmark script but not yet wired into the server.
- **Not a certified safety device.** Use it as an aid, never as the only safeguard.
