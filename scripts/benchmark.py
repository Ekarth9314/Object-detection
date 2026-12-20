"""Benchmark inference speed across formats and precisions.

Usage:
    python scripts/benchmark.py                       # PyTorch FP32 vs FP16
    python scripts/benchmark.py --onnx --tensorrt     # also export and time ONNX / TensorRT
    python scripts/benchmark.py --model yolov8s.pt --runs 300

Prints a Markdown table you can paste straight into the README.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from visionguard.engine import precision_kwargs, resolve_model  # noqa: E402


def bench(model, frames, device, half, imgsz, runs, warmup=20):
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, device=device, verbose=False, **precision_kwargs(half))
    times = []
    for i in range(runs):
        f = frames[i % len(frames)]
        t0 = time.perf_counter()
        model.predict(f, imgsz=imgsz, device=device, verbose=False, **precision_kwargs(half))
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "mean": statistics.mean(times),
        "p50": times[len(times) // 2],
        "p95": times[int(len(times) * 0.95)],
        "fps": 1000 / statistics.mean(times),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--tensorrt", action="store_true")
    ap.add_argument("--video", help="optional video to take real frames from")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device != "cpu" else "CPU"

    frames = []
    if args.video:
        import cv2
        cap = cv2.VideoCapture(args.video)
        while len(frames) < 100:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    if not frames:
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(10)]

    path = resolve_model(args.model)
    rows = []
    model = YOLO(path)
    rows.append(("PyTorch FP32", bench(model, frames, device, False, args.imgsz, args.runs)))
    if device != "cpu":
        rows.append(("PyTorch FP16", bench(model, frames, device, True, args.imgsz, args.runs)))

    if args.onnx:
        onnx_path = model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True)
        rows.append(("ONNX Runtime", bench(YOLO(onnx_path, task="detect"), frames, device, False, args.imgsz, args.runs)))

    if args.tensorrt and device != "cpu":
        engine = YOLO(path).export(format="engine", imgsz=args.imgsz, half=True, workspace=2)
        rows.append(("TensorRT FP16", bench(YOLO(engine, task="detect"), frames, device, True, args.imgsz, args.runs)))

    base = rows[0][1]["mean"]
    print(f"\n**{Path(args.model).name} @ {args.imgsz}px on {gpu}** ({args.runs} runs, end-to-end incl. pre/post-processing)\n")
    print("| Backend | Mean (ms) | p50 | p95 | FPS | Speed-up |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, r in rows:
        print(f"| {name} | {r['mean']:.1f} | {r['p50']:.1f} | {r['p95']:.1f} | {r['fps']:.0f} | {base / r['mean']:.2f}x |")


if __name__ == "__main__":
    main()
