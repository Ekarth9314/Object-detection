"""Compare detectors on accuracy (mAP on a labelled dataset) and speed.

Usage:
    python scripts/compare_models.py yolov8n.pt yolo26n.pt yolov8s.pt yolo26s.pt
    python scripts/compare_models.py --data coco.yaml yolo26n.pt   # full COCO val (large download)

Prints a Markdown table for the README.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from visionguard.engine import resolve_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default="coco128.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for name in args.models:
        m = YOLO(resolve_model(name))
        r = m.val(data=args.data, imgsz=args.imgsz, device=device, batch=1, verbose=False, plots=False)
        params = sum(p.numel() for p in m.model.parameters()) / 1e6
        rows.append((name, r.box.map50, r.box.map, r.speed["inference"], params))

    gpu = torch.cuda.get_device_name(0) if device == 0 else "CPU"
    print(f"\n**{args.data} @ {args.imgsz}px on {gpu}** (batch 1)\n")
    print("| Model | mAP50 | mAP50-95 | Inference (ms) | Params (M) |")
    print("|---|---:|---:|---:|---:|")
    for name, m50, m, ms, p in rows:
        print(f"| {name} | {m50:.3f} | {m:.3f} | {ms:.1f} | {p:.1f} |")


if __name__ == "__main__":
    main()
