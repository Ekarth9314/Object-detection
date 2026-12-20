# Models

Put YOLO weights (`.pt`) here. Every file in this folder appears in the app's model picker.

- `yolov8n.pt` / `yolov8s.pt`: COCO (80 classes). If missing, they download automatically.
- `best.pt`: custom-trained model. Weights are git-ignored; publish them as a GitHub release asset.

Choose the default model with the `VG_MODEL` environment variable.
