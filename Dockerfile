# CPU image, suitable for Hugging Face Spaces (Docker SDK), Render, Railway, Fly.io.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user (required by Hugging Face Spaces, good practice everywhere).
RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY --chown=app:app . .
# Pre-download the default model so the first visitor does not wait.
RUN mkdir -p models data && chown -R app:app models data \
    && su app -c "python -c \"from ultralytics import YOLO; YOLO('models/yolov8n.pt')\"" || true

USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT}"]
