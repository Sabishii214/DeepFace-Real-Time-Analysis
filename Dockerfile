FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive

# Install only necessary runtime dependencies for OpenCV and FFmpeg
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code (needed so download_models.py can import from it)
COPY . .

# Environment optimizations
ENV TF_CPP_MIN_LOG_LEVEL=2
# Store YOLO config/models inside the image (not in a volume)
ENV YOLO_CONFIG_DIR=/root/.config/Ultralytics
# Store DeepFace weights inside the image
ENV DEEPFACE_HOME=/root

# Pre-download all models at build time so the container is fully self-contained.
# Models are stored in /root/.deepface/weights/ and /root/.config/Ultralytics/
RUN python download_models.py

CMD ["python", "main.py"]
