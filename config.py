import os

FRAME_SKIP = 4
SMOOTHING_WINDOW = 6
WEBCAM_BACKEND = "retinaface"
FILE_BACKEND = "retinaface"
YOLO_MODEL_PATH = "yolov8n_100e.pt"

# YOLO face detection confidence threshold.
# Lower = catches more faces (better for compressed RTSP streams), higher = fewer false positives.
YOLO_CONF = float(os.environ.get("YOLO_CONF", "0.3"))

# RTSP Streaming Configuration (MediaMTX)
# Default path for MediaMTX is /live for input and /annotated for output
RTSP_URL = os.environ.get("RTSP_URL", "rtsp://localhost:8554/live")
RTSP_OUTPUT_URL = os.environ.get("RTSP_OUTPUT_URL", "rtsp://localhost:8554/annotated")
RTSP_CONNECT_TIMEOUT = int(os.environ.get("RTSP_CONNECT_TIMEOUT", "10"))

# YOLO Device Configuration
# Set to 'cpu', 'cuda', or 'auto' (recommended)
YOLO_DEVICE = os.environ.get("YOLO_DEVICE", "auto")

FALLBACK_TO_GUI = os.environ.get("FALLBACK_TO_GUI", "True").lower() == "true"

# Set SKIP_GT=1 to disable ground truth calibration prompt (e.g. for fully automated runs).
SKIP_GT = os.environ.get("SKIP_GT", "0") == "1"
