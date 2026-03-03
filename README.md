# DeepFace Real-Time Analysis

A robust, real-time facial attribute analysis application using `deepface` and `OpenCV`. This tool detects faces from a webcam or video file and predicts Age, Gender, Emotion, and Race in real-time, with specialized weighting and stabilization features.## Features

- Attribute Analysis: Real-time Age, Gender, Emotion, and Race detection.
- YOLOv8 & CUDA: High-speed detection with automatic CPU fallback.
- RTSP Streaming: Low-latency dual-way streaming via MediaMTX.
- Wayland Fix: Optimized for Ubuntu/Wayland GUI stability.
- Smart Smoothing: Rolling window stabilizer for flicker-free UI.
- Benchmarking: Detailed CSV/TXT reports with Ground Truth accuracy.
- Modular structure:
  - `models/` — contains attribute-specific prediction code.
  - `utils/` — preprocessing, robust smoothing, detector wrappers.## Folder Structure

```text
DeepFace/
├── main.py
├── config.py
├── requirements.txt
├── Dockerfile
├── .gitignore
├── models/
│   ├── __init__.py
│   ├── age.py
│   ├── gender.py
│   ├── emotion.py
│   └── race.py
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── smoothing.py
│   ├── detector.py
│   └── yolo_detector.py
└── Output/
      ├──Webcam_Output
      │       ├── {Webcam_name}_annotated.mp4
      │       ├── {Webcam_name}_original.mp4
      │       ├── {Webcam_name}_report.txt
      │       └── {Webcam_name}_results.csv
      ├──General_Output
      │       ├── {video_name}_annotated.mp4
      │       └── {video_name}_results.csv
      └──{FolderName}_Output
              ├── {Image_name}_annotated.jpg
              ├── {Image_name}_report.txt
              └── {Image_name}_results.csv
```

# Installation

## Create a virtual environment (optional but recommended)
```bash
python -m venv .venv source 
.venv/bin/activate              # Linux / Mac 
.venv\Scripts\activate          # Windows
```

## Install Dependencies:
Ensure you have Python 3.8+ installed. It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```
Core dependencies: deepface, opencv-python, numpy, pandas, tensorflow, mtcnn, ultralytics.

## Pretrained Model Weight
DeepFace uses pretrained .h5 files, automatically downloaded to:
```bash
~/.deepface/weights/
```
Required weights:

- Age - age_model_weights.h5
- Gender -gender_model_weights.h5
- Emotion - facial_expression_model_weights.h5
- Race - race_model_single_batch.h5

If missing, DeepFace will download automatically. You can also download manually from DeepFace Models Releases
    
# Run Locally

## Webcam Mode
in main.py
VIDEO_FILES = None

## Enter ground truth when prompted:

- True Age: 25
- True Gender (Man/Woman): Man
- True Emotion: happy
- True Race: asian

Press q to quit live analysis.

## Video Mode
in main.py

VIDEO_FILES = "videos/*.mp4"  # or a single video path

## Run the main application script:
```bash
python main.py
```

## Output

For each session/video, the following files are generated:

- {video_name}_original.mp4 — Original frames.
- {video_name}_annotated.mp4 — Annotated video with HUD and predictions.
- {video_name}-results.csv — Frame-by-frame prediction data (smoothed).
- {video_name}-facial-report.txt — Summary report with:
  - Accurate "Total Faces Detected" count.
  - Speed metrics (Total Frames, Processed Frames, Time, FPS).
  - Accuracy metrics (Age MAE) if Ground Truth provided.
  - Distribution stats for Gender, Race, and Emotion.

# Docker Setup (Optional)


## Run the container (CPU):
```bash
docker run --rm -it -v $(pwd):/app DeepFace
```

## Run the container (GPU):
```bash
docker run --rm -it --gpus all -v $(pwd):/app DeepFace
```

## To Delete:
```bash
docker exec ppe-sh17-final rm -rf /workspace/Deepface/Output/Webcam_Output
```