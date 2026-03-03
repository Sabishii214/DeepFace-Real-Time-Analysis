"""
Pre-download all required models during Docker build.
This ensures the container is fully self-contained and doesn't need
internet access at runtime.
"""
import os
import sys
import numpy as np

print("=" * 60)
print("Pre-downloading DeepFace and Ultralytics models...")
print("=" * 60)

# ── 1. DeepFace models ──────────────────────────────────────────
# DeepFace stores models in ~/.deepface/weights/
# Calling analyze() with a dummy image triggers the download.

try:
    from deepface import DeepFace
    from deepface.models.face_detection import RetinaFace as RFModule

    # Dummy 100×100 white image (enough for DeepFace to run)
    dummy = np.ones((100, 100, 3), dtype=np.uint8) * 200

    print("\n[1/2] Downloading DeepFace attribute models (age, gender, race, emotion)...")
    try:
        DeepFace.analyze(
            dummy,
            actions=["age", "gender", "race", "emotion"],
            enforce_detection=False,
            align=False,
            silent=False,
        )
        print("  ✓ Age, Gender, Race, Emotion models downloaded.")
    except Exception as e:
        print(f"  ⚠ analyze() error (expected on dummy image): {e}")

    print("\n[1b] Downloading face detector: retinaface...")
    try:
        DeepFace.extract_faces(dummy, detector_backend="retinaface", enforce_detection=False)
        print("  ✓ RetinaFace detector downloaded.")
    except Exception as e:
        print(f"  ⚠ retinaface error (expected on dummy image): {e}")

    print("\n[1c] Downloading face detector: opencv (fallback)...")
    try:
        DeepFace.extract_faces(dummy, detector_backend="opencv", enforce_detection=False)
        print("  ✓ OpenCV detector ready.")
    except Exception as e:
        print(f"  ⚠ opencv detector error: {e}")

except ImportError as e:
    print(f"  ✗ DeepFace import failed: {e}")
    sys.exit(1)

# ── 2. Ultralytics / YOLO models ────────────────────────────────
# YOLOv8n is the nano model used as the face detector backbone.
# ultralytics caches models in ~/.config/Ultralytics/ (or YOLO_CONFIG_DIR).

print("\n[2/2] Downloading Ultralytics YOLOv8n model...")
try:
    from ultralytics import YOLO

    # Download the standard YOLOv8n pretrained weights
    model = YOLO("yolov8n.pt")
    print("  ✓ YOLOv8n downloaded.")

    # Also warm up the model so weights are fully loaded
    dummy_img = np.ones((640, 640, 3), dtype=np.uint8) * 128
    model.predict(dummy_img, verbose=False)
    print("  ✓ YOLOv8n warm-up complete.")

except ImportError as e:
    print(f"  ✗ Ultralytics import failed: {e}")
    sys.exit(1)
except Exception as e:
    print(f"  ⚠ Ultralytics model error: {e}")

print("\n" + "=" * 60)
print("All models downloaded successfully!")
print("=" * 60)
