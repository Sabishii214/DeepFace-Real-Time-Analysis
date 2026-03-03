#!/bin/bash

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "Virtual environment 'venv' not found. Please wait while it's created..."
    python3 -m venv venv
    ./venv/bin/pip install -r requirements.txt ultralytics tf-keras
fi

echo "Starting DeepFace Analysis..."
# Fix for Wayland systems (Ubuntu 22.04+) where OpenCV/Qt window may freeze
export QT_QPA_PLATFORM=xcb

# Run main.py using the python inside the virtual environment
./venv/bin/python main.py
