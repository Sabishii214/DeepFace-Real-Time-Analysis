#!/bin/bash

# Image name
IMAGE_NAME="deepface:models"

# RTSP URLs for stream input/output
if [ -z "$RTSP_URL" ]; then
    echo "[*] Using default RTSP_URL=rtsp://localhost:8554/live"
    RTSP_URL="rtsp://localhost:8554/live"
fi
if [ -z "$RTSP_OUTPUT_URL" ]; then
    echo "[*] Using default RTSP_OUTPUT_URL=rtsp://localhost:8554/annotated"
    RTSP_OUTPUT_URL="rtsp://localhost:8554/annotated"
fi

# Build the docker image only if it doesn't exist
# To force a rebuild, run: docker rmi deepface:v2
if [[ "$(docker images -q $IMAGE_NAME 2> /dev/null)" == "" ]]; then
    echo "Building Docker image $IMAGE_NAME..."
    docker build -t $IMAGE_NAME .
    
    # Check if build was successful
    if [ $? -ne 0 ]; then
        echo "Docker build failed."
        exit 1
    fi
else
    echo "Docker image $IMAGE_NAME already exists, skipping build."
fi

echo "Running Docker container..."

# Check if Input and Output directories exist, create if not
mkdir -p Input Output

# NOTE: If utilizing GPU, add '--gpus all' to the command below.
# NOTE: If GUI doesn't appear, you may need to run 'xhost +local:docker' on your host machine to allow X11 access.

docker run -it --rm --privileged \
    --net=host \
    --ipc=host \
    $(ls /dev/video* 2>/dev/null | xargs -I {} echo --device {}) \
    -v "$(pwd):/app" \
    -v "$(pwd)/Input:/app/Input" \
    -v "$(pwd)/Output:/app/Output" \
    -e RTSP_URL="${RTSP_URL}" \
    -e RTSP_OUTPUT_URL="${RTSP_OUTPUT_URL}" \
    $IMAGE_NAME python main.py