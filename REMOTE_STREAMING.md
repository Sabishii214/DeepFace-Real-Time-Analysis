# DeepFace Dual-Way Remote Streaming (RTSP with MediaMTX)

This guide explains how to stream your laptop's webcam to a remote server for processing and receive the annotated video back on your laptop in real-time.

## Architecture

1. Laptop Webcam -> (Push RTSP) -> Remote MediaMTX (`/live`)
2. Remote DeepFace -> (Pulls `/live`) -> (Processes) -> (Pushes `/annotated`)
3. Laptop Screen <- (Pulls `/annotated`) <- Remote MediaMTX

## Step-by-Step Setup

### 1. START MediaMTX on Remote Server
On the Remote Server, start the RTSP server:
```bash
docker run -d --name mediamtx \
  --net=host \
  bluenviron/mediamtx
```

### 2. START RECEIVER on Laptop
On your Local Laptop, prepare to receive the annotated video:
```bash
# Replace <server-ip> with your remote server IP
ffplay rtsp://<server-ip>:8554/annotated -fflags nobuffer -flags low_delay
```

### 3. START WEBCAM STREAM on Laptop
On your Local Laptop, push your webcam to the remote server:
```bash
# Replace <server-ip> with your remote server IP
ffmpeg -f v4l2 -i /dev/video0 \
  -rtsp_transport tcp \
  -r 30 \
  -vcodec libx264 -pix_fmt yuv420p \
  -b:v 1.5M -maxrate 1.5M -bufsize 3M \
  -g 60 -preset ultrafast -tune zerolatency \
  -f rtsp rtsp://<server-ip>:8554/live
```
*Note: Windows users use `-f dshow -i video="Your Camera Name"`*

### 4. RUN DEEPFACE on Remote Server
On the Remote Server, launch the processing container:
```bash
cd ~/Projects/DeepFace
./run_docker.sh
```

## Troubleshooting

- Connection Refused: Check firewalls on the remote server (Port 8554 must be open).
- 404 Not Found: This usually means the `/annotated` stream doesn't exist *yet*.
    1.  Ensure DeepFace has started successfully: `[+] RTSP background stream initialized`.
    2.  Check for IP Mismatches: If your server is `192.168.1.10`, but DeepFace is pushing to `localhost`, you must set `RTSP_OUTPUT_URL` to the server IP.
    3.  Follow the Strict Sequence: Start MediaMTX -> Start /live Pusher -> Start DeepFace -> View /annotated.
- Broken Pipe: Ensure `ffplay` is running on your laptop before starting DeepFace on the server.
- No Video: Check MediaMTX logs on the server: `docker logs mediamtx`.