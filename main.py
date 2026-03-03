import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Suppress TF logs
import cv2, time, threading, numpy as np, pandas as pd
import sys, subprocess, socket
from urllib.parse import urlparse

# Optimization: Reduce OpenCV's internal FFmpeg timeout (defaults to 30s)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;5000000"
from collections import Counter
from queue import Queue
from datetime import datetime
from deepface import DeepFace
from config import FRAME_SKIP, SMOOTHING_WINDOW, WEBCAM_BACKEND, FILE_BACKEND, YOLO_MODEL_PATH, RTSP_URL, RTSP_OUTPUT_URL, RTSP_CONNECT_TIMEOUT, FALLBACK_TO_GUI, SKIP_GT
from utils import enhance_face, Smoother, extract_faces
from utils.yolo_detector import YOLODetector
from models import age_predict, gender_predict, emotion_predict, race_predict

# Initialize YOLO detector early
yolo_detector = YOLODetector(YOLO_MODEL_PATH)

class VideoGetter:
    """ Threaded class for reading frames from VideoCapture to ensure latest-frame processing. """
    def __init__(self, src, backend=cv2.CAP_ANY):
        if src is None:
            self.cap = None
            self.grabbed, self.frame = False, None
            self.stopped = False
            self.lock = threading.Lock()
            return

        # Specific optimizations for low-latency streaming
        if isinstance(src, str) and (src.startswith("tcp://") or src.startswith("rtsp://")):
            self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.cap = cv2.VideoCapture(src, backend)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.grabbed, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        threading.Thread(target=self.get, args=(), daemon=True).start()
        return self

    def get(self):
        while not self.stopped:
            (grabbed, frame) = self.cap.read()
            with self.lock:
                self.grabbed, self.frame = grabbed, frame
            
            if not grabbed:
                self.stopped = True
                break
            time.sleep(0.001)

    @property
    def latest_frame(self):
        with self.lock:
            return self.grabbed, self.frame

    def stop(self):
        self.stopped = True
        if self.cap:
            self.cap.release()

    def isOpened(self):
        return self.cap and self.cap.isOpened()

    def get_prop(self, prop):
        return self.cap.get(prop)

# UI Colors (BGR)
COLOR_GT = (0, 110, 0)     # Dark green
COLOR_PRED = (200, 80, 0)    # Calm blue
COLOR_BOX = (255, 120, 30)  # Brighter blue
COLOR_TXT = (255, 255, 255) # White
COLOR_BG_TXT = (0, 0, 0)    # Black for transparency overlay


def draw_text_with_bg(img, text, x, y, font_scale=0.6, thickness=2, color_fg=COLOR_TXT, color_bg=COLOR_BG_TXT):
    """Draws text with a semi-transparent background, checking boundaries."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    
    # Boundary checks
    img_h, img_w = img.shape[:2]
    x = max(0, min(x, img_w - w)) # Clamp X
    y = max(h + 5, min(y, img_h - 5)) # Clamp Y (y-coord is baseline)

    # Background rectangle
    pad = 4
    # Create overlay for transparency
    overlay = img.copy()
    cv2.rectangle(overlay, (x - pad, y - h - pad), (x + w + pad, y + pad), color_bg, -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color_fg, thickness)
    return y + h + pad + 4 # Return next Y position

def analyze_face_attributes(face_crop):
    """Heavy AI analysis for age, gender, emotion, and race on a single face crop."""
    try:
        # 1. Age, Gender, Race
        age = age_predict(face_crop)
        gender = gender_predict(face_crop)
        race = race_predict(face_crop)
        
        # 2. Emotion (Using Enhanced Crop)
        emotion_crop = enhance_face(face_crop)
        emotion = emotion_predict(emotion_crop)
        return {"age": age, "gender": gender, "emotion": emotion, "race": race}
    except Exception as e:
        print(f"Attribute analysis error: {e}")
        return {"age": 0, "gender": "N/A", "emotion": "N/A", "race": "N/A"}

def analyze_frame_data(frame_bit, detector_backend, pre_detected_yolo=None):
    """
    Internal helper to analyze a frame. 
    If pre_detected_yolo is provided, it skips detection and just analyzes those regions.
    """
    yolo_faces = pre_detected_yolo
    if yolo_faces is None:
        yolo_faces = yolo_detector.detect_faces(frame_bit)
    
    results = []
    for face_data in yolo_faces:
        try:
            # Using Aligned YOLO crops for all predictions
            aligned_crop = yolo_detector.get_face_crop(frame_bit, face_data, padding=0.2, align=True)
            attrs = analyze_face_attributes(aligned_crop)
            
            results.append({
                **attrs,
                "conf": float(face_data["conf"]),
                "region": {
                    "x": int(face_data["box"][0]),
                    "y": int(face_data["box"][1]),
                    "w": int(face_data["box"][2] - face_data["box"][0]),
                    "h": int(face_data["box"][3] - face_data["box"][1])
                }
            })
        except Exception as e:
            print(f"Face analysis error: {e}")

    return results

INPUT_DIR = "Input"
if not os.path.exists(INPUT_DIR):
    os.makedirs(INPUT_DIR)

VIDEO_FILES = None

def get_video_list(source):
    if source is None:
        # Scan Input/ folder recursively
        if not os.path.exists(INPUT_DIR):
            print(f"[*] Input directory '{INPUT_DIR}' not found. Creating it...")
            os.makedirs(INPUT_DIR)
            return [None]
            
        files = []
        for root, _, filenames in os.walk(INPUT_DIR):
            for f in filenames:
                if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.jpg', '.jpeg', '.png')):
                    files.append(os.path.join(root, f))
        
        if not files:
            print(f"[*] No video/image files found in {INPUT_DIR}. Defaulting to webcam.")
            return [None]
            
        return sorted(files)
    
    if isinstance(source, str):
        if source.lower() == "webcam":
            return [None]
            
        if os.path.isdir(source):
            files = []
            for root, _, filenames in os.walk(source):
                for f in filenames:
                    if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.jpg', '.jpeg', '.png')):
                        files.append(os.path.join(root, f))
            if not files:
                print(f"[*] Directory '{source}' contains no valid media files. Defaulting to webcam.")
                return [None]
            return sorted(files)

        if "*" in source:
            import glob
            matches = sorted(glob.glob(source, recursive=True))
            if not matches:
                print(f"[!] Warning: Wildcard pattern '{source}' matched no files.")
            return matches

        if not os.path.exists(source):
            print(f"[!] Error: Path '{source}' does not exist.")
            return []
            
        return [source]

    return source if isinstance(source, (list, tuple)) else [source]

def process_video(video_path=None):
    is_image = video_path is not None and video_path.lower().endswith(('.jpg', '.jpeg', '.png'))
    detector_backend = WEBCAM_BACKEND if video_path is None else FILE_BACKEND
    
    if video_path is None:
        cap = None
        # 1. Faster RTSP Readiness Check using socket
        print(f"[*] Checking RTSP Stream readiness: {RTSP_URL}")
        try:
            parsed = urlparse(RTSP_URL)
            host = parsed.hostname or "localhost"
            port = parsed.port or 8554
            
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(2.0) # 2s socket timeout
            result = s.connect_ex((host, port))
            s.close()
            
            if result == 0:
                print(f"[+] RTSP Server is reachable at {host}:{port}. Attempting to open...")
                cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
                if cap and cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, test_frame = cap.read()
                    if ret:
                        print(f"[+] Successfully connected to RTSP stream: {RTSP_URL}")
                    else:
                        print("[!] Connected to RTSP port but failed to read frame. Falling back...")
                        cap.release()
                        cap = None
                else:
                    if cap: cap.release()
                    cap = None
                    print("[!] RTSP stream failed to open despite reachable port. Falling back...")
            else:
                print(f"[*] RTSP port {port} is closed or unreachable. Skipping RTSP input.")
        except Exception as e:
            print(f"[!] RTSP check failed: {e}")
            cap = None

        # 2. Falling back to local hardware cameras if RTSP failed
        if cap is None:
            camera_sources = [0, 1, "/dev/video0", "/dev/video1", 2, "/dev/video2"]
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
            
            for src in camera_sources:
                for backend in backends:
                    backend_name = "V4L2" if backend == cv2.CAP_V4L2 else "ANY"
                    print(f"[*] Trying local source {src} with backend {backend_name}...")
                    cap = cv2.VideoCapture(src, backend)
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        ret, test_frame = cap.read()
                        if ret:
                            print(f"[+] Successfully opened local camera: {src}")
                            break
                        else:
                            print(f"[!] Opened {src} but failed to read frame.")
                    cap.release()
                    cap = None
                if cap and cap.isOpened():
                    break
        
        if cap is None or not cap.isOpened():
            print("Error: Could not open any camera (tried RTSP and local hardware).")
            return
        
        # Determine the working source
        working_src = 0 # Default
        getter = VideoGetter(None)
        getter.cap = cap
        getter.grabbed, getter.frame = cap.read()
        getter.start()
    else:
        if is_image:
            frame = cv2.imread(video_path)
            if frame is None:
                print(f"Error: Cannot open image file {video_path}")
                return
            getter = None # No capture object for images
            cap = None
        else:
            # Use standard VideoCapture for files (non-threaded) for better reliability/performance
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                print(f"Error: Cannot open video file {video_path}")
                return
            getter = None
            ret, frame = cap.read()
            if not ret:
                print(f"Error: Empty video file {video_path}")
                cap.release()
                return

    if getter:
        ret, frame = getter.latest_frame
        if not ret: return
    
    h, w = frame.shape[:2]

    # Output setup and timestamping
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if video_path is None:
        target_output_dir = os.path.join("Output", "Webcam_Output")
    else:
        parent_dir = os.path.dirname(video_path)
        try:
            rel_path = os.path.relpath(parent_dir, INPUT_DIR)
            folder_name = f"{rel_path}_Output" if rel_path != "." else "General_Output"
        except ValueError:
            folder_name = "General_Output"
        target_output_dir = os.path.join("Output", folder_name)

    # Ensure output directory exists
    os.makedirs(target_output_dir, exist_ok=True)

    video_name = "Webcam" if video_path is None else os.path.splitext(os.path.basename(video_path))[0]
    base_filename = f"{video_name}_{timestamp}"

    # Ground truth — Prompt BEFORE starting log-heavy processes (like FFmpeg)
    session_gt = None
    if (video_path is None or is_image) and not SKIP_GT:
        session_gt = {"Age": 0, "Gender": "N/A", "Emotion": "N/A", "Race": "N/A"}
        if sys.stdin.isatty():
            print("\n" + "="*50)
            print(f"CALIBRATION: {video_name}")
            print("="*50)
            print("Please enter the GROUND TRUTH for accuracy reporting.")
            print("(Press ENTER alone to skip any field)\n")
            try:
                val = input("True Age: ").strip()
                session_gt["Age"] = int(val) if val else 0
                session_gt["Gender"] = input("True Gender (Man/Woman): ").strip().capitalize() or "N/A"
                session_gt["Emotion"] = input("True Emotion: ").strip().lower() or "N/A"
                session_gt["Race"] = input("True Race: ").strip().lower() or "N/A"
                print("\n[+] Calibration saved. Starting stream now...\n")
                print("="*50 + "\n")
            except (EOFError, Exception):
                print("\n--- Calibration Skipped (Interactive input failed) ---\n")
        else:
            print("[*] Non-interactive environment detected, skipping calibration.")

    # Thread control and streaming setup
    stop_event = threading.Event()
    stream_queue = None
    stream_thread = None
    stream_process = None

    if video_path is None:
        # Skip output if we already know the server is down (on localhost)
        host_is_local = "localhost" in RTSP_OUTPUT_URL or "127.0.0.1" in RTSP_OUTPUT_URL
        if host_is_local and (cap is None or not cap.isOpened()):
             print(f"[*] Skipping RTSP output to {RTSP_OUTPUT_URL} (Server offline)")
        else:
            print(f"[*] Setting up RTSP output stream to {RTSP_OUTPUT_URL}")
            try:
                ffmpeg_cmd = [
                    "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-preset", "ultrafast", "-tune", "zerolatency", "-b:v", "1.5M", "-maxrate", "1.5M",
                    "-bufsize", "3M", "-g", "60", "-f", "rtsp", "-rtsp_transport", "tcp",
                    "-timeout", "5000000", # 5s timeout for connection
                    RTSP_OUTPUT_URL
                ]
                stream_process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
                
                # Use a small queue to prevent blocking the GUI thread. 
                # If the buffer is full (meaning the stream is slow/down), we drop frames.
                stream_queue = Queue(maxsize=1)
                
                def stream_worker():
                    while not stop_event.is_set():
                        if not stream_queue.empty():
                            frame_to_send = stream_queue.get()
                            try:
                                if stream_process and stream_process.stdin:
                                    stream_process.stdin.write(frame_to_send.tobytes())
                            except (BrokenPipeError, OSError):
                                break
                        else:
                            time.sleep(0.01)
                
                stream_thread = threading.Thread(target=stream_worker, daemon=True)
                stream_thread.start()
                print(f"[+] RTSP background stream initialized: {RTSP_OUTPUT_URL}")
            except Exception as e:
                print(f"[!] RTSP stream setup failed: {e}")
                stream_process = None

    show_ui = FALLBACK_TO_GUI
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    orig_writer = None
    if video_path is None and not os.environ.get("RTSP_URL"):
        orig_writer = cv2.VideoWriter(os.path.join(target_output_dir, f"{base_filename}_original.mp4"), fourcc, 30.0, (w,h))
    
    annot_writer = None
    if not is_image and not os.environ.get("RTSP_URL"):
        annot_writer = cv2.VideoWriter(os.path.join(target_output_dir, f"{base_filename}_annotated.mp4"), fourcc, 30.0, (w,h))

    csv_path = os.path.join(target_output_dir, f"{base_filename}-results.csv")
    report_path = os.path.join(target_output_dir, f"{base_filename}-facial-report.txt")
    
    # Prediction history for reporting
    history = []
    start_time = time.time()

    # Threaded analysis
    analysis_queue = Queue(maxsize=1)
    results_shared = {"faces_data": [], "f_no": 0, "new": False}
    results_lock = threading.Lock()

    smoother = Smoother(SMOOTHING_WINDOW)
    frame_count = 0
    total_faces_detected = 0

    # Reset start time after calibration to ensure accurate rate-limiting
    start_time = time.time()

    def worker():
        while not stop_event.is_set():
            if not analysis_queue.empty():
                f_bit, yolo_detections, f_no = analysis_queue.get()
                
                # Analyze attributes for the already-detected faces
                current_frame_results = analyze_frame_data(f_bit, detector_backend, pre_detected_yolo=yolo_detections)
 
                if current_frame_results:
                    print(f"[+] Analyzed attributes for frame {f_no} ({len(current_frame_results)} faces)")
 
                with results_lock:
                    results_shared["faces_data"] = current_frame_results
                    results_shared["f_no"] = f_no
                    results_shared["new"] = True
            else:
                time.sleep(0.01)

    analysis_thread = None
    if not is_image:
        analysis_thread = threading.Thread(target=worker, daemon=True)
        analysis_thread.start()

    last_text = "Searching for face..."
    last_faces_data = [] # List of dicts for rendering
    
    # Processing resolution — clamp to actual frame size so we never upscale.
    # Upscaling before analysis distorts region coordinates after scaling back.
    proc_w = min(w, 640)
    proc_h = min(h, 480)
    scale_x = w / proc_w
    scale_y = h / proc_h

    is_webcam = video_path is None
    while True:
        if getter:
            # Webcam/Stream uses threaded getter
            ret, frame = getter.latest_frame
            if not ret: 
                if is_webcam:
                    if getter.stopped: break
                    time.sleep(0.01)
                    continue
                else: break # End of file
        elif cap:
            # Files use sequential cap.read()
            ret, frame = cap.read()
            if not ret: break
        elif is_image:
            # Image processed once
            pass
        else:
            break
        
        # Rate-limiting for output (Target: ~30 FPS)
        if is_webcam:
            loop_elapsed = time.time() - start_time
            expected_time = frame_count / 30.0
            if loop_elapsed < expected_time:
                time.sleep(expected_time - loop_elapsed)

        frame_count += 1
        if orig_writer:
            orig_writer.write(frame)

        # Process results
        new_faces = None
        current_f_no = frame_count

        # REAL-TIME YOLO DETECTION (Main Thread)
        # We resize for detection but keep the original for rendering
        frame_resized = cv2.resize(frame, (proc_w, proc_h))
        current_yolo_detections = yolo_detector.detect_faces(frame_resized)

        if is_image or (not is_webcam):
            # Synchronous analysis for files (ensures every frame is handled)
            if is_image or (frame_count % FRAME_SKIP == 0):
                new_faces = analyze_frame_data(frame_resized, detector_backend, pre_detected_yolo=current_yolo_detections)
        else:
            # Asynchronous check for webcam
            if analysis_queue.empty():
                analysis_queue.put((frame_resized.copy(), current_yolo_detections, frame_count))

            with results_lock:
                if results_shared["new"]:
                    results_shared["new"] = False
                    new_faces = results_shared["faces_data"]
                    current_f_no = results_shared["f_no"]

        if new_faces is not None:
             # Update total faces detected count
            total_faces_detected += len(new_faces)
            
        # Match current boxes (in proc_w/h space) to the results from the worker thread
        attr_cache = new_faces if new_faces is not None else results_shared.get("faces_data", [])
        
        last_faces_data = []
        for face_data in current_yolo_detections:
            # Match by IoU or Proximity in the proc_w/h domain
            # We must use the raw face_data['box'] which is in proc_w/h space
            match = yolo_detector.match_to_primary(attr_cache, face_data, frame_resized.shape)
            
            # Defaults
            attrs = {"age": 0, "gender": "N/A", "emotion": "N/A", "race": "N/A"}
            if match:
                attrs = {
                    "age": match.get("age", 0),
                    "gender": match.get("gender", "N/A"),
                    "emotion": match.get("emotion", "N/A"),
                    "race": match.get("race", "N/A")
                }

            # Upscale for rendering
            reg = {
                "x": int(face_data["box"][0] * scale_x),
                "y": int(face_data["box"][1] * scale_y),
                "w": int((face_data["box"][2] - face_data["box"][0]) * scale_x),
                "h": int((face_data["box"][3] - face_data["box"][1]) * scale_y)
            }
            
            render_item = {**attrs, "conf": float(face_data["conf"]), "region": reg}
            
            # Apply smoothing only to the first detected face for now (Simpler)
            if len(last_faces_data) == 0:
                smoother.update(render_item["age"], render_item["gender"], render_item["emotion"], render_item["race"])
                s_age, s_gender, s_emotion, s_race = smoother.get_smoothed()
                if s_age != "N/A":
                    render_item["age"] = s_age
                    render_item["gender"] = s_gender
                    render_item["emotion"] = s_emotion
                    render_item["race"] = s_race

            last_faces_data.append(render_item)
            
            # Update prediction history
            history.append({
                "Frame": current_f_no,
                "Predicted_Age": render_item["age"],
                "Predicted_Gender": render_item["gender"],
                "Predicted_Emotion": render_item["emotion"],
                "Predicted_Race": render_item["race"],
                "Confidence": render_item["conf"]
            })

        if not last_faces_data:
            smoother.reset()

        # Annotate frame
        annot_frame = frame.copy()
        for item in last_faces_data:
            reg = item["region"]
            rx, ry, rw, rh = reg["x"], reg["y"], reg["w"], reg["h"]
            
            # 1. Box
            cv2.rectangle(annot_frame, (rx, ry), (rx+rw, ry+rh), COLOR_BOX, 2)
            
            # 2. Labels
            labels = [
                f"{item['gender']}, {item['age']}",
                f"{item['emotion']}",
                f"{item['race']}"
            ]
            
            # Simple positioning: above box if space, otherwise below
            total_labels_h = len(labels) * 25
            if ry > total_labels_h + 10:
                start_y = ry - total_labels_h 
            else:
                start_y = ry + rh + 15
                
            for i, txt in enumerate(labels):
                draw_text_with_bg(annot_frame, txt, rx, start_y + (i * 25), 
                                  font_scale=0.6, thickness=2, color_bg=COLOR_PRED)

        # HUD panels (Simplified/Static position)
        overlay = annot_frame.copy()
        
        # Left HUD (Ground Truth)
        if session_gt:
            cv2.rectangle(overlay, (10, 10), (220, 150), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.4, annot_frame, 0.6, 0, annot_frame)
            cv2.putText(annot_frame, "GROUND TRUTH", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GT, 2)
            cv2.putText(annot_frame, "----------------", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.3, COLOR_GT, 1)
            for i, (k, v) in enumerate(session_gt.items()):
                cv2.putText(annot_frame, f"{k}: {v}", (20, 65 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GT, 1)

        # Right HUD (Prediction for Face 1)
        if last_faces_data:
            hud_w = 200
            hud_h = 160
            hud_x = annot_frame.shape[1] - hud_w - 10
            overlay_r = annot_frame.copy()
            cv2.rectangle(overlay_r, (hud_x, 10), (annot_frame.shape[1] - 10, 10 + hud_h), (0, 0, 0), -1)
            cv2.addWeighted(overlay_r, 0.4, annot_frame, 0.6, 0, annot_frame)
            
            primary = last_faces_data[0]
            cv2.putText(annot_frame, "PREDICTION (Primary)", (hud_x + 10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_PRED, 2)
            cv2.putText(annot_frame, "----------------", (hud_x + 10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.3, COLOR_PRED, 1)
            
            hud_labels = [
                f"Age: {primary['age']}",
                f"Gender: {primary['gender']}",
                f"Emotion: {primary['emotion']}",
                f"Race: {primary['race']}"
            ]
            for i, txt in enumerate(hud_labels):
                cv2.putText(annot_frame, txt, (hud_x + 15, 70 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_PRED, 1)
        else:
            if show_ui:
                cv2.putText(annot_frame, "Searching for faces...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Write to video ONLY if faces detected (for files) OR if it's the webcam
        if annot_writer:
            if is_webcam or last_faces_data:
                annot_writer.write(annot_frame)
        
        if stream_process:
            if stream_process.poll() is not None:
                stream_process = None
            elif stream_queue and stream_queue.empty():
                # Non-blocking: only put if there's room, otherwise drop frame
                try:
                    stream_queue.put_nowait(annot_frame.copy())
                except:
                    pass
        
        # Display logic (OpenCV Window)
        if show_ui and (os.environ.get('DISPLAY') or os.name == 'nt'):
            try:
                cv2.imshow("DeepFace Analysis", annot_frame)
                if cv2.waitKey(5) & 0xFF == ord('q'):
                    break
            except Exception as e:
                print(f"[!] GUI Error: {e}")
                show_ui = False # Disable GUI on failure
        
        if is_image:
            cv2.imwrite(os.path.join(target_output_dir, f"{base_filename}_annotated.jpg"), annot_frame)
            break

        # Progress logging
        if frame_count % 50 == 0:
            print(f"[*] Processed {frame_count} frames...")

    stop_event.set()
    # Safely clear the queue to unblock the worker if it's waiting
    while not analysis_queue.empty():
        try: analysis_queue.get_nowait()
        except: pass
    
    # Wait for worker thread to finish
    if analysis_thread:
        analysis_thread.join(timeout=2.0)
    
    if getter: getter.stop()
    if cap: cap.release()
    if 'orig_writer' in locals() and orig_writer: orig_writer.release()
    if 'annot_writer' in locals() and annot_writer: annot_writer.release()
    
    if stream_process:
        try:
            if stream_thread:
                # Give the thread a moment to finish any last frame
                stream_thread.join(timeout=0.2)
            if stream_process.stdin:
                stream_process.stdin.close()
                stream_process.wait(timeout=1)
            print("[*] Stream closed")
        except:
            if stream_process:
                stream_process.kill()

    # Only destroy windows if fallback UI was actually attempted
    if show_ui:
        try:
            cv2.destroyAllWindows()
            for _ in range(10): cv2.waitKey(1) # Extra pumps for clean exit
        except:
            pass

    # Save CSV
    if history:
        pd.DataFrame(history).to_csv(csv_path, index=False)
        
        # Final Summary Report
        total_time = time.time() - start_time
        processed_frames = frame_count # Total frames iterated
        analyzed_frames = len(history) # Frames where faces were found/saved
        avg_fps = processed_frames / total_time if total_time > 0 else 0
        confidences = [h["Confidence"] for h in history]
        ages = [h["Predicted_Age"] for h in history]
        emotions = Counter([h["Predicted_Emotion"] for h in history])
        genders = Counter([h["Predicted_Gender"] for h in history])
        races = Counter([h["Predicted_Race"] for h in history])

        with open(report_path, "w") as f:
            f.write("="*70 + "\n")
            f.write(f"PERFORMANCE REPORT: {base_filename}\n")
            f.write("="*70 + "\n\n")
            f.write("SPEED METRICS:\n")
            f.write(f"   Total Frames: {frame_count}\n")
            f.write(f"   Processed Frames: {processed_frames}\n")
            f.write(f"   Total Time: {total_time:.1f}s\n")
            f.write(f"   Average FPS: {avg_fps:.2f}\n\n")
            f.write("DETECTION METRICS:\n")
            f.write(f"   Total Faces Detected: {total_faces_detected}\n")
            f.write(f"   Avg Confidence: {np.mean(confidences):.3f}\n")
            f.write(f"   Confidence Std Dev: {np.std(confidences):.3f}\n\n")
            f.write("TOP DETECTED EMOTIONS:\n")
            for emo, count in emotions.most_common():
                f.write(f"   {emo:<12}: {count} ({count/total_faces_detected*100:.1f}%)\n")
            f.write("\nGENDER DISTRIBUTION:\n")
            for gen, count in genders.most_common():
                f.write(f"   {gen:<12}: {count} ({count/total_faces_detected*100:.1f}%)\n")
            f.write("\nRACE DISTRIBUTION:\n")
            for race, count in races.most_common():
                f.write(f"   {race:<12}: {count} ({count/total_faces_detected*100:.1f}%)\n")
            f.write("\nAGE STATISTICS:\n")
            f.write(f"   Average Age: {np.mean(ages):.1f}\n")
            f.write(f"   Median Age: {np.median(ages):.1f}\n")
            f.write(f"   Min Age: {min(ages)}\n")
            f.write(f"   Max Age: {max(ages)}\n")
            
            if session_gt and session_gt["Age"] > 0:
                age_mae = np.mean([abs(h["Predicted_Age"] - session_gt["Age"]) for h in history])
                f.write(f"\nACCURACY (GT Based):\n")
                f.write(f"   Age MAE: {age_mae:.2f} yrs\n")
            f.write("="*70 + "\n")
        
        print(f"\n[+] Analysis complete. Results saved to '{target_output_dir}/'")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DeepFace Real-time Analysis")
    parser.add_argument("--input", type=str, help="Path to video file, image, or 'webcam'")
    parser.add_argument("--backend", type=str, default=None, help="DeepFace detector backend (e.g., opencv, retinaface)")
    args = parser.parse_args()

    if args.input:
        if args.input.lower() == "webcam":
            VIDEO_FILES = None
        else:
            VIDEO_FILES = args.input
    
    if args.backend:
        WEBCAM_BACKEND = args.backend
        FILE_BACKEND = args.backend

    sources = get_video_list(VIDEO_FILES)
    if not sources:
        print("[!] No sources found to process. Exiting.")
        sys.exit(1)

    for src in sources:
        try:
            print(f"[*] Starting process for: {src if src else 'Webcam'}")
            process_video(src)
        except KeyboardInterrupt:
            print("\n[!] Stopping by user request...")
            break
        except Exception as e:
            print(f"[!] Error processing {src if src else 'Webcam'}: {e}")
            import traceback
            traceback.print_exc()
            continue
