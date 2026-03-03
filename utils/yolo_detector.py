import cv2
import numpy as np
from ultralytics import YOLO
import os

try:
    from config import YOLO_CONF as _DEFAULT_CONF, YOLO_DEVICE
except ImportError:
    _DEFAULT_CONF = 0.3
    YOLO_DEVICE = "auto"

class YOLODetector:
    def __init__(self, model_path="yolov8n_100e.pt"):
        # Explicit local loading only; no auto-download
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"[!] YOLO model not found at: {os.path.abspath(model_path)}. Please place the .pt file in the project root.")
        
        print(f"[*] Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        self.device = YOLO_DEVICE

        # Attempt to move to device, fallback to CPU on error
        if self.device != "cpu":
            try:
                # auto-select or force cuda
                target = 'cuda' if self.device in ['cuda', 'auto'] else self.device
                self.model.to(target)
                print(f"[+] YOLO moved to {target}")
            except Exception as e:
                print(f"[!] YOLO device error ({self.device} -> cpu): {e}")
                self.model.to('cpu')
                self.device = 'cpu'
        else:
            self.model.to('cpu')

    def detect_faces(self, frame, conf=None):
        if conf is None:
            conf = _DEFAULT_CONF
       
        try:
            results = self.model.predict(frame, conf=conf, verbose=False)
            faces = []
            if len(results) > 0:
                result = results[0]
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                # Try to get keypoints if available (YOLOv8-face)
                try:
                    keypoints = result.keypoints.xy.cpu().numpy() if hasattr(result, 'keypoints') and result.keypoints is not None else []
                except:
                    keypoints = []
                
                for i in range(len(boxes)):
                    faces.append({
                        "box": boxes[i].astype(int),
                        "landmarks": keypoints[i] if i < len(keypoints) else None,
                        "conf": confs[i]
                    })
            return faces
        except Exception as e:
            # Catch environmental CUDA errors like "no kernel image"
            if "cuda" in str(e).lower() and self.device != "cpu":
                print(f"[!] YOLO CUDA Runtime Error: {e}. Falling back to CPU for subsequent frames.")
                self.model.to('cpu')
                self.device = "cpu"
                # Retry immediately on CPU
                return self.detect_faces(frame, conf=conf)
            
            print(f"YOLO detection error: {e}")
            return []

    def get_face_crop(self, frame, face_data, padding=0.2, align=True):
        # Extract a face crop with optional padding and alignment.
        x1, y1, x2, y2 = face_data["box"]
        h_orig, w_orig = frame.shape[:2]
        
        # Add padding
        bw = x2 - x1
        bh = y2 - y1
        x1 = max(0, int(x1 - padding * bw))
        y1 = max(0, int(y1 - padding * bh))
        x2 = min(w_orig, int(x2 + padding * bw))
        y2 = min(h_orig, int(y2 + padding * bh))
        
        face_img = frame[y1:y2, x1:x2]
        
        if align and face_data["landmarks"] is not None:
            # Simple alignment based on eyes if landmarks are available
            # Landmarks: 0: left eye, 1: right eye
            landmarks = face_data["landmarks"]
            if len(landmarks) >= 2:
                # robustly determine left and right eye based on x-coordinate
                left_eye, right_eye = sorted(landmarks[:2], key=lambda p: p[0])
                
                # Calculate angle
                dy = right_eye[1] - left_eye[1]
                dx = right_eye[0] - left_eye[0]
                angle = -np.degrees(np.arctan2(dy, dx))
                
                # Center of rotation (between eyes)
                eye_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
                
                # Adjust eye_center relative to the crop
                eye_center_crop = (eye_center[0] - x1, eye_center[1] - y1)
                
                # Rotation matrix
                M = cv2.getRotationMatrix2D(eye_center_crop, angle, 1.0)
                face_img = cv2.warpAffine(face_img, M, (x2-x1, y2-y1))
                
        return face_img

    @staticmethod
    def match_to_primary(yolo_faces, primary_region, frame_shape):
        """
        Match YOLO detected faces to a primary region (from another detector).
        Returns the best matching YOLO face or None.
        Matches based on IoU or proximity.
        """
        if not yolo_faces:
            return None
            
        # If no primary region, just pick the largest one (as per requirement) or center
        if primary_region is None:
            # Pick largest face
            yolo_faces.sort(key=lambda f: (f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1]), reverse=True)
            return yolo_faces[0]

        # Match with primary_region
        if "box" in primary_region:
            b = primary_region["box"]
            px, py, pw, ph = b[0], b[1], b[2]-b[0], b[3]-b[1]
        else:
            px, py, pw, ph = primary_region["x"], primary_region["y"], primary_region["w"], primary_region["h"]
        
        p_x2, p_y2 = px + pw, py + ph
        
        best_match = None
        max_iou = 0
        
        for face in yolo_faces:
            if "box" in face:
                x1, y1, x2, y2 = face["box"]
            elif "region" in face:
                reg = face["region"]
                x1, y1, x2, y2 = reg["x"], reg["y"], reg["x"] + reg["w"], reg["y"] + reg["h"]
            else:
                continue
            
            # Intersection
            ix1 = max(x1, px)
            iy1 = max(y1, py)
            ix2 = min(x2, p_x2)
            iy2 = min(y2, p_y2)
            
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            
            # Union
            area1 = (x2 - x1) * (y2 - y1)
            area2 = pw * ph
            union = area1 + area2 - inter
            
            iou = inter / union if union > 0 else 0
            if iou > max_iou:
                max_iou = iou
                best_match = face
        
        # Proximity fallback if IoU is too low
        if max_iou < 0.2:
            # Pick the one whose center is closest
            p_center = (px + pw/2, py + ph/2)
            best_dist = float('inf')
            for face in yolo_faces:
                if "box" in face:
                    x1, y1, x2, y2 = face["box"]
                elif "region" in face:
                    reg = face["region"]
                    x1, y1, x2, y2 = reg["x"], reg["y"], reg["x"] + reg["w"], reg["y"] + reg["h"]
                else:
                    continue
                f_center = ((x1+x2)/2, (y1+y2)/2)
                dist = np.sqrt((p_center[0]-f_center[0])**2 + (p_center[1]-f_center[1])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_match = face
                    
        return best_match

if __name__ == "__main__":
    # Test loading and detection
    detector = YOLODetector()
    print("YOLO Detector initialized.")
