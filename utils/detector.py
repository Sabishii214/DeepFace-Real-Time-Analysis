from deepface import DeepFace
import numpy as np

def extract_faces(frame, detector_backend="mtcnn"):
    """
    Returns list of detected faces: [(face, region, conf), ...]
    """
    results = []
    try:
        faces_data = DeepFace.extract_faces(frame, detector_backend=detector_backend, enforce_detection=False, align=True, expand_percentage=30)
        
        for f in faces_data:
            face = f["face"]
            # Standardize each face to uint8 [0, 255]
            if face.dtype != 'uint8':
                if face.max() <= 1.0:
                    face = (face * 255).astype('uint8')
                else:
                    face = face.astype('uint8')
            
            results.append((face, f["facial_area"], f.get("confidence", 0)))
            
        return results
    except Exception:
        return []
