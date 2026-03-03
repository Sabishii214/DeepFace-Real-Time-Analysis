from deepface import DeepFace

def predict(face):
    """
    Predict age from a single face image using reliable DeepFace API
    """
    try:
        # Use analyze directly for stability; DeepFace caches models internally
        analysis = DeepFace.analyze(face, actions=['age'], enforce_detection=False, align=False, silent=True)
        return int(analysis[0]['age'])
    except:
        return 0
