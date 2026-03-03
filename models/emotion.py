from deepface import DeepFace

WEIGHTS = {
    "angry": 2.0, "disgust": 2.0, "fear": 0.8, "sad": 1.8, 
    "surprise": 2.3, "happy": 0.5, "neutral": 0.5
}

def predict(face):
    """
    Predict dominant emotion from a single face image with biasing
    """
    try:
        analysis = DeepFace.analyze(face, actions=['emotion'], enforce_detection=False, align=False, silent=True)
        raw_emotions = analysis[0]['emotion']
        # Soft weighting: (prob / 100) ** 0.5 * weight
        weighted = {k: (raw_emotions[k]/100.0)**0.5 * WEIGHTS.get(k, 1.0) for k in raw_emotions}
        return max(weighted, key=weighted.get)
    except:
        return "N/A"
