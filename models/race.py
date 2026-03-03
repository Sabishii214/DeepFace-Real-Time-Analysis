from deepface import DeepFace

WEIGHTS = {
    "asian": 1.0, "indian": 1.1, "latino hispanic": 1.0, 
    "black": 1.0, "white": 0.7, "middle eastern": 1.0
}

def predict(face):
    """
    Predict race from a single face image with biasing
    """
    try:
        analysis = DeepFace.analyze(face, actions=['race'], enforce_detection=False, align=False, silent=True)
        raw_races = analysis[0]['race']
        # Soft weighting: (prob / 100) ** 0.5 * weight
        weighted = {k: (raw_races[k]/100.0)**0.5 * WEIGHTS.get(k, 1.0) for k in raw_races}
        return max(weighted, key=weighted.get)
    except:
        return "N/A"
