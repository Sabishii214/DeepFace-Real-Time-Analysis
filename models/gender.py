from deepface import DeepFace

def predict(face):
    """
    Predict gender from a single face image using reliable DeepFace API
    """
    try:
        analysis = DeepFace.analyze(face, actions=['gender'], enforce_detection=False, align=False, silent=True)
        return "Man" if analysis[0]['dominant_gender'] == "Man" else "Woman"
    except:
        return "N/A"
