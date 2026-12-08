import joblib

from sms_spam.config import MODELS_DIR, PARAMS

CLASSIC_PATH = MODELS_DIR / "classic" / "spam_clf_v1.joblib"


def load_classic_model(path=CLASSIC_PATH):
    """Load the saved classic pipeline (cleaning + features + Linear SVM)."""
    return joblib.load(path)


def predict(messages, model=None) -> list[dict]:
    """Classify a list of SMS messages as spam or ham."""
    if model is None:
        model = load_classic_model()

    threshold = PARAMS["classic"]["threshold"]
    scores = model.decision_function(messages)

    return [
        {"message": msg, "label": "spam" if score > threshold else "ham", "score": round(float(score), 3)}
        for msg, score in zip(messages, scores)
    ]