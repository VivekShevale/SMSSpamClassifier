from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import LinearSVC

from sms_spam.config import PARAMS
from sms_spam.features.build_features import build_features


def build_classic_model() -> Pipeline:
    """Feature pipeline + Linear SVM with the tuned settings from params.yaml."""
    cfg = PARAMS["classic"]
    return make_pipeline(
        build_features(),
        LinearSVC(C=cfg["C"], class_weight=cfg["class_weight"]),
    )