import json
from datetime import datetime

import joblib
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from sms_spam.config import PARAMS
from sms_spam.data.ingest import download_dataset, load_raw
from sms_spam.data.split import add_target, deduplicate, save_splits, split_data
from sms_spam.models.classic import build_classic_model
from sms_spam.models.predict import CLASSIC_PATH


def train_classic() -> dict:
    """Run the full pipeline for the classic model and save it with its metadata."""
    df = add_target(deduplicate(load_raw(download_dataset())))
    train, val, test = split_data(df)
    save_splits(train, val, test)

    model = build_classic_model()
    model.fit(train["message"], train["target"])

    threshold = PARAMS["classic"]["threshold"]
    pred = (model.decision_function(test["message"]) > threshold).astype(int)
    _, fp, fn, _ = confusion_matrix(test["target"], pred).ravel()

    metrics = {
        "precision": round(precision_score(test["target"], pred), 3),
        "recall": round(recall_score(test["target"], pred), 3),
        "f1": round(f1_score(test["target"], pred), 3),
        "false_alarms": int(fp),
        "missed_spam": int(fn),
    }

    CLASSIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CLASSIC_PATH)

    meta = {
        "model": "LinearSVC",
        "params": PARAMS["classic"],
        "test_metrics": metrics,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    CLASSIC_PATH.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    return metrics


if __name__ == "__main__":
    print(train_classic())