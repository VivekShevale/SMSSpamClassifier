import pandas as pd
from sklearn.model_selection import train_test_split

from sms_spam.config import PARAMS, PROCESSED_DIR, SEED


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate messages (keep first) to avoid train/test leakage."""
    return df.drop_duplicates(subset="message", keep="first").reset_index(drop=True)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add a numeric 'target' column from the label mapping in params.yaml."""
    df = df.copy()
    df["target"] = df["label"].map(PARAMS["labels"])
    return df


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / val / test split with sizes and seed from params.yaml."""
    test_size = PARAMS["split"]["test_size"]
    val_size = PARAMS["split"]["val_size"]

    train, temp = train_test_split(
        df, test_size=test_size + val_size, stratify=df["target"], random_state=SEED
    )
    val, test = train_test_split(
        temp,
        test_size=test_size / (test_size + val_size),
        stratify=temp["target"],
        random_state=SEED,
    )
    return train, val, test


def save_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    """Save the splits (message + target) to data/processed."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["label", "message", "target"]].to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
