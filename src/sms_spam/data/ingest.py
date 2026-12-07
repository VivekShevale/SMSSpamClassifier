import csv
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from sms_spam.config import PARAMS, RAW_DIR

EXPECTED_ROWS = 5574


def download_dataset() -> Path:
    """Download and extract the UCI SMS Spam Collection into data/raw (skips if present)."""
    raw_path = RAW_DIR / PARAMS["data"]["raw_file"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if raw_path.exists():
        return raw_path

    zip_path = RAW_DIR / "sms_spam_collection.zip"
    urllib.request.urlretrieve(PARAMS["data"]["source_url"], zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(PARAMS["data"]["raw_file"], RAW_DIR)
    zip_path.unlink()
    return raw_path


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw tab-separated file. QUOTE_NONE: some messages start with a quote."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"],
        quoting=csv.QUOTE_NONE,
        encoding="utf-8",
    )

    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")
    if set(df["label"]) != {"ham", "spam"}:
        raise ValueError(f"Unexpected labels: {set(df['label'])}")
    return df
