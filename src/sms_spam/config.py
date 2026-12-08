from pathlib import Path

import yaml


def load_params(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS = load_params(PROJECT_ROOT / "config" / "params.yaml")
SEED: int = PARAMS["project"]["seed"]

RAW_DIR = PROJECT_ROOT / PARAMS["data"]["raw_dir"]
INTERIM_DIR = PROJECT_ROOT / PARAMS["data"]["interim_dir"]
PROCESSED_DIR = PROJECT_ROOT / PARAMS["data"]["processed_dir"]

FIG_DIR = PROJECT_ROOT/ "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"