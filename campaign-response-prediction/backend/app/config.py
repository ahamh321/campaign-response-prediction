from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", BASE_DIR / "artifacts"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACT_DIR / "campaign_model.joblib"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", ARTIFACT_DIR / "metrics.json"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "500"))
