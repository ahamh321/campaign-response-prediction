import json
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from .config import MODEL_PATH, METRICS_PATH, MODEL_VERSION

FEATURES = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day", "campaign", "pdays", "previous", "poutcome"
]

class ModelNotReadyError(RuntimeError):
    pass

class ModelService:
    def __init__(self, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH):
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.pipeline = None
        self.metrics = None
        self.load_error = None

    def load(self) -> bool:
        try:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
            self.pipeline = joblib.load(self.model_path)
            if not hasattr(self.pipeline, "predict_proba"):
                raise TypeError("Loaded artifact does not support predict_proba")
            self.metrics = None
            if self.metrics_path.is_file():
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            self.load_error = None
            return True
        except Exception as exc:
            self.pipeline = None
            self.load_error = str(exc)
            return False

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def predict(self, clients: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.ready:
            raise ModelNotReadyError("Prediction model is not loaded. Train the model first.")
        frame = pd.DataFrame(clients, columns=FEATURES)
        probabilities = self.pipeline.predict_proba(frame)
        classes = list(self.pipeline.classes_)
        results = []
        for row in probabilities:
            probs = {str(label): float(prob) for label, prob in zip(classes, row)}
            yes_prob = probs.get("yes", 0.0)
            no_prob = probs.get("no", 0.0)
            prediction = "yes" if yes_prob >= no_prob else "no"
            results.append({
                "prediction": prediction,
                "subscribed": prediction == "yes",
                "probabilities": {"yes": yes_prob, "no": no_prob},
                "model_version": MODEL_VERSION,
            })
        return results
