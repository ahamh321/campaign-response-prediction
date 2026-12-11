import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from app.model_service import FEATURES
from app.main import app, model_service
from fastapi.testclient import TestClient

@pytest.fixture
def sample_client():
    return {
        "age": 35, "job": "management", "marital": "married", "education": "tertiary",
        "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
        "month": "may", "day": 15, "campaign": 1, "pdays": -1,
        "previous": 0, "poutcome": "unknown"
    }

@pytest.fixture
def fitted_pipeline():
    rows = []
    labels = []
    for i in range(40):
        rows.append({
            "age": 25 + i, "job": "management" if i % 2 else "technician",
            "marital": "married" if i % 3 else "single", "education": "tertiary",
            "default": "no", "housing": "yes" if i % 2 else "no", "loan": "no",
            "contact": "cellular", "month": "may", "day": 1 + i % 28,
            "campaign": 1 + i % 3, "pdays": -1, "previous": i % 2,
            "poutcome": "unknown"
        })
        labels.append("yes" if i % 3 == 0 else "no")
    import pandas as pd
    X = pd.DataFrame(rows, columns=FEATURES)
    numeric = ["age", "day", "campaign", "pdays", "previous"]
    categorical = [c for c in FEATURES if c not in numeric]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    pipe = Pipeline([("preprocess", pre), ("classifier", LogisticRegression(max_iter=500))])
    pipe.fit(X, labels)
    return pipe

@pytest.fixture
def client(fitted_pipeline):
    model_service.pipeline = fitted_pipeline
    model_service.metrics = {"precision": 0.5, "recall": 0.4, "f1": 0.44, "confusion_matrix": [[10, 2], [3, 4]]}
    model_service.load_error = None
    original_load = model_service.load
    model_service.load = lambda: True
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        model_service.load = original_load
        model_service.pipeline = None
        model_service.metrics = None
