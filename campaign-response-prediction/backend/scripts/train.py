from pathlib import Path
import json
import sys
import zipfile
import requests
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
CSV_PATH = DATA_DIR / "bank-full.csv"
ZIP_PATH = DATA_DIR / "bank.zip"
DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

NUMERIC = ["age", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
FEATURES = NUMERIC + CATEGORICAL

def ensure_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CSV_PATH.exists():
        return
    print("Downloading UCI Bank Marketing dataset...")
    response = requests.get(DATA_URL, timeout=90)
    response.raise_for_status()
    ZIP_PATH.write_bytes(response.content)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        member = next((n for n in archive.namelist() if n.endswith("bank-full.csv")), None)
        if not member:
            raise FileNotFoundError("bank-full.csv was not found inside the UCI archive")
        with archive.open(member) as src, CSV_PATH.open("wb") as dst:
            dst.write(src.read())

def main():
    ensure_dataset()
    df = pd.read_csv(CSV_PATH, sep=";")
    if "y" not in df.columns:
        raise ValueError("Dataset is missing target column 'y'")
    missing = sorted(set(FEATURES + ["y"]) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    # duration is intentionally not selected: it is only available after a call.
    X = df[FEATURES].copy()
    y = df["y"].astype(str).str.strip().str.lower()
    if not set(y.unique()).issubset({"yes", "no"}):
        raise ValueError(f"Unexpected target values: {sorted(y.unique())}")

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ])
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)
    classes = list(pipeline.classes_)
    yes_index = classes.index("yes")
    metrics = {
        "dataset": "UCI Bank Marketing (bank-full.csv)",
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, pos_label="yes", zero_division=0)),
        "recall": float(recall_score(y_test, predicted, pos_label="yes", zero_division=0)),
        "f1": float(f1_score(y_test, predicted, pos_label="yes", zero_division=0)),
        "roc_auc": float(roc_auc_score((y_test == "yes").astype(int), probabilities[:, yes_index])),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=["no", "yes"]).tolist(),
        "confusion_matrix_labels": ["no", "yes"],
        "positive_class": "yes",
        "split": {"test_size": 0.2, "random_state": 42, "stratified": True},
        "excluded_features": {"duration": "Known only after the call; excluded to avoid target leakage."},
        "feature_count": len(FEATURES),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_DIR / "campaign_model.joblib")
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {ARTIFACT_DIR / 'campaign_model.joblib'}")

if __name__ == "__main__":
    main()
