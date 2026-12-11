# Campaign Response Prediction

A full-stack campaign-response prediction application using the UCI Bank Marketing dataset.

- **Backend:** Python 3.10+, FastAPI, Pydantic, pandas, scikit-learn, joblib
- **Frontend:** React, TypeScript, Vite, Tailwind CSS, Recharts
- **ML:** one saved scikit-learn pipeline containing preprocessing and classification
- **Evaluation:** stratified holdout split, precision, recall, F1, confusion matrix
- **API:** single prediction, batch prediction, health, readiness, model metrics

## Important modeling decision

`duration` is intentionally excluded. It describes the length of a phone call and is only known after the call. Including it would make a pre-contact campaign prediction misleading because it leaks information unavailable at decision time.

The remaining features are available before the contact attempt, subject to the business having the relevant CRM/customer-history information:

- `age`, `job`, `marital`, `education`, `default`, `housing`, `loan`
- `contact`, `month`, `day`, `campaign`, `pdays`, `previous`, `poutcome`

The pipeline uses `ColumnTransformer` with median imputation and scaling for numeric features, and most-frequent imputation plus one-hot encoding for categorical features. The classifier is a class-weighted logistic regression model. The preprocessing and classifier are fitted and saved together, so training and inference use the same transformations.

## 1. Requirements

- Python 3.10 or newer
- Node.js 20 or newer and npm
- Internet access for the first dataset download (or place `bank-full.csv` in `backend/data/`)

## 2. Backend setup

From the project root:

### Windows PowerShell

```powershell
cd backend
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/train.py
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/train.py
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Training downloads and extracts the UCI `bank.zip` archive into `backend/data/` if `bank-full.csv` is not already present. It reads the CSV with `sep=";"`, uses `y` as the target, creates a stratified train/test split, evaluates the holdout data, and writes:

- `backend/artifacts/campaign_model.joblib`
- `backend/artifacts/metrics.json`

The first training run may take a little time.

## 3. Frontend setup

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally http://localhost:5173). The frontend expects the API at `http://127.0.0.1:8000`. Override it with `VITE_API_BASE_URL` if needed; see `frontend/.env.example`.

## 4. API reference

Interactive API documentation: http://127.0.0.1:8000/docs

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness check; process is running |
| GET | `/ready` | Readiness check; returns 200 only if model is loaded |
| GET | `/model/metrics` | Holdout evaluation metrics and feature policy |
| POST | `/predict` | Predict one client |
| POST | `/predict/batch` | Predict a list of clients |

### Example single prediction

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "day": 15,
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown"
  }'
```

Response shape:

```json
{
  "prediction": "no",
  "subscribed": false,
  "probabilities": {"no": 0.91, "yes": 0.09},
  "model_version": "1.0.0"
}
```

Probabilities are model estimates, not guarantees. The `yes` probability is useful for ranking clients, but a campaign decision threshold should be selected using business costs and validation data rather than assumed to be universally optimal.

### Batch request

```json
{
  "clients": [
    {
      "age": 35, "job": "management", "marital": "married",
      "education": "tertiary", "default": "no", "housing": "yes",
      "loan": "no", "contact": "cellular", "month": "may",
      "day": 15, "campaign": 1, "pdays": -1,
      "previous": 0, "poutcome": "unknown"
    }
  ]
}
```

Batch size is limited to 500 clients.

## 5. Tests

From `backend/` with the virtual environment active:

```bash
pytest -q
```

Tests cover valid inference, missing fields, invalid values, unexpected fields, batch inference, health/readiness behavior, metrics availability, and model-loading failure. Tests use a small synthetic fitted pipeline and do not require the UCI download.

For a manual end-to-end smoke test after training:

```bash
python scripts/smoke_test.py
```

## 6. Model evaluation

Training writes the actual holdout-set precision, recall, F1 and confusion matrix to `backend/artifacts/metrics.json`. The frontend reads these metrics from the API. Do not quote a performance number from this README: the measured values depend on the downloaded dataset version and the trained model.

The split is stratified to preserve the target-class ratio. `zero_division=0` is used for metrics. The confusion matrix is ordered as `[[true_no_pred_no, true_no_pred_yes], [true_yes_pred_no, true_yes_pred_yes]]`.

## 7. Data credit and license

Dataset: **Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository.**  
https://doi.org/10.24432/C5K306  
Dataset page: https://archive.ics.uci.edu/dataset/222/bank+marketing  
The dataset is distributed under **CC BY 4.0**. Credit the original authors and UCI Machine Learning Repository when redistributing or presenting results.

## 8. Production notes

This is a production-style educational project, not a fully hardened public deployment. Before exposing it to the internet, add authentication/authorization, rate limiting, HTTPS, structured centralized logging, monitoring, model/data drift checks, secrets management, and a governed retraining process. Avoid sending direct identifiers or sensitive customer data to the model. The API deliberately accepts only the documented feature set.
