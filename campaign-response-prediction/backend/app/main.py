from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .config import MAX_BATCH_SIZE
from .schemas import ClientFeatures, BatchPredictionRequest, PredictionResponse, BatchPredictionResponse
from .model_service import ModelService, ModelNotReadyError

model_service = ModelService()

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load()
    yield

app = FastAPI(
    title="Campaign Response Prediction API",
    description="Pre-contact term-deposit subscription prediction. The duration feature is intentionally excluded.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

@app.get("/health", tags=["system"])
def health():
    return {"status": "alive"}

@app.get("/ready", tags=["system"])
def readiness():
    if not model_service.ready:
        raise HTTPException(status_code=503, detail={
            "status": "not_ready",
            "reason": model_service.load_error or "Model has not been loaded",
        })
    return {"status": "ready", "model_loaded": True}

@app.get("/model/metrics", tags=["model"])
def model_metrics():
    if not model_service.ready:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {
        "model_version": "1.0.0",
        "metrics": model_service.metrics,
        "excluded_features": {"duration": "Only known after the call; excluded to prevent leakage."},
        "features": [
            "age", "job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "day", "campaign", "pdays", "previous", "poutcome"
        ],
    }

@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(client: ClientFeatures):
    try:
        return model_service.predict([client.model_dump()])[0]
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["prediction"])
def predict_batch(request: BatchPredictionRequest):
    if len(request.clients) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"Batch exceeds maximum size of {MAX_BATCH_SIZE}")
    try:
        predictions = model_service.predict([client.model_dump() for client in request.clients])
        return {"predictions": predictions, "count": len(predictions), "model_version": "1.0.0"}
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
