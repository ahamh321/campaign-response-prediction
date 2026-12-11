def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "alive"

def test_readiness_when_loaded(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

def test_single_prediction(client, sample_client):
    response = client.post("/predict", json=sample_client)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in {"yes", "no"}
    assert data["subscribed"] == (data["prediction"] == "yes")
    assert set(data["probabilities"]) == {"yes", "no"}
    assert abs(sum(data["probabilities"].values()) - 1) < 1e-6

def test_missing_field_rejected(client, sample_client):
    sample_client.pop("age")
    assert client.post("/predict", json=sample_client).status_code == 422

def test_invalid_enum_rejected(client, sample_client):
    sample_client["job"] = "wizard"
    assert client.post("/predict", json=sample_client).status_code == 422

def test_invalid_range_rejected(client, sample_client):
    sample_client["age"] = 5
    assert client.post("/predict", json=sample_client).status_code == 422

def test_unexpected_duration_rejected(client, sample_client):
    sample_client["duration"] = 100
    assert client.post("/predict", json=sample_client).status_code == 422

def test_batch_prediction(client, sample_client):
    response = client.post("/predict/batch", json={"clients": [sample_client, sample_client]})
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert len(response.json()["predictions"]) == 2

def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"clients": []}).status_code == 422

def test_metrics(client):
    response = client.get("/model/metrics")
    assert response.status_code == 200
    assert "duration" in response.json()["excluded_features"]

def test_not_ready_without_model(client):
    from app.main import model_service
    original = model_service.pipeline
    model_service.pipeline = None
    try:
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={
            "age": 35, "job": "management", "marital": "married", "education": "tertiary",
            "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
            "month": "may", "day": 15, "campaign": 1, "pdays": -1,
            "previous": 0, "poutcome": "unknown"
        }).status_code == 503
    finally:
        model_service.pipeline = original
