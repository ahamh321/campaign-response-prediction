from app.model_service import ModelService

def test_missing_model_reports_failure(tmp_path):
    service = ModelService(tmp_path / "missing.joblib", tmp_path / "missing.json")
    assert service.load() is False
    assert service.ready is False
    assert "not found" in service.load_error.lower()
