"""Integration test: training -> MLflow registry -> model API.

Trains on the sample data, registers the model and marks it 'champion',
then calls the real FastAPI app to check it loads that model and serves
predictions and Prometheus metrics.
"""
import importlib.util
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data import FEATURES, preprocess
from src.train import MODEL_NAME, promote_best, train


@pytest.fixture
def client(tmp_path, monkeypatch):
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MODEL_NAME", MODEL_NAME)
    monkeypatch.chdir(tmp_path)  # keep MLflow artifacts inside tmp_path
    mlflow.set_tracking_uri(tracking_uri)

    sample = Path(__file__).parent / "data" / "sample_crimes.csv"
    df = preprocess(pd.read_csv(sample))
    train(df, {"n_estimators": 10, "max_depth": 3})
    train(df, {"n_estimators": 20, "max_depth": 5})
    promote_best()

    # Load api/main.py fresh so it picks up the environment set above.
    # No DATABASE_URL, so prediction logging to PostgreSQL is switched off.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    api_dir = Path(__file__).parent.parent / "api"
    monkeypatch.syspath_prepend(str(api_dir))  # main.py imports prediction_log
    api_path = api_dir / "main.py"
    spec = importlib.util.spec_from_file_location("api_main", api_path)
    api_main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api_main)
    return TestClient(api_main.app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_uses_champion_model(client):
    features = {f: 1.0 for f in FEATURES}
    resp = client.post("/predict", json={"features": features})
    assert resp.status_code == 200, resp.text
    assert isinstance(resp.json()["prediction"], float)


def test_bad_input_is_rejected(client):
    resp = client.post("/predict", json={"features": {"day_of_week": "monday"}})
    assert resp.status_code in (400, 422)


def test_metrics_endpoint(client):
    client.get("/health")
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text
