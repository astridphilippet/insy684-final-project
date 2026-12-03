"""Model API: loads the registered model from MLflow and serves predictions."""
import logging
import os
import time

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from prediction_log import PredictionLogger

# These come from docker-compose / .env. MODEL_NAME must match the name
# Anto registers in MLflow (must use the same as him).
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "insy684-model")
MODEL_VERSION = os.getenv("MODEL_VERSION", "champion")
# How often (seconds) to ask MLflow whether the champion alias now points to
# a newer model, e.g. after the drift-triggered retraining. 0 = every request.
MODEL_REFRESH_SECONDS = float(os.getenv("MODEL_REFRESH_SECONDS", "60"))
# PostgreSQL where every prediction is saved for monitoring (Evidently).
DATABASE_URL = os.getenv("DATABASE_URL")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
app = FastAPI(title="Model API")
Instrumentator().instrument(app).expose(app)
logger = logging.getLogger("model-api")
_model = None
_model_version = None  # registry version number of the model being served
_last_check = 0.0
prediction_logger = PredictionLogger(DATABASE_URL)


def get_model():
    """Return the champion model, loading or replacing it when needed.

    The model is loaded on the first prediction, not at startup, so the API
    still starts even if no model is registered yet. After that, at most every
    MODEL_REFRESH_SECONDS it asks MLflow which version the champion alias
    points to; if retraining moved the alias, the new version is loaded
    without restarting the container. If MLflow can't be reached, the API
    keeps serving the model it already has.
    """
    global _model, _model_version, _last_check
    now = time.monotonic()
    if _model is not None and now - _last_check < MODEL_REFRESH_SECONDS:
        return _model
    _last_check = now
    try:
        version = (
            MlflowClient()
            .get_model_version_by_alias(MODEL_NAME, MODEL_VERSION)
            .version
        )
        if version != _model_version:
            new_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
            if _model is not None:
                logger.info("Champion changed: v%s -> v%s", _model_version, version)
            _model, _model_version = new_model, version
    except Exception as exc:
        if _model is None:
            uri = f"models:/{MODEL_NAME}@{MODEL_VERSION}"
            raise HTTPException(
                status_code=503, detail=f"Model not available at {uri}: {exc}"
            )
        logger.warning("Could not check for a new champion, keeping v%s: %s",
                       _model_version, exc)
    return _model


# Highest daily crime count accepted for the history features. Far above
# real Montreal values, so the simulator's drifted traffic (more crimes) is
# still accepted and logged; only clearly broken input is rejected.
MAX_DAILY_COUNT = 10_000


class Features(BaseModel):
    """The six model inputs and the range each one can take.

    A missing or unknown feature, a value that isn't a number, or a value
    outside its range is rejected with a 422 error saying what's wrong.
    """

    model_config = ConfigDict(extra="forbid")

    day_of_week: int = Field(ge=0, le=6, description="0 = Monday ... 6 = Sunday")
    month: int = Field(ge=1, le=12)
    is_weekend: int = Field(ge=0, le=1, description="1 if Saturday or Sunday")
    lag_1: float = Field(ge=0, le=MAX_DAILY_COUNT, description="crimes 1 day before")
    lag_7: float = Field(ge=0, le=MAX_DAILY_COUNT, description="crimes 7 days before")
    rolling_mean_7: float = Field(
        ge=0, le=MAX_DAILY_COUNT, description="average of the previous 7 days"
    )


class PredictRequest(BaseModel):
    features: Features
    # Optional real crime count for that day. The traffic simulator sends it
    # so Evidently can measure model error; the frontend leaves it out.
    actual: float | None = Field(default=None, ge=0)


class PredictResponse(BaseModel):
    prediction: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_name": MODEL_NAME,
        "model_loaded": _model is not None,
        "model_version": _model_version,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = get_model()
    features = req.features.model_dump()
    # The model was trained on float columns.
    df = pd.DataFrame([features]).astype(float)
    try:
        result = model.predict(df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Bad input: {exc}")
    prediction = float(result[0])
    prediction_logger.log(features, prediction, req.actual)
    return PredictResponse(prediction=prediction)
