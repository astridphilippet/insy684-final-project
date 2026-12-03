"""Sensible predictions from the model the API actually serves.

The model is trained with src/train.py and loaded back through MLflow the
same way api/main.py loads it (mlflow.pyfunc), then checked for:
  - outputs in a valid range (never negative, never wildly outside the
    daily counts it was trained on),
  - changing one input moving the prediction the expected way.

Uses two years of synthetic crimes: busier on weekends and in summer, with
a crime level that wanders but drifts back to normal, so recent days tell
you something about today.
"""
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest

from src.data import FEATURES, TARGET, preprocess
from src.train import time_split, train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    rng = np.random.default_rng(7)
    days = pd.date_range("2022-01-01", "2023-12-31", freq="D")
    level = np.zeros(len(days))  # ups and downs that fade over a few weeks
    for i in range(1, len(days)):
        level[i] = 0.9 * level[i - 1] + rng.normal(0, 3)
    summer_peak = 8 * np.sin(2 * np.pi * (days.day_of_year - 80) / 365)
    weekend = 12 * (days.day_of_week >= 5)
    counts = 50 + level + summer_peak + weekend + rng.normal(0, 3, len(days))
    counts = np.maximum(counts, 0).round().astype(int)
    raw = pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), counts)})
    df = preprocess(raw)

    tmp = tmp_path_factory.mktemp("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{tmp}/mlflow.db")
    run_id = train(df, {"n_estimators": 100, "max_depth": 8}, register=False)
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    train_df, test_df = time_split(df)
    return model, train_df, test_df


def predict(model, rows: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(rows[FEATURES].astype(float)))


def test_predictions_are_in_a_valid_range(trained):
    model, train_df, test_df = trained
    preds = predict(model, test_df)
    assert np.isfinite(preds).all()
    assert (preds >= 0).all()  # a crime count can't be negative
    # Nothing far outside the daily counts seen in training.
    assert preds.max() <= 1.5 * train_df[TARGET].max()


def typical_day(train_df: pd.DataFrame) -> pd.DataFrame:
    """One ordinary weekday: every input at its median value."""
    row = train_df[FEATURES].median().to_frame().T
    row[["day_of_week", "is_weekend"]] = [2, 0]  # a Wednesday
    return row


@pytest.mark.parametrize("feature", ["lag_1", "rolling_mean_7"])
def test_more_recent_crime_means_a_higher_prediction(trained, feature):
    model, train_df, _ = trained
    quiet, busy = typical_day(train_df), typical_day(train_df)
    quiet[feature] = train_df[feature].quantile(0.1)
    busy[feature] = train_df[feature].quantile(0.9)
    assert predict(model, busy)[0] > predict(model, quiet)[0]


def test_weekend_prediction_is_higher(trained):
    # The training data is busier on weekends, so a Saturday should be too.
    model, train_df, _ = trained
    weekday, saturday = typical_day(train_df), typical_day(train_df)
    saturday[["day_of_week", "is_weekend"]] = [5, 1]
    assert predict(model, saturday)[0] > predict(model, weekday)[0]
