"""Monitoring pipeline: simulator -> logged predictions -> Evidently -> retraining.

Uses synthetic crimes (a weekly pattern, plus one set with a summer peak)
and a SQLite database in place of PostgreSQL, so it runs in CI without Docker.
"""
import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa

from api.prediction_log import PredictionLogger
from monitoring.evidently_job import (
    DriftMonitor,
    detect_drift,
    latest_predictions,
    model_performance,
    reference_data,
    seasonal_reference,
)
from simulator.simulate import build_rows, run, to_payload
from src.data import FEATURES, TARGET, preprocess
from src.train import time_split


@pytest.fixture(scope="module")
def raw_crimes() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    days = pd.date_range("2022-01-01", periods=730, freq="D")
    counts = 55 + 12 * (days.day_of_week >= 5) + rng.poisson(6, len(days))
    return pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), counts)})


@pytest.fixture(scope="module")
def seasonal_crimes() -> pd.DataFrame:
    """Three years with a summer peak, like real crime data."""
    rng = np.random.default_rng(1)
    days = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    summer_peak = 8 * np.sin(2 * np.pi * (days.day_of_year - 80) / 365)
    weekend = 10 * (days.day_of_week >= 5)
    counts = 58 + weekend + summer_peak + rng.normal(0, 6, len(days))
    counts = np.maximum(counts, 0).round().astype(int)
    return pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), counts)})


@pytest.fixture
def db_url(tmp_path) -> str:
    return f"sqlite:///{tmp_path}/monitoring.db"


def log_traffic(db_url: str, rows: pd.DataFrame) -> None:
    """Save rows the way the API does; the 'model' predicts last week's count."""
    logger = PredictionLogger(db_url)
    for _, row in rows.iterrows():
        payload = to_payload(row)
        assert logger.log(payload["features"], row["lag_7"], payload["actual"])


# ---------- traffic simulator ----------

def test_simulator_only_sends_days_the_model_never_trained_on(raw_crimes):
    _, held_out = time_split(preprocess(raw_crimes))
    unseen = build_rows(raw_crimes)
    assert list(unseen.index) == list(held_out.index)
    pd.testing.assert_frame_equal(unseen, held_out)


def test_injected_drift_raises_crime_counts(raw_crimes):
    normal, drifted = build_rows(raw_crimes), build_rows(raw_crimes, drift_factor=1.6)
    assert list(normal.index) == list(drifted.index)  # same days
    expected = normal[TARGET].mean() * 1.6
    assert drifted[TARGET].mean() == pytest.approx(expected, rel=0.01)
    assert (drifted["day_of_week"] == normal["day_of_week"]).all()


def test_payload_matches_api_request(raw_crimes):
    payload = to_payload(build_rows(raw_crimes).iloc[0])
    assert set(payload["features"]) == set(FEATURES)
    assert payload["actual"] > 0


def test_simulator_switches_to_drift_after_n_requests(raw_crimes):
    sent = []

    class FakeSession:
        def post(self, url, json, timeout):
            sent.append(json)
            return type("Resp", (), {"status_code": 200})()

    normal, drifted = build_rows(raw_crimes), build_rows(raw_crimes, drift_factor=1.6)
    stats = run("http://api", normal, drifted, max_requests=10, drift_after=4,
                session=FakeSession(), sleep=lambda s: None)

    assert stats == {"ok": 10, "failed": 0, "drifted": 6}
    assert sent[0]["actual"] == normal[TARGET].iloc[0]
    assert sent[4]["actual"] == drifted[TARGET].iloc[4]


# ---------- prediction logging (API) ----------

def test_prediction_logger_saves_row(db_url, raw_crimes):
    log_traffic(db_url, build_rows(raw_crimes).head(3))
    saved = latest_predictions(sa.create_engine(db_url), window=10)
    assert len(saved) == 3
    assert set(FEATURES + ["prediction", "actual", "created_at"]) <= set(saved.columns)


def test_prediction_logger_never_breaks_the_api(tmp_path):
    assert PredictionLogger(None).log({"lag_1": 1}, 5.0) is False  # logging off
    bad_db = PredictionLogger(f"sqlite:///{tmp_path}/missing_dir/x.db")
    assert bad_db.log({"lag_1": 1}, 5.0) is False  # error is logged, not raised


# ---------- Evidently ----------

def test_normal_traffic_is_not_flagged(raw_crimes):
    result = detect_drift(reference_data(raw_crimes), build_rows(raw_crimes).head(100))
    assert result["dataset_drift"] is False
    assert result["drifted_columns"] == 0


def test_injected_drift_is_flagged(raw_crimes):
    drifted = build_rows(raw_crimes, drift_factor=1.6).head(100)
    result = detect_drift(reference_data(raw_crimes), drifted)
    assert result["dataset_drift"] is True
    for col in ("lag_1", "lag_7", "rolling_mean_7"):
        assert result[f"{col}_drift"] > 1.0
    assert result["day_of_week_drift"] < 1.0  # the calendar did not change


def test_seasonal_reference_uses_same_months(seasonal_crimes):
    reference = reference_data(seasonal_crimes)
    current = build_rows(seasonal_crimes).head(30)
    same = seasonal_reference(reference, current)
    assert set(same["month"]) == set(current["month"])
    assert len(same) < len(reference)


def test_performance_metrics_known_errors():
    current = pd.DataFrame(
        {"actual": [10.0, 20.0, None], "prediction": [12.0, 18.0, 5.0]}
    )
    metrics = model_performance(current)  # the row without an actual is skipped
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(2.0)


# ---------- drift -> retraining trigger ----------

def make_monitor(db_url, raw, retrain_calls, clock=lambda: 0.0):
    return DriftMonitor(
        sa.create_engine(db_url),
        reference_data(raw),
        retrain=lambda: retrain_calls.append(1),
        window=100,
        min_rows=30,
        retrain_cooldown=3600,
        clock=clock,
    )


def test_drift_triggers_retraining_and_is_saved(db_url, raw_crimes):
    log_traffic(db_url, build_rows(raw_crimes, drift_factor=1.6).head(100))
    retrain_calls = []
    row = make_monitor(db_url, raw_crimes, retrain_calls).check()

    assert row["dataset_drift"] and row["retrain_triggered"]
    assert retrain_calls == [1]
    assert row["mae"] > 0
    saved = pd.read_sql("SELECT * FROM drift_metrics", sa.create_engine(db_url))
    assert len(saved) == 1 and bool(saved["retrain_triggered"].iloc[0])


def test_normal_traffic_does_not_retrain(db_url, raw_crimes):
    log_traffic(db_url, build_rows(raw_crimes).head(100))
    retrain_calls = []
    row = make_monitor(db_url, raw_crimes, retrain_calls).check()
    assert not row["dataset_drift"] and not row["retrain_triggered"]
    assert retrain_calls == []


def test_retraining_waits_for_cooldown(db_url, raw_crimes):
    log_traffic(db_url, build_rows(raw_crimes, drift_factor=1.6).head(100))
    now = [0.0]
    retrain_calls = []
    monitor = make_monitor(db_url, raw_crimes, retrain_calls, clock=lambda: now[0])

    monitor.check()
    now[0] = 600  # 10 minutes later: still drifting, but too soon to retrain
    assert monitor.check()["retrain_triggered"] is False
    now[0] = 3600  # an hour later: allowed again
    assert monitor.check()["retrain_triggered"] is True
    assert retrain_calls == [1, 1]


@pytest.mark.parametrize("n_rows", [30, 100])
def test_seasonal_normal_traffic_is_not_flagged(db_url, seasonal_crimes, n_rows):
    # Unseen days start in summer, busier than the yearly average: that is
    # the season, not drift, so no alarm and no retraining.
    log_traffic(db_url, build_rows(seasonal_crimes).head(n_rows))
    retrain_calls = []
    row = make_monitor(db_url, seasonal_crimes, retrain_calls).check()
    assert row["drifted_columns"] == 0 and retrain_calls == []


def test_seasonal_injected_drift_is_flagged(db_url, seasonal_crimes):
    log_traffic(db_url, build_rows(seasonal_crimes, drift_factor=1.6).head(100))
    retrain_calls = []
    row = make_monitor(db_url, seasonal_crimes, retrain_calls).check()
    assert row["dataset_drift"] and retrain_calls == [1]


def test_too_few_predictions_skips_check(db_url, raw_crimes):
    log_traffic(db_url, build_rows(raw_crimes).head(5))
    assert make_monitor(db_url, raw_crimes, []).check() is None
