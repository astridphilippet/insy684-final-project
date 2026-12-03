import mlflow
import pytest
from prefect.testing.utilities import prefect_test_harness

from flows.training_flow import DEFAULT_GRIDS, training_flow
from src.train import MODELS

SAMPLE_DATA = "tests/data/sample_crimes.csv"
# One quick setting per model type.
SMALL_GRIDS = {
    "random_forest": [{"n_estimators": 50, "max_depth": 5}],
    "gradient_boosting": [{"n_estimators": 50, "learning_rate": 0.1, "max_depth": 3}],
}


# Throwaway Prefect backend.
@pytest.fixture(scope="module", autouse=True)
def prefect_local():
    with prefect_test_harness():
        yield


@pytest.fixture
def runs(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    run_ids = training_flow(data_path=SAMPLE_DATA, grids=SMALL_GRIDS, register=False)
    return [mlflow.get_run(run_id).data for run_id in run_ids]


def test_flow_trains_every_model_type(runs):
    assert sorted(run.params["model"] for run in runs) == sorted(SMALL_GRIDS)


def test_flow_covers_all_models_in_train_py():
    assert set(DEFAULT_GRIDS) == set(MODELS)


def test_flow_logs_metrics(runs):
    for run in runs:
        assert {"rmse", "mae", "baseline_rmse_mean"} <= set(run.metrics)


# Naive baseline predicts the training-set average every day.
def test_every_model_beats_naive_baseline(runs):
    for run in runs:
        model = run.params["model"]
        assert run.metrics["rmse"] < run.metrics["baseline_rmse_mean"], model
