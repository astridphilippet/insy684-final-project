"""Training, champion selection and the model comparison, on the sample data."""
import mlflow
import mlflow.pyfunc
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from src.data import FEATURES, preprocess
from src.train import MODEL_NAME, compare, promote_best, train


@pytest.fixture
def df():
    return preprocess(pd.read_csv("tests/data/sample_crimes.csv"))


@pytest.fixture(autouse=True)
def local_mlflow(tmp_path):
    """Each test gets its own empty MLflow store, never a real server."""
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")


def champion_run_id():
    return MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").run_id


def test_train_logs_run(df):
    run_id = train(df, {"n_estimators": 10}, register=False)
    metrics = mlflow.get_run(run_id).data.metrics
    assert {"rmse", "mae", "baseline_rmse_mean"} <= set(metrics)


def test_gradient_boosting_logs_to_its_own_experiment(df):
    run_id = train(df, {"n_estimators": 10}, register=False, model="gradient_boosting")
    run = mlflow.get_run(run_id)
    assert run.data.params["model"] == "gradient_boosting"
    assert mlflow.get_experiment(run.info.experiment_id).name == "crime-count-gbr"


def test_gradient_boosting_model_loads_like_the_api(df):
    run_id = train(df, {"n_estimators": 10}, register=False, model="gradient_boosting")
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    assert len(model.predict(df[FEATURES].astype(float).head(2))) == 2


def test_no_runs_sets_no_champion_without_crashing(capsys):
    assert promote_best() is None
    assert "No champion set" in capsys.readouterr().out


def test_unregistered_best_run_is_skipped(df):
    registered = train(df, {"n_estimators": 5})
    # A better run that was never registered (e.g. a quick test run).
    with mlflow.start_run(experiment_id=mlflow.get_run(registered).info.experiment_id):
        mlflow.log_metric("rmse", 0.0)

    assert promote_best() is not None  # the old code silently set nothing here
    assert champion_run_id() == registered


def test_champion_is_best_across_both_experiments(df):
    run_ids = [
        train(df, {"n_estimators": 1, "max_depth": 1}),
        train(df, {"n_estimators": 20}, model="gradient_boosting"),
    ]
    rmse = {r: mlflow.get_run(r).data.metrics["rmse"] for r in run_ids}
    promote_best()
    assert champion_run_id() == min(rmse, key=rmse.get)


def test_compare_shows_best_of_each_model_type(df):
    train(df, {"n_estimators": 5}, register=False)
    train(df, {"n_estimators": 5}, register=False, model="gradient_boosting")
    table = compare()
    assert set(table["model"]) == {"random_forest", "gradient_boosting"}
    assert list(table["rmse"]) == sorted(table["rmse"])
