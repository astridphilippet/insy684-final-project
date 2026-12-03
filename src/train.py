"""Train the daily crime-count models and log each run to MLflow.

Two experiments, one per model type, so they can be compared in MLflow:
    crime-count      Random Forest
    crime-count-gbr  Gradient Boosting
Every run is registered as one model, and the best run across both
experiments gets the 'champion' alias that the API serves.
"""
import argparse

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data import FEATURES, TARGET, load_crimes, preprocess

MODEL_NAME = "insy684-model"
EXPERIMENT = "crime-count"  # Random Forest (kept for older code that imports it)

# Model type -> (estimator, MLflow experiment, settings to try).
MODELS = {
    "random_forest": (
        RandomForestRegressor,
        EXPERIMENT,
        [
            {"n_estimators": n, "max_depth": d}
            for n in (100, 300)
            for d in (5, 10, None)
        ],
    ),
    "gradient_boosting": (
        GradientBoostingRegressor,
        "crime-count-gbr",
        [
            {"n_estimators": n, "learning_rate": lr, "max_depth": 3}
            for n in (100, 300)
            for lr in (0.05, 0.1)
        ],
    ),
}
EXPERIMENTS = [experiment for _, experiment, _ in MODELS.values()]

# MLflow 3 saves sklearn models with skops and only loads listed types.
# These are our own models, so trust their tree nodes and loss function.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree", "sklearn._loss.loss.HalfSquaredError"]


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5


def time_split(df, test_frac=0.2):
    """Oldest days train, most recent days test (no shuffling: lag features)."""
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[:cut], df.iloc[cut:]


def train(df, params, register=True, model="random_forest"):
    """Fit one model, log it to its MLflow experiment, return the run id."""
    estimator, experiment, _ = MODELS[model]
    train_df, test_df = time_split(df)
    # Floats for every feature, so the API accepts whole numbers or decimals.
    X_tr, y_tr = train_df[FEATURES].astype("float64"), train_df[TARGET]
    X_te, y_te = test_df[FEATURES].astype("float64"), test_df[TARGET]

    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        fitted = estimator(random_state=42, **params).fit(X_tr, y_tr)
        preds = fitted.predict(X_te)

        mlflow.log_params({"model": model, **params})
        mlflow.log_metrics({
            "rmse": rmse(y_te, preds),
            "mae": mean_absolute_error(y_te, preds),
            "baseline_rmse_mean": rmse(y_te, [y_tr.mean()] * len(y_te)),
            "baseline_rmse_lag7": rmse(y_te, X_te["lag_7"]),
        })
        mlflow.sklearn.log_model(
            fitted,
            name="model",
            signature=infer_signature(X_tr, preds),
            input_example=X_tr.head(3),
            registered_model_name=MODEL_NAME if register else None,
            skops_trusted_types=TRUSTED_TYPES,
        )
        return run.info.run_id


def promote_best():
    """Give the 'champion' alias to the registered version with the lowest RMSE.

    Only runs that were actually registered can become champion, so a run
    logged with register=False is skipped instead of silently stopping the
    promotion. Returns the champion's version number, or None (with a
    message saying why) if no champion could be set.
    """
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    version_of_run = {v.run_id: v.version for v in versions}
    if not version_of_run:
        print(f"No champion set: no registered versions of '{MODEL_NAME}' yet.")
        return None

    runs = mlflow.search_runs(
        experiment_names=EXPERIMENTS,
        # Newest run wins a tie, so retraining replaces an equal older model.
        order_by=["metrics.rmse ASC", "attributes.start_time DESC"],
    )
    if runs.empty or "metrics.rmse" not in runs:
        print(f"No champion set: no runs with an RMSE in {EXPERIMENTS}.")
        return None

    is_registered = runs["run_id"].isin(version_of_run)
    registered = runs[is_registered & runs["metrics.rmse"].notna()]
    if registered.empty:
        print("No champion set: none of the logged runs has a registered version.")
        return None

    best = registered.iloc[0]
    version = version_of_run[best["run_id"]]
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    model = best.get("params.model")
    model = "random_forest" if pd.isna(model) else model  # runs from before this change
    print(f"champion = version {version} ({model}, rmse {best['metrics.rmse']:.2f})")
    return version


def compare():
    """Best run of each model type, so the two experiments can be compared."""
    runs = mlflow.search_runs(experiment_names=EXPERIMENTS)
    if runs.empty:
        return runs
    runs["model"] = runs.get("params.model", pd.Series(index=runs.index, dtype=object))
    runs["model"] = runs["model"].fillna("random_forest")
    best = runs.sort_values("metrics.rmse").groupby("model", as_index=False).first()
    table = best[["model", "metrics.rmse", "metrics.mae", "metrics.baseline_rmse_mean"]]
    return table.rename(
        columns={
            "metrics.rmse": "rmse",
            "metrics.mae": "mae",
            "metrics.baseline_rmse_mean": "baseline_rmse_mean",
        }
    ).sort_values("rmse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/crimes_montreal_en.csv")
    args = parser.parse_args()

    df = preprocess(load_crimes(args.data))
    for model, (_, _, grid) in MODELS.items():
        for params in grid:
            train(df, params, model=model)
    promote_best()
    print("\nBest run of each model type:")
    print(compare().round(2).to_string(index=False))
