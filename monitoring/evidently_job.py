"""Evidently monitoring job: drift + model performance from logged predictions.

Every CHECK_INTERVAL seconds it:
  1. reads the latest WINDOW predictions the API saved in PostgreSQL,
  2. compares their inputs with reference data using Evidently, and
     measures model error (MAE, RMSE) where the real crime count is known,
  3. saves the results as one row in the `drift_metrics` table (Grafana
     reads it from there),
  4. if drift is detected, starts retraining by running the Prefect
     training flow (at most once per RETRAIN_COOLDOWN seconds).

How drift is decided:
  - Reference = training days from the last year (REFERENCE_DAYS) in the
    same months as the predictions being checked. Crime is seasonal (busier
    in summer), so June traffic is compared with last June, not a whole year.
  - A feature has drifted when its distribution moved by more than
    DRIFT_THRESHOLD standard deviations (Evidently's normed Wasserstein
    distance; default 1.0).
  - The data has drifted when at least DRIFT_SHARE of the monitored
    features drifted (default 0.5).
  - `month` is not checked for drift; it is used to pick the matching
    reference months instead.
"""
import logging
import os
import time
import warnings
from datetime import datetime, timezone

import pandas as pd
import sqlalchemy as sa
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.metrics import MAE, RMSE, ValueDrift

from src.data import load_crimes, preprocess
from src.train import time_split

logger = logging.getLogger("evidently-job")

DRIFT_COLUMNS = ["lag_1", "lag_7", "rolling_mean_7", "day_of_week", "is_weekend"]

metadata = sa.MetaData()
drift_metrics = sa.Table(
    "drift_metrics",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("window_size", sa.Integer, nullable=False),
    sa.Column("drift_share", sa.Float, nullable=False),
    sa.Column("drifted_columns", sa.Integer, nullable=False),
    sa.Column("dataset_drift", sa.Boolean, nullable=False),
    *[sa.Column(f"{col}_drift", sa.Float) for col in DRIFT_COLUMNS],
    sa.Column("mae", sa.Float),
    sa.Column("rmse", sa.Float),
    sa.Column("retrain_triggered", sa.Boolean, nullable=False),
)


def reference_data(raw: pd.DataFrame, days: int = 365) -> pd.DataFrame:
    """The most recent `days` training days: what 'normal' looked like."""
    train_df, _ = time_split(preprocess(raw))
    return train_df.tail(days)


def seasonal_reference(
    reference: pd.DataFrame, current: pd.DataFrame, min_rows: int = 20
) -> pd.DataFrame:
    """Reference days from the same months as the current predictions.

    Falls back to the whole reference if too few days match.
    """
    months = set(current["month"].dropna().astype(int))
    same_months = reference[reference["month"].isin(months)]
    return same_months if len(same_months) >= min_rows else reference


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = 1.0,
    drift_share: float = 0.5,
) -> dict:
    """Evidently data drift on the monitored features."""
    definition = DataDefinition(numerical_columns=DRIFT_COLUMNS)
    ref = Dataset.from_pandas(
        reference[DRIFT_COLUMNS].astype(float), data_definition=definition
    )
    cur = Dataset.from_pandas(
        current[DRIFT_COLUMNS].astype(float), data_definition=definition
    )
    report = Report(
        [
            ValueDrift(column=col, method="wasserstein", threshold=threshold)
            for col in DRIFT_COLUMNS
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = report.run(cur, ref).dict()["metrics"]
    # Each result names its column; the score is the normed Wasserstein distance.
    scores = {m["config"]["column"]: float(m["value"]) for m in results}
    drifted = sum(score > threshold for score in scores.values())
    share = drifted / len(DRIFT_COLUMNS)
    return {
        "drift_share": share,
        "drifted_columns": drifted,
        "dataset_drift": share >= drift_share,
        **{f"{col}_drift": score for col, score in scores.items()},
    }


def model_performance(current: pd.DataFrame) -> dict:
    """Evidently MAE and RMSE on the predictions whose real count is known."""
    known = current.dropna(subset=["actual"])[["actual", "prediction"]].astype(float)
    if len(known) < 2:
        return {"mae": None, "rmse": None}
    definition = DataDefinition(
        numerical_columns=["actual", "prediction"],
        regression=[Regression(target="actual", prediction="prediction")],
    )
    data = Dataset.from_pandas(known, data_definition=definition)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mae, rmse = Report([MAE(), RMSE()]).run(data, None).dict()["metrics"]
    return {"mae": float(mae["value"]["mean"]), "rmse": float(rmse["value"])}


def latest_predictions(engine, window: int) -> pd.DataFrame:
    """The newest `window` logged predictions, oldest first."""
    if not sa.inspect(engine).has_table("predictions"):
        return pd.DataFrame()
    query = sa.text("SELECT * FROM predictions ORDER BY id DESC LIMIT :n")
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"n": window})
    return df.iloc[::-1].reset_index(drop=True)


class DriftMonitor:
    def __init__(
        self,
        engine,
        reference: pd.DataFrame,
        retrain,
        window: int = 100,
        min_rows: int = 30,
        threshold: float = 1.0,
        drift_share: float = 0.5,
        retrain_cooldown: float = 3600,
        clock=time.monotonic,
    ):
        self.engine = engine
        self.reference = reference
        self.retrain = retrain
        self.window = window
        self.min_rows = min_rows
        self.threshold = threshold
        self.drift_share = drift_share
        self.retrain_cooldown = retrain_cooldown
        self.clock = clock
        self._last_retrain = None
        metadata.create_all(engine)

    def check(self) -> dict | None:
        """Run one check and save it. Returns the saved row, or None if too few rows."""
        current = latest_predictions(self.engine, self.window)
        if len(current) < self.min_rows:
            logger.info(
                "only %d predictions logged, need %d", len(current), self.min_rows
            )
            return None

        row = {
            "created_at": datetime.now(timezone.utc),
            "window_size": len(current),
            **detect_drift(
                seasonal_reference(self.reference, current),
                current,
                self.threshold,
                self.drift_share,
            ),
            **model_performance(current),
            "retrain_triggered": False,
        }
        if row["dataset_drift"] and self._cooldown_over():
            logger.warning(
                "drift detected (share %.2f): retraining", row["drift_share"]
            )
            self._last_retrain = self.clock()
            row["retrain_triggered"] = True
            try:
                self.retrain()
            except Exception:
                logger.exception("retraining failed")

        with self.engine.begin() as conn:
            conn.execute(drift_metrics.insert().values(**row))
        logger.info(
            "drift_share=%.2f dataset_drift=%s mae=%s retrain=%s",
            row["drift_share"],
            row["dataset_drift"],
            row["mae"],
            row["retrain_triggered"],
        )
        return row

    def _cooldown_over(self) -> bool:
        return (
            self._last_retrain is None
            or self.clock() - self._last_retrain >= self.retrain_cooldown
        )


def retrain_with_flow(data_path: str) -> None:
    """Retrain by running the team's Prefect training flow.

    In production the data file would first be refreshed with the newest
    crimes; here it retrains on the file in data/.
    """
    from flows.training_flow import training_flow

    training_flow(data_path=data_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    data_path = os.getenv("DATA_PATH", "data/crimes_montreal_en.csv")
    interval = float(os.getenv("CHECK_INTERVAL", "60"))

    while not os.path.exists(data_path):
        logger.warning("waiting for %s (put the crime CSV in data/)", data_path)
        time.sleep(30)
    reference = reference_data(
        load_crimes(data_path), days=int(os.getenv("REFERENCE_DAYS", "365"))
    )

    engine = sa.create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    monitor = DriftMonitor(
        engine,
        reference,
        retrain=lambda: retrain_with_flow(data_path),
        window=int(os.getenv("WINDOW", "100")),
        min_rows=int(os.getenv("MIN_ROWS", "30")),
        threshold=float(os.getenv("DRIFT_THRESHOLD", "1.0")),
        drift_share=float(os.getenv("DRIFT_SHARE", "0.5")),
        retrain_cooldown=float(os.getenv("RETRAIN_COOLDOWN", "3600")),
    )
    logger.info(
        "monitoring every %.0fs against %d reference days", interval, len(reference)
    )
    while True:
        try:
            monitor.check()
        except Exception:
            logger.exception("check failed; trying again next interval")
        time.sleep(interval)


if __name__ == "__main__":
    main()
