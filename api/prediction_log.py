"""Save every prediction to PostgreSQL so Evidently can monitor it later.

Each row holds the six model inputs, the prediction, and (when the caller
knows it) the actual crime count. The traffic simulator sends the actual
count, which lets Evidently measure how wrong the model is.

Logging never breaks a prediction: if the database is down, the API still
answers and the error is written to the log.
"""
import logging
from datetime import datetime, timezone

import sqlalchemy as sa

logger = logging.getLogger(__name__)

# Same inputs as FEATURES in src/data.py (the API container doesn't include src/).
FEATURES = ["day_of_week", "month", "is_weekend", "lag_1", "lag_7", "rolling_mean_7"]

metadata = sa.MetaData()
predictions = sa.Table(
    "predictions",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    *[sa.Column(name, sa.Float) for name in FEATURES],
    sa.Column("prediction", sa.Float, nullable=False),
    sa.Column("actual", sa.Float, nullable=True),
)


class PredictionLogger:
    def __init__(self, database_url: str | None):
        # No DATABASE_URL (e.g. running the API alone): logging is off.
        self.engine = (
            sa.create_engine(database_url, pool_pre_ping=True) if database_url else None
        )
        self._table_ready = False

    def log(
        self, features: dict, prediction: float, actual: float | None = None
    ) -> bool:
        """Insert one prediction. Returns True if it was saved."""
        if self.engine is None:
            return False
        try:
            if not self._table_ready:
                metadata.create_all(self.engine)  # creates the table only if missing
                self._table_ready = True
            row = {
                name: None if features.get(name) is None else float(features[name])
                for name in FEATURES
            }
            row["created_at"] = datetime.now(timezone.utc)
            row["prediction"] = float(prediction)
            row["actual"] = None if actual is None else float(actual)
            with self.engine.begin() as conn:
                conn.execute(predictions.insert().values(**row))
            return True
        except Exception:
            logger.exception("Could not save prediction to the database")
            return False
