"""Traffic simulator: sends days the model never trained on to the model API.

It takes the most recent 20% of days (the same days src/train.py holds out
for testing, so the model has never seen them), turns each day into the six
model inputs, and posts them to /predict together with the real crime count.

Drift option: multiply every daily crime count by DRIFT_FACTOR (default 1.6,
i.e. 60% more crimes) before building the inputs. This imitates the world
changing after training, so Evidently should flag it.

Settings (environment variables; docker-compose sets them):
    API_URL       model API address            (http://model-api:8000)
    DATA_PATH     raw crime CSV                (data/crimes_montreal_en.csv)
    RATE          requests per second          (2)
    MAX_REQUESTS  stop after this many, 0=never (0)
    DRIFT         true = drifted data from the start (false)
    DRIFT_AFTER   send N normal requests, then switch to drift (off)
    DRIFT_FACTOR  how much to scale crime counts when drifting (1.6)

Run locally against the stack started with docker compose:
    API_URL=http://localhost:8000 DRIFT=true python -m simulator.simulate
"""
import logging
import os
import time

import pandas as pd
import requests

from src.data import FEATURES, TARGET, add_features, daily_counts, load_crimes

logger = logging.getLogger("simulator")
TEST_FRACTION = 0.2  # same holdout as time_split() in src/train.py


def build_rows(raw: pd.DataFrame, drift_factor: float = 1.0) -> pd.DataFrame:
    """Model inputs + real count for the days held out from training."""
    counts = daily_counts(raw)
    if drift_factor != 1.0:
        counts = (counts * drift_factor).round().astype(int)
    df = add_features(counts)
    cut = int(len(df) * (1 - TEST_FRACTION))
    return df.iloc[cut:]


def to_payload(row: pd.Series) -> dict:
    return {
        "features": {name: float(row[name]) for name in FEATURES},
        "actual": float(row[TARGET]),
    }


def run(
    api_url: str,
    normal: pd.DataFrame,
    drifted: pd.DataFrame,
    rate: float = 2.0,
    max_requests: int = 0,
    drift: bool = False,
    drift_after: int | None = None,
    session=None,
    sleep=time.sleep,
) -> dict:
    """Send requests in date order, looping over the unseen days.

    Returns how many requests succeeded and failed.
    """
    session = session or requests.Session()
    stats = {"ok": 0, "failed": 0, "drifted": 0}
    sent = 0
    while max_requests == 0 or sent < max_requests:
        use_drift = drift or (drift_after is not None and sent >= drift_after)
        rows = drifted if use_drift else normal
        row = rows.iloc[sent % len(rows)]
        try:
            resp = session.post(f"{api_url}/predict", json=to_payload(row), timeout=10)
            ok = resp.status_code == 200
        except requests.RequestException as exc:
            logger.warning("request failed: %s", exc)
            ok, resp = False, None
        stats["ok" if ok else "failed"] += 1
        stats["drifted"] += int(use_drift)
        sent += 1
        if resp is not None and resp.status_code == 503:
            logger.warning("API has no model yet (503); waiting 10s")
            sleep(10)
        if sent % 50 == 0:
            logger.info("sent %d requests %s", sent, stats)
        sleep(1 / rate)
    return stats


def _env_flag(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in ("1", "true", "yes")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    api_url = os.getenv("API_URL", "http://model-api:8000").rstrip("/")
    data_path = os.getenv("DATA_PATH", "data/crimes_montreal_en.csv")
    drift_after = os.getenv("DRIFT_AFTER", "").strip()
    factor = float(os.getenv("DRIFT_FACTOR", "1.6"))

    while not os.path.exists(data_path):
        logger.warning("waiting for %s (put the crime CSV in data/)", data_path)
        time.sleep(30)
    raw = load_crimes(data_path)
    normal, drifted = build_rows(raw), build_rows(raw, drift_factor=factor)
    logger.info("loaded %d unseen days; drift factor %.2f", len(normal), factor)

    stats = run(
        api_url,
        normal,
        drifted,
        rate=float(os.getenv("RATE", "2")),
        max_requests=int(os.getenv("MAX_REQUESTS", "0")),
        drift=_env_flag("DRIFT"),
        drift_after=int(drift_after) if drift_after else None,
    )
    logger.info("done %s", stats)


if __name__ == "__main__":
    main()
