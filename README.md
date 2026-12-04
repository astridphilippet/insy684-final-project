# Montréal Crime Count Prediction

INSY 684 – Final Project | Desautels Faculty of Management 

## Team and Contributions

| Member | Role | Main contributions |
|---|---|---|
| Astrid Philippet | Repository setup and monitoring dashboards | Created the repository, the Docker Compose skeleton and the first CI workflow. Added the first data validation tests. Set up Prometheus metrics and the Grafana dashboards (latency, error rate and drift panels, drift alert) and persisted PostgreSQL data in a named volume. |
| Katerina Avvakumova | Data, tests and drift monitoring | Data loading, validation and preprocessing (`src/data.py`) with a committed sample dataset and tests. Traffic simulator, prediction logging to PostgreSQL and the Evidently drift job with its retraining trigger, plus their tests. |
| Anto Abousefian | MLflow experiments and model registry | MLflow server, data preparation script and training script (`src/train.py`). Champion alias used by the API. Gradient Boosting experiment, model comparison and promotion fix. |
| Jose Miguel Argueta | Training pipeline (Prefect) | Prefect training flow (`flows/training_flow.py`) that trains every model type, promotes the champion and compares models. Test that every model beats a naive baseline. |
| Mia Ghrayeb | Model API | FastAPI service (`api/`) that loads the champion model and serves `/predict`. Input validation, model reload after retraining, integration tests and pinned dependencies. README revision. |
| Taha Sajid Maqbool | CI/CD | Ruff and pytest steps in CI. Integration test for the API. CD workflow that publishes the Docker images, including the frontend, to GitHub Container Registry. Drift alert screenshot. |
| Orlane Donkpegan | README and frontend | README with the Mermaid architecture diagram. Flask frontend (`frontend/`), containerized and added to Docker Compose. |

## 1. Project Overview

This project develops an end-to-end machine learning
operations (MLOps) system to predict the daily number
of reported crimes in Montréal using historical
crime data.

The objective is to build a reproducible and
containerized machine learning system that covers
data validation, feature engineering, automated
model training, experiment tracking, model serving
and continuous monitoring.

The project focuses on the operational lifecycle of
a machine learning model, including its deployment,
accessibility, reliability and performance over time.

## 2. Dataset and Feature Engineering

The dataset is the City of Montréal's open
[Actes criminels](https://donnees.montreal.ca/dataset/actes-criminels)
dataset: criminal acts recorded by the Montréal
police (SPVM) since 2015, with one row per reported
incident. It is published under a CC-BY 4.0 licence.

The raw file uses French column names. The script
`src/prepare_data.py` translates it into the file the
pipeline expects (see "Prepare the Dataset" in
section 6):

`data/crimes_montreal_en.csv`

The `data/` folder is not committed to GitHub; each
team member downloads the file locally. A small
sample (`tests/data/sample_crimes.csv`) is committed
so the tests can run without the full dataset.

The preprocessing pipeline validates the raw data,
aggregates incidents by calendar day and assigns
a count of zero to days with no reported incidents.

The target variable is `crime_count`, representing
the total number of reported crimes per day.

The model uses six input features:

| Feature | Description |
|---|---|
| day_of_week | Day of the week, from Monday (0) to Sunday (6) |
| month | Month of the year |
| is_weekend | Binary indicator of whether the day is a weekend |
| lag_1 | Crime count from the previous day |
| lag_7 | Crime count from seven days earlier |
| rolling_mean_7 | Average daily crime count over the previous seven days |

Historical features are calculated using only
observations preceding the prediction date to
prevent target leakage.

## 3. System Architecture

The following diagram illustrates how the training,
serving and monitoring components interact.

Solid arrows are connections implemented in the
code. The dashed arrow to Alerts is the Grafana
alert rule that fires when drift share is high.

```mermaid
flowchart TD
    subgraph Training["Data and Training"]
        D[Montreal Crime Dataset]
        V[Data Validation]
        P[Feature Engineering]
        T[Prefect Training Flow]
        RF[Random Forest and Gradient Boosting]

        D --> V
        V --> P
        P --> T
        T --> RF
    end

    subgraph Tracking["Experiment Tracking and Registry"]
        M[MLflow Tracking]
        R[MLflow Model Registry]
        B[Champion Model]

        RF --> M
        RF -->|Register model versions| R
        M -->|Compare RMSE| B
        R -->|Assign champion alias| B
    end

    subgraph Serving["Model Serving"]
        U[User]
        F[Flask Frontend]
        A[FastAPI Model API]

        U -->|Submit inputs| F
        F -->|POST /predict| A
        A -->|Prediction response| F
        F -->|Display result| U
        R -->|Load champion model| A
    end

    subgraph Monitoring["Storage and Monitoring"]
        DB[(PostgreSQL)]
        S[Traffic Simulator]
        E[Evidently]
        PR[Prometheus]
        G[Grafana]
        AL[Alerts]

        M -->|Experiment metadata| DB
        S -->|Normal or drifted traffic| A
        A -->|Prediction logs| DB
        DB --> E
        P -->|Reference data| E
        E -->|Drift and error metrics| DB
        E -->|Retrain when drift is detected| T
        A -->|API metrics| PR
        PR --> G
        DB --> G
        G -.-> AL
    end

    subgraph Engineering["Engineering and Automation"]
        GH[GitHub Repository]
        CI[GitHub Actions CI]
        CD[GitHub Actions CD]
        CR[GitHub Container Registry]

        GH --> CI
        CI -->|Lint and tests| GH
        GH -->|Merge to main| CD
        CD -->|Publish images| CR
    end
```

## 4. Model Training and Experiment Tracking

Two model types are trained and compared through an
orchestrated Prefect pipeline (`flows/training_flow.py`):
a Random Forest Regressor and a Gradient Boosting
Regressor. The best run across both becomes the
champion model.

The training pipeline performs the following steps:

1. Load and validate the raw crime dataset.
2. Aggregate incidents and generate daily features.
3. Train every configuration of both model types.
4. Record model parameters and evaluation metrics
   in MLflow, one experiment per model type.
5. Register every trained model as a version of
   `insy684-model`.
6. Assign the `champion` alias to the version with
   the lowest RMSE.
7. Print the best run of each model type side by
   side.

The hyperparameter grids contain ten configurations
in total, all with `random_state=42`:

| Model | Hyperparameter | Values |
|---|---|---|
| Random Forest (6 runs) | n_estimators | 100, 300 |
| | max_depth | 5, 10, None |
| Gradient Boosting (4 runs) | n_estimators | 100, 300 |
| | learning_rate | 0.05, 0.1 |
| | max_depth | 3 |

The data is split chronologically, with the oldest
80% used for training and the most recent 20%
used for evaluation.

Each run records:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- RMSE of a historical mean baseline
- RMSE of a seven-day lag baseline

The model with the lowest RMSE is selected as the
champion, whichever type it is. If two runs tie,
the newer one wins, so retraining replaces an
equally good older model.

### MLflow Configuration

- Experiments: `crime-count` (Random Forest) and
  `crime-count-gbr` (Gradient Boosting)
- Registered model: `insy684-model`
- Best model alias: `champion`

## 5. Technology Stack

| Tool | Role in the Project |
|---|---|
| Pandas | Data loading, validation, aggregation and feature engineering |
| Scikit-learn | Random Forest and Gradient Boosting training and evaluation |
| Prefect | Orchestration of the automated training pipeline |
| MLflow | Experiment tracking, model registration and version management |
| FastAPI | REST API for serving predictions from registered models |
| Flask | User-facing application that communicates with the model API |
| Docker | Containerization of application components |
| Docker Compose | Coordination and networking of application services |
| PostgreSQL | MLflow metadata, logged predictions and Evidently drift metrics |
| Traffic Simulator | Generation of normal and drifted prediction requests |
| Evidently | Data drift and model performance evaluation |
| Prometheus | Collection of operational API metrics |
| Grafana | Visualization of system performance, drift and alerts |
| Pytest | Automated unit and integration testing |
| Ruff | Python linting and code quality checks |
| GitHub Actions | Automation of testing, linting and deployment workflows |
| GitHub Container Registry | Storage of the Docker images published by CD |
| Mermaid | Architecture documentation using diagram-as-code |

## 6. Local Setup

### Prerequisites

- Git
- Python
- Docker Desktop
- Docker Compose
- Access to the crime dataset

### Clone the Repository

```bash
git clone https://github.com/astridphilippet/insy684-final-project.git
cd insy684-final-project
```

### Configure Environment Variables

Create a local environment file using `.env.example`.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

Set your own values for these variables in `.env`:

- POSTGRES_USER
- POSTGRES_PASSWORD
- POSTGRES_DB

Optional settings for the traffic simulator are
described in section 10.

Use local credentials and do not commit the `.env`
file to GitHub.

### Prepare the Dataset

1. Download the CSV from the
   [Actes criminels](https://donnees.montreal.ca/dataset/actes-criminels)
   page on the Montréal open data portal.
2. Translate it into the file the pipeline expects.
   The script accepts the CSV or an Excel copy:

```bash
python -m src.prepare_data path/to/actes-criminels.csv
```

This writes `data/crimes_montreal_en.csv`, with
English column names and categories.

### Start the Services

```bash
docker compose up -d --build
```

Check the status of the containers:

```bash
docker compose ps
```

View service logs:

```bash
docker compose logs -f
```

Docker Compose starts PostgreSQL, MLflow, the
model API, the Flask frontend, Prometheus, Grafana,
the traffic simulator and the Evidently monitoring
job.

The API answers predictions only once a champion
model exists, so run the training pipeline below
after the first start.

### Run the Training Pipeline

The training flow runs from the repository root
in a Python environment containing the required
training dependencies.

Install the training dependencies (the same ones
the CI pipeline uses):

```bash
pip install "pandas<3.1" mlflow==3.18.0 scikit-learn prefect openpyxl
```

For local training on Windows PowerShell:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m flows.training_flow --data data/crimes_montreal_en.csv
```

For macOS or Linux:

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m flows.training_flow --data data/crimes_montreal_en.csv
```

The training flow registers every trained model in
MLflow and gives the best one the `champion` alias.
The API serves the champion and picks up a new one
automatically (see section 8).

## 7. Application Services

| Service | Local Address |
|---|---|
| PostgreSQL | localhost:5432 |
| MLflow | http://localhost:5000 |
| FastAPI | http://localhost:8000 |
| FastAPI Documentation | http://localhost:8000/docs |
| Flask Frontend | http://localhost:8080 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

## 8. Model API

The FastAPI service (`api/main.py`) serves the
model that has the `champion` alias in the MLflow
registry. Its library versions are pinned in
`api/requirements.txt` to match the MLflow v3.18.0
server.

The model is loaded when the first prediction
request is received. After that, the API checks
MLflow at most every 60 seconds
(`MODEL_REFRESH_SECONDS`). If retraining has moved
the champion alias to a new version, the API loads
it without a restart. If MLflow cannot be reached,
the API keeps serving the model it already has.

Every prediction is saved to PostgreSQL so that
Evidently can monitor it (section 10).

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | API status, whether a model is loaded and which version |
| POST | /predict | Generate a daily crime count prediction |
| GET | /metrics | Request count, latency and errors for Prometheus |

### Example Prediction Request

```json
{
  "features": {
    "day_of_week": 4,
    "month": 11,
    "is_weekend": 0,
    "lag_1": 42.0,
    "lag_7": 38.0,
    "rolling_mean_7": 40.5
  }
}
```

### Illustrative Response

```json
{
  "prediction": 41.2
}
```

The response above is illustrative and does not
represent an actual model evaluation.

An optional `actual` field can carry the real crime
count for that day. The traffic simulator sends it
so Evidently can measure the model's error.

### Input Validation

Each feature must be present and within its range,
otherwise the API answers `422` with a message
naming the problem:

| Feature | Accepted values |
|---|---|
| day_of_week | Whole number from 0 to 6 |
| month | Whole number from 1 to 12 |
| is_weekend | 0 or 1 |
| lag_1, lag_7, rolling_mean_7 | From 0 to 10,000 |

Unknown features and non-numeric values are also
rejected. The upper limit is far above real daily
counts, so drifted traffic is still accepted and
logged.

The API answers `503` when no champion model is
available yet.

## 9. Flask Frontend

The frontend (`frontend/app.py`) provides an
accessible interface for obtaining daily crime count
predictions without interacting directly with the
model API.

Users provide:

- Prediction date
- Crime count from the previous day
- Crime count from seven days earlier
- Average crime count over the previous seven days

The Flask application derives the calendar features
from the selected date and sends all six required
features to FastAPI in JSON format.

The prediction returned by FastAPI is displayed
through the web interface.

The frontend runs in its own Docker container on
port 8080 and reaches the model API over the
Docker Compose network.

![Flask frontend showing a prediction from the champion model](frontend/frontend.png)

*The frontend after submitting a prediction request. This screenshot
comes from a local run where the champion model was trained on the small
sample dataset in `tests/data/`, so the predicted value is low; with the
full Montréal dataset the prediction is on the scale of the real daily
counts.*

## 10. Monitoring and Drift Detection

The monitoring covers both application reliability
and model performance.

### Operational Monitoring

Prometheus collects the API's `/metrics` endpoint
every 15 seconds:

- API request counts
- Request latency
- Error rates

Grafana loads its data sources (Prometheus and
PostgreSQL) and the "Model API" dashboard from the
`grafana/` folder at startup, so the dashboard is
saved as code in the repository. It shows the
request rate, p95 latency, error rate and drift
share. Log in at http://localhost:3000.

### Model Monitoring

The Evidently job (`monitoring/evidently_job.py`)
runs every 60 seconds (`CHECK_INTERVAL`). Each time
it:

1. Reads the latest 100 predictions the API saved
   in PostgreSQL.
2. Compares their input features with reference
   data: training days from the same months of the
   most recent year, since crime is seasonal.
3. Marks a feature as drifted when its distribution
   moved by more than one standard deviation, and
   the data as drifted when at least half of the
   monitored features drifted.
4. Calculates MAE and RMSE for predictions that
   came with the real crime count.
5. Saves the results as one row in the
   `drift_metrics` table, which Grafana reads.
6.  If drift is detected, automatic retraining is triggered through the Prefect training flow. The models are retrained using the available crime dataset, registered in MLflow, and the best-performing model is assigned the `champion` alias based on RMSE. The retraining trigger (`retrain_triggered`) is recorded in PostgreSQL. `RETRAIN_COOLDOWN` (default 3600 seconds) limits how frequently retraining can be triggered.

### Traffic Simulation

The traffic simulator (`simulator/simulate.py`)
sends the most recent 20% of days (the days held
out from training, so the model has never seen
them) to the API, two requests per second, with
the real crime count for each day.

Drift is simulated by multiplying every daily crime
count by `DRIFT_FACTOR` (1.6 by default, i.e. 60%
more crimes). Set one of these in `.env`, then
restart the simulator with
`docker compose up -d simulator`:

| Setting | Effect |
|---|---|
| `DRIFT=false` | Normal traffic (default) |
| `DRIFT=true` | Drifted traffic from the start |
| `DRIFT_AFTER=200` | 200 normal requests, then drifted traffic |

### Normal Traffic Dashboard

With `DRIFT=false`, the simulator sends normal traffic. The screenshot shows the Model API dashboard over the last 6 hours.

![Normal traffic dashboard](docs/normal-traffic-dashboard.png)

Drift share stays low but is not zero. It spikes to about 0.4 around 21:20, before the drift test started. We have not yet identified the cause of these spikes.

### Drifted Traffic Dashboard

With `DRIFT=true`, every daily crime count is multiplied by `DRIFT_FACTOR` (1.6). The screenshot shows drift share rising to about 0.6.

![Drifted traffic dashboard](docs/drifted-traffic-dashboard.png)

The Grafana alert "Drift share high" is provisioned from `grafana/provisioning/alerting/drift-alert.yml`. It fires when drift share goes above 0.3. During testing, the threshold was temporarily lowered to 0.1 so the alert would fire.

### Drift Alert Firing

With `DRIFT=true`, drift share rises above 0.3 and the "Drift share high" alert moves to the Firing state in Grafana (Alerting → Alert rules).

![Drift share high alert in Firing state](docs/drift-alert-firing.png)

## 11. Testing and Continuous Integration

The project uses Pytest and Ruff to support automated
testing and Python code quality.

| Test file | What it checks |
|---|---|
| `test_data_validation.py` | Required columns are present; missing or unreadable dates are rejected |
| `test_preprocessing.py` | Daily counts and features from a known input; no missing days; features in valid ranges |
| `test_train.py` | Runs logged to each model type's experiment; champion chosen across both; comparison table |
| `test_training_flow.py` | The Prefect flow trains every model type, logs metrics, and every model beats a naive baseline |
| `test_predictions.py` | Predictions stay in a valid range and move the expected way when one feature changes |
| `test_monitoring.py` | Simulator and injected drift, prediction logging, drift detection on normal, drifted and seasonal data, error metrics, retraining trigger and cooldown |
| `test_integration.py` | Train, register a champion, then call the real API: predictions, input validation, `/metrics` and reloading a new champion |

GitHub Actions runs on every pull request and push:

- **CI** validates `docker-compose.yml`, lints with
  Ruff, runs the unit tests and runs the
  integration test as a separate job.
- **CD** builds the api, mlflow, frontend,
  simulator and evidently Docker images after every
  merge to `main` and publishes them to GitHub
  Container Registry
  (`ghcr.io/astridphilippet/insy684-<name>`).

## 12. Teardown

Stop and remove the application containers:

```bash
docker compose down
```

Restart the application:

```bash
docker compose up -d --build
```

A standard teardown keeps the data: PostgreSQL
(MLflow runs, logged predictions, drift metrics)
and the MLflow model files are stored in Docker
volumes.

To delete everything, including those volumes:

```bash
docker compose down -v
```

## 13. Collaboration Workflow

The project follows a feature-branch development
workflow:

1. Create a branch for each contribution.
2. Make descriptive commits.
3. Open a pull request.
4. Obtain a review from another team member.
5. Address review comments and verify automated checks.
6. Merge using a merge commit or rebase.

Credentials and sensitive environment variables
must never be committed to the repository.

## 14. Project Status

All core components are implemented, including training with MLflow and Prefect, model serving through FastAPI, the Flask frontend, PostgreSQL prediction logging, Evidently drift detection with automatic retraining enabled, Prometheus, Grafana, and CI/CD through GitHub Actions.
When data drift is detected and the retraining cooldown has elapsed, the Prefect training pipeline is automatically triggered to retrain the models and update the champion model in MLflow.

Remaining work:

- Grafana alert rule
- Monitoring screenshots for normal and drifted
  traffic
