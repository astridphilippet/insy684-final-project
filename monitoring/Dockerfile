# Built from the repo root (see docker-compose.yml): it reuses src/ for the
# reference data and flows/ to retrain when drift is detected.
FROM python:3.11-slim
WORKDIR /app
COPY monitoring/requirements.txt monitoring/requirements.txt
RUN pip install --no-cache-dir -r monitoring/requirements.txt
COPY src/ src/
COPY flows/ flows/
COPY monitoring/ monitoring/
CMD ["python", "-m", "monitoring.evidently_job"]
