# Built from the repo root (see docker-compose.yml) so it can use src/data.py.
FROM python:3.11-slim
WORKDIR /app
COPY simulator/requirements.txt simulator/requirements.txt
RUN pip install --no-cache-dir -r simulator/requirements.txt
COPY src/ src/
COPY simulator/ simulator/
CMD ["python", "-m", "simulator.simulate"]
