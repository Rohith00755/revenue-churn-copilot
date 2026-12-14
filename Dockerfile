FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml setup.cfg setup.py ./
COPY src ./src
COPY sql ./sql
COPY data/playbooks ./data/playbooks

RUN pip install --upgrade pip setuptools && \
    pip install ".[gcp]"

# Optional baked-in local warehouse + model for instant Cloud Run demo startup;
# override REVGUARD_WAREHOUSE_BACKEND=bigquery in GCP production.
RUN python -m revguard.warehouse.bootstrap && \
    python -m revguard.ml.train --epochs 25

EXPOSE 8080

CMD ["sh", "-c", "uvicorn revguard.api.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
