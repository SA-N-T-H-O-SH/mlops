# One image for every Python service (gateway, worker, trainer, console, mlflow, simulator);
# the command decides the role. Model weights are NOT baked in: services load the production
# model from the registry in object storage (MinIO locally, S3 on AWS).
FROM python:3.11-slim-bookworm

# Convert APT repos to HTTPS to prevent 403 Forbidden CDN blocking
RUN (sed -i 's|http://|https://|g' /etc/apt/sources.list.d/debian.sources 2>/dev/null || \
     sed -i 's|http://|https://|g' /etc/apt/sources.list 2>/dev/null || true)

RUN apt-get update -o Acquire::Retries=5 && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements from Service folder
COPY Service/requirements.txt /app/Service/requirements.txt

# CPU wheels by default; build with --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 for GPU nodes
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --upgrade pip wheel "setuptools<81" && \
    pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url ${TORCH_INDEX} --extra-index-url https://pypi.org/simple && \
    pip install --no-cache-dir -r /app/Service/requirements.txt --extra-index-url https://pypi.org/simple

# Copy the workspace (see .dockerignore: no datasets, weights, secrets)
COPY . /app

# Run as an unprivileged user; writable dirs for model cache / ultralytics settings / temp training data
RUN useradd --create-home --uid 10001 app && \
    mkdir -p /app/models /app/outputs /tmp/wildlife-datasets && \
    chown -R app:app /app /tmp/wildlife-datasets
USER app

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib
