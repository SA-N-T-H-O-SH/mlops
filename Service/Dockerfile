FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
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

RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/Service/requirements.txt

# Copy the entire workspace into /app
COPY . /app

# Ensure python paths are configured correctly
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
