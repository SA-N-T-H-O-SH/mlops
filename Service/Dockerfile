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

RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple && \
    pip install --no-cache-dir -r /app/Service/requirements.txt --extra-index-url https://pypi.org/simple

# Copy the entire workspace into /app
COPY . /app

# Ensure python paths are configured correctly
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
