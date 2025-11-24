# Base Image
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System dependencies (for PyTorch, Pillow, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl libjpeg62-turbo-dev zlib1g-dev \
 && rm -rf /var/lib/apt/lists/*

# PyTorch CPU-only installation
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.4.1 torchvision==0.19.1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ./app ./app

RUN mkdir -p /app/models
COPY ./models /app/models

# Create outputs dir so saving works
RUN mkdir -p /app/outputs

# Expose API port
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
