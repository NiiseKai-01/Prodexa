# syntax=docker/dockerfile:1

# ---------- Base build stage ----------
FROM python:3.12-slim AS base

# System deps needed for: psycopg2 (libpq), Pillow/OpenCV (jpeg/png libs), torch (build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    libgl1 \
    libglib2.0-0 \
    libjpeg62-turbo-dev \
    zlib1g-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    # CPU-only torch/torchvision: this project runs on CPU (DEVICE=cpu
    # in .env). Installing from PyPI's default index instead of
    # PyTorch's CPU wheel index would pull ~2-3GB of unused NVIDIA
    # CUDA libraries into every image build, since PyPI's default torch
    # wheel bundles the full CUDA runtime regardless of GPU presence.
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# ---------- Final runtime stage ----------
FROM base AS runtime

WORKDIR /app

COPY backend/ /app/backend/
WORKDIR /app/backend

# Non-root user for safety
RUN useradd -m -u 1000 appuser \
    && mkdir -p uploaded_images embeddings \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
