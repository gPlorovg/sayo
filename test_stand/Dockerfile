# ============================================================================
# Test Stand Dockerfile
# ============================================================================
# Multi-stage build:
#   Stage 1 (base)    — installs stand base deps + codegen + unit tests
#   Stage 2 (runtime) — model-specific deps installed dynamically via entrypoint
#
# models/ is NOT baked into the image — mount it at runtime:
#   docker run -v ./models:/app/models -p 50051:50051 test-stand
#
# Build args:
#   MODEL_NAME  — model to load at runtime (default: mock)
#   DEVICE      — pytorch device (default: cpu)
#
# Usage:
#   docker build -t test-stand -f test_stand/Dockerfile ..
#   docker run -v ./models:/app/models -p 50051:50051 test-stand
# ============================================================================

FROM python:3.11-slim AS base

WORKDIR /app

# System deps for audio processing
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (changes less often → better cache)
COPY server/backend/requirements.txt /app/server/backend/requirements.txt
COPY test_stand/requirements.txt /app/test_stand/requirements.txt

RUN pip install --no-cache-dir \
    -r /app/server/backend/requirements.txt \
    -r /app/test_stand/requirements.txt

# Copy project code (NO models — mounted at runtime)
COPY server/  /app/server/
COPY test_stand/ /app/test_stand/

# Generate gRPC stubs
RUN PYTHONPATH=/app python -m server.backend.codegen

# ── Runtime stage ────────────────────────────────────────────────────
FROM base AS runtime

ARG MODEL_NAME=mock
ARG DEVICE=cpu

ENV STAND_MODEL=${MODEL_NAME}
ENV STAND_DEVICE=${DEVICE}
ENV STAND_PORT=50051
ENV STAND_MODELS_DIR=/app/models
ENV PYTHONPATH=/app

# models/ mount point
VOLUME /app/models

EXPOSE 50051

# Entrypoint validates config + installs model deps + starts server
COPY test_stand/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]

