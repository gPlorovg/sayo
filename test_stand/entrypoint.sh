#!/bin/bash
set -e

MODEL_NAME="${STAND_MODEL:-mock}"
DEVICE="${STAND_DEVICE:-cpu}"
PORT="${STAND_PORT:-50051}"
MODELS_DIR="${STAND_MODELS_DIR:-/app/models}"
RESOLVER="python3 -m server.model_manager.deps_resolver --models-dir ${MODELS_DIR}"

echo "============================================"
echo "  Test Stand — Entrypoint"
echo "  Model:  ${MODEL_NAME}"
echo "  Device: ${DEVICE}"
echo "  Port:   ${PORT}"
echo "============================================"

# ── Ensure gRPC stubs exist (needed for dev mode with volume mounts) ─
if [ ! -f /app/server/backend/src/generated/sayo_pb2.py ]; then
    echo "gRPC stubs not found, generating..."
    python3 -m server.backend.codegen
fi

# ── Validate config ──────────────────────────────────────────────────
echo ""
echo "Validating model configs..."
${RESOLVER} --validate
echo ""

# ── Show model info ──────────────────────────────────────────────────
echo "Model details:"
echo "--------------------------------------------"
${RESOLVER} --model "${MODEL_NAME}" --info
echo "--------------------------------------------"
echo ""

# ── Check weight files ───────────────────────────────────────────────
WEIGHTS=$(${RESOLVER} --model "${MODEL_NAME}" --weights)
if [ -n "$WEIGHTS" ]; then
    echo "Checking weight files..."
    MISSING=0
    while IFS= read -r weight_path; do
        if [ ! -f "$weight_path" ]; then
            echo "  ✗ MISSING: $weight_path"
            MISSING=1
        else
            echo "  ✓ Found:   $weight_path"
        fi
    done <<< "$WEIGHTS"

    if [ "$MISSING" -eq 1 ]; then
        echo "WARNING: Some weight files are missing. Model may fail to load."
    fi
    echo ""
fi

# ── Install model-specific pip dependencies ──────────────────────────
echo "Resolving pip dependencies for model '${MODEL_NAME}'..."

PACKAGES=$(${RESOLVER} --model "${MODEL_NAME}" --pip)

if [ -n "$PACKAGES" ]; then
    echo "Installing model dependencies..."
    echo "$PACKAGES" | pip install --no-cache-dir -r /dev/stdin
    echo "Dependencies installed."
else
    echo "No additional pip packages needed."
fi

echo ""
echo "Starting gRPC server..."
exec python3 -m test_stand.stand.server \
    --model "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --port "${PORT}"
