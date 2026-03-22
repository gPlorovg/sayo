# ============================================================================
# {name} — model configuration
# ============================================================================
# Adapter: server/model_manager/adapters/{adapter}.py
# ============================================================================

# Metadata
id: "{model_id}"
adapter: "{adapter}"
description: "{description}"

# Model properties
language_code: "{language}"
sample_rate: {sample_rate}
can_stream: {can_stream}

latency: 0.0

# Dependencies
dependencies:
  packages: []
    # - "torch>=2.1.0"
  system_packages: []
  weights: []
    # - "weights/model.pt"

# Runtime hints
runtime:
  min_vram_gb: 0.0
  max_batch_size: 1
  quantization: null
