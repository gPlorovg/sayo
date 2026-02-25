#!/usr/bin/env python3
"""
Scaffold generator for new STT models.

Creates:
  - models/<name>/model.yaml      (config from template)
  - server/model_manager/adapters/<adapter>.py  (adapter skeleton)

Usage:
    python -m server.model_manager.scaffold --name whisper-large --adapter whisper
"""

import argparse
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
ADAPTERS_DIR = PROJECT_ROOT / "server" / "model_manager" / "adapters"

# ── Templates ────────────────────────────────────────────────────────────────

MODEL_YAML_TEMPLATE = textwrap.dedent("""\
    # ============================================================================
    # {name} — model configuration
    # ============================================================================
    # Adapter: server/model_manager/adapters/{adapter}.py
    # ============================================================================

    # Metadata
    id: "{model_id}"
    adapter: "{adapter}"
    description: "TODO: describe your model"

    # Model properties
    language_code: "en"
    sample_rate: 16000
    can_stream: false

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
""")


def _adapter_template(adapter: str, class_name: str) -> str:
    return textwrap.dedent(f'''\
        """
        {class_name} — STT adapter.

        TODO: Describe the model and its capabilities.

        Requires:
            TODO: list pip packages
        """

        from __future__ import annotations

        import logging
        import time
        from typing import Iterator

        import numpy as np

        from ..base import BaseSTTModel, STTConfig, STTResult
        from ..registry import ModelRegistry

        logger = logging.getLogger(__name__)


        @ModelRegistry.register("{adapter}")
        class {class_name}(BaseSTTModel):
            """TODO: Adapter description."""

            def __init__(self) -> None:
                self._model = None
                self._config: STTConfig | None = None

            # ── Interface ────────────────────────────────────────────────────

            def load(self, config: STTConfig) -> None:
                self._config = config
                logger.info("Loading model '%s' on device '%s'...",
                            config.model_id, config.device)

                # TODO: Load your model here
                # self._model = ...

                logger.info("Model loaded.")

            def transcribe(self, audio: np.ndarray) -> STTResult:
                self._assert_loaded()

                t0 = time.perf_counter()

                # TODO: Implement transcription
                text = ""

                elapsed = time.perf_counter() - t0
                duration_s = len(audio) / self._config.sample_rate
                rtf = elapsed / duration_s if duration_s > 0 else 0.0

                return STTResult(
                    transcript=text,
                    is_final=True,
                    confidence=0.0,
                    latency_ms=elapsed * 1000,
                    metadata={{"adapter": "{adapter}", "rtf": round(rtf, 4)}},
                )

            def transcribe_stream(
                self,
                audio_chunks: Iterator[np.ndarray],
            ) -> Iterator[STTResult]:
                """Chunk-by-chunk inference (implement if model supports streaming)."""
                self._assert_loaded()

                chunk_idx = 0
                for chunk in audio_chunks:
                    chunk_idx += 1
                    t0 = time.perf_counter()

                    # TODO: Implement streaming transcription
                    text = ""

                    elapsed = time.perf_counter() - t0
                    yield STTResult(
                        transcript=text,
                        is_final=False,
                        confidence=0.0,
                        latency_ms=elapsed * 1000,
                        metadata={{"adapter": "{adapter}", "chunk_idx": chunk_idx}},
                    )

            def unload(self) -> None:
                if self._model is not None:
                    del self._model
                    self._model = None
                    logger.info("Model unloaded.")
                self._config = None

            # ── Properties ───────────────────────────────────────────────────

            @property
            def is_loaded(self) -> bool:
                return self._model is not None

            @property
            def model_info(self) -> dict:
                return {{
                    "name": "{class_name}",
                    "streaming": False,
                }}

            # ── Internal ─────────────────────────────────────────────────────

            def _assert_loaded(self) -> None:
                if self._model is None:
                    raise RuntimeError(
                        "{class_name} is not loaded. Call load() first."
                    )
    ''')


# ── CLI ──────────────────────────────────────────────────────────────────────

def _to_class_name(adapter: str) -> str:
    """whisper_large → WhisperLargeAdapter"""
    parts = adapter.replace("-", "_").split("_")
    return "".join(p.capitalize() for p in parts) + "Adapter"


def main():
    parser = argparse.ArgumentParser(description="Scaffold a new STT model")
    parser.add_argument("--name", required=True,
                        help="Model directory name (e.g. whisper-large)")
    parser.add_argument("--adapter", required=True,
                        help="Adapter registry key (e.g. whisper)")
    parser.add_argument("--id", default=None,
                        help="Model ID for the framework (defaults to --name)")
    args = parser.parse_args()

    model_name = args.name
    adapter_key = args.adapter
    model_id = args.id or model_name
    class_name = _to_class_name(adapter_key)

    model_dir = MODELS_DIR / model_name
    adapter_file = ADAPTERS_DIR / f"{adapter_key}.py"

    # ── Create model directory ───────────────────────────────────────
    if model_dir.exists():
        print(f"⚠  Model directory already exists: {model_dir}")
    else:
        model_dir.mkdir(parents=True)
        (model_dir / "weights").mkdir()
        print(f"✓ Created: {model_dir}/")
        print(f"  Created: {model_dir}/weights/")

    # ── Write model.yaml ─────────────────────────────────────────────
    yaml_path = model_dir / "model.yaml"
    if yaml_path.exists():
        print(f"⚠  Config already exists: {yaml_path}")
    else:
        yaml_content = MODEL_YAML_TEMPLATE.format(
            name=model_name,
            adapter=adapter_key,
            model_id=model_id,
        )
        yaml_path.write_text(yaml_content)
        print(f"✓ Created: {yaml_path}")

    # ── Write adapter ────────────────────────────────────────────────
    if adapter_file.exists():
        print(f"⚠  Adapter already exists: {adapter_file}")
    else:
        adapter_content = _adapter_template(adapter_key, class_name)
        adapter_file.write_text(adapter_content)
        print(f"✓ Created: {adapter_file}")

    # ── Summary ──────────────────────────────────────────────────────
    print()
    print("Next steps:")
    print(f"  1. Edit {yaml_path}")
    print(f"     - Set dependencies, language_code, sample_rate")
    print(f"  2. Edit {adapter_file}")
    print(f"     - Implement load(), transcribe(), unload()")
    print(f"  3. Place weights in {model_dir}/weights/")
    print(f"  4. make build-model MODEL={model_name}")
    print(f"  5. make run MODEL={model_name}")


if __name__ == "__main__":
    main()
