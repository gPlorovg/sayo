"""
Sber GigaAM-v3 adapter.

Wraps the ``gigaam`` library for offline and chunked-streaming
inference on Russian speech.

Target model variants:
    - ``"e2e_rnnt"``  — End-to-End RNN-T (BPE 1024, with punctuation)
    - ``"ctc"``       — CTC decoder   (BPE 256, no punctuation)
    - ``"rnnt"``      — Classic RNN-T  (BPE 1024, no punctuation)

All variants:
    - Input: 16 kHz mono PCM
    - Architecture: FastConformer (HuBERT-pretrained encoder)
    - Language: Russian

Requires:
    git clone https://github.com/salute-developers/GigaAM.git
    cd GigaAM && pip install -e .
"""

from __future__ import annotations

import logging
import tempfile
import time
from typing import Iterator

import numpy as np

from ..base import BaseSTTModel, STTConfig, STTResult
from ..registry import ModelRegistry

logger = logging.getLogger(__name__)


def _require_gigaam():
    """Lazy import guard — gives a clear install hint on failure."""
    try:
        import gigaam  # noqa: F401
        return gigaam
    except ImportError as exc:
        raise ImportError(
            "GigaAM is required for GigaAMAdapter.\n"
            "Install:\n"
            "  git clone https://github.com/salute-developers/GigaAM.git\n"
            "  cd GigaAM && pip install -e .\n"
            "Docs: https://github.com/salute-developers/GigaAM"
        ) from exc


@ModelRegistry.register("gigaam")
class GigaAMAdapter(BaseSTTModel):
    """
    Adapter for Sber GigaAM-v3.

    GigaAM's public API only exposes ``model.transcribe(filepath)``
    (file-based), so this adapter:

    - For ``transcribe()``: writes audio to a temp WAV, calls the API.
    - For ``transcribe_stream()``: accumulates audio in a rolling buffer
      and periodically flushes it through ``transcribe()``.  This gives
      pseudo-streaming with configurable buffer length.
    """

    #: Default buffer length for pseudo-streaming (seconds)
    DEFAULT_BUFFER_SEC: float = 3.0

    def __init__(self) -> None:
        self._model = None
        self._config: STTConfig | None = None

    # ── Interface ────────────────────────────────────────────────────────

    def load(self, config: STTConfig) -> None:
        gigaam = _require_gigaam()
        self._config = config

        # Model variant: "e2e_rnnt" (default), "ctc", "rnnt"
        variant = config.model_id or "e2e_rnnt"
        logger.info("Loading GigaAM model variant '%s' …", variant)

        self._model = gigaam.load_model(variant)
        logger.info("GigaAM model loaded.")

    def transcribe(self, audio: np.ndarray) -> STTResult:
        self._assert_loaded()
        import soundfile as sf

        t0 = time.perf_counter()

        # GigaAM only accepts file paths → write a temp WAV
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, audio, self._config.sample_rate)
            text = self._model.transcribe(tmp.name)

        elapsed = time.perf_counter() - t0
        duration_s = len(audio) / self._config.sample_rate
        rtf = elapsed / duration_s if duration_s > 0 else 0.0

        return STTResult(
            transcript=text if isinstance(text, str) else str(text),
            is_final=True,
            confidence=0.0,
            latency_ms=elapsed * 1000,
            metadata={
                "adapter": "gigaam",
                "variant": self._config.model_id,
                "rtf": round(rtf, 4),
            },
        )

    def transcribe_stream(
        self,
        audio_chunks: Iterator[np.ndarray],
    ) -> Iterator[STTResult]:
        """
        Pseudo-streaming: buffer N seconds, transcribe, yield, repeat.

        GigaAM has no native streaming API, so we simulate it by
        accumulating a buffer of ``buffer_sec`` seconds before
        flushing through ``transcribe()``.

        ``buffer_sec`` can be overridden via ``config.extra["buffer_sec"]``.
        """
        self._assert_loaded()

        buffer_sec = self._config.extra.get("buffer_sec", self.DEFAULT_BUFFER_SEC)
        buffer_samples = int(self._config.sample_rate * buffer_sec)

        buffer = np.array([], dtype=np.float32)
        chunk_idx = 0

        for incoming in audio_chunks:
            buffer = np.concatenate([buffer, incoming])

            while len(buffer) >= buffer_samples:
                segment = buffer[:buffer_samples]
                buffer = buffer[buffer_samples:]
                chunk_idx += 1

                result = self.transcribe(segment)
                result.is_final = False
                result.metadata["chunk_idx"] = chunk_idx
                result.metadata["mode"] = "pseudo_streaming"
                yield result

        # Flush remaining buffer
        if len(buffer) > 0:
            result = self.transcribe(buffer)
            result.is_final = True
            result.metadata["mode"] = "final_flush"
            yield result

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            # Attempt GPU cleanup
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info("GigaAM model unloaded.")
        self._config = None

    # ── Properties ───────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_info(self) -> dict:
        return {
            "name": "GigaAMAdapter",
            "type": "gigaam",
            "language": "ru",
            "streaming": False,
            "streaming_mode": "pseudo (buffered)",
            "variant": self._config.model_id if self._config else None,
        }

    # ── Internal ─────────────────────────────────────────────────────────

    def _assert_loaded(self) -> None:
        if self._model is None:
            raise RuntimeError(
                "GigaAMAdapter is not loaded. Call load() first."
            )
