"""
Mock STT adapter — for testing without a GPU or real model.

Returns fixed / randomized placeholder text.  Useful for:
  - CI / unit tests
  - Load-testing the gRPC gateway
  - Verifying the bench runner pipeline
"""

from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from ..base import BaseSTTModel, STTConfig, STTResult
from ..registry import ModelRegistry


@ModelRegistry.register("mock")
class MockSTTAdapter(BaseSTTModel):
    """Fake adapter that returns canned transcriptions instantly."""

    def __init__(self) -> None:
        self._config: STTConfig | None = None
        self._loaded = False

    # ── Interface ────────────────────────────────────────────────────────

    def load(self, config: STTConfig) -> None:
        self._config = config
        self._loaded = True

    def transcribe(self, audio: np.ndarray) -> STTResult:
        self._assert_loaded()
        duration_s = len(audio) / self._config.sample_rate
        return STTResult(
            transcript=f"[MOCK] {duration_s:.2f}s of audio",
            is_final=True,
            confidence=1.0,
            latency_ms=0.0,
            metadata={"adapter": "mock", "audio_samples": len(audio)},
        )

    def transcribe_stream(
        self,
        audio_chunks: Iterator[np.ndarray],
    ) -> Iterator[STTResult]:
        self._assert_loaded()
        chunk_idx = 0
        for chunk in audio_chunks:
            chunk_idx += 1
            duration_s = len(chunk) / self._config.sample_rate
            yield STTResult(
                transcript=f"[MOCK partial #{chunk_idx}] {duration_s:.2f}s",
                is_final=False,
                confidence=1.0,
                latency_ms=0.0,
                metadata={"adapter": "mock", "chunk_idx": chunk_idx},
            )
        # Final result
        yield STTResult(
            transcript=f"[MOCK final] {chunk_idx} chunks processed",
            is_final=True,
            confidence=1.0,
        )

    def unload(self) -> None:
        self._config = None
        self._loaded = False

    # ── Properties ───────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_info(self) -> dict:
        return {
            "name": "MockSTTAdapter",
            "type": "mock",
            "params": 0,
            "language": "any",
            "streaming": True,
        }

    # ── Internal ─────────────────────────────────────────────────────────

    def _assert_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("MockSTTAdapter is not loaded. Call load() first.")
