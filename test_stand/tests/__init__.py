"""
Unit tests for the STT adapter layer.

Run::

    cd backend
    python -m pytest src/tests/test_models.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is importable
_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.models import BaseSTTModel, ModelRegistry, STTConfig, STTResult
# Import mock adapter to trigger registration
import src.models.mock_adapter  # noqa: F401


# ── Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def mock_config() -> STTConfig:
    return STTConfig(model_id="mock", language_code="any", device="cpu")


@pytest.fixture
def silence_audio() -> np.ndarray:
    """5 seconds of silence at 16 kHz."""
    return np.zeros(16_000 * 5, dtype=np.float32)


# ── Registry tests ───────────────────────────────────────────────────────

class TestModelRegistry:

    def test_mock_is_registered(self):
        assert "mock" in ModelRegistry.list_available()

    def test_create_mock(self):
        adapter = ModelRegistry.create("mock")
        assert isinstance(adapter, BaseSTTModel)

    def test_unknown_type_raises(self):
        with pytest.raises(KeyError, match="Unknown model type"):
            ModelRegistry.create("nonexistent_model_xyz")

    def test_list_available_returns_sorted(self):
        available = ModelRegistry.list_available()
        assert available == sorted(available)


# ── Mock adapter tests ───────────────────────────────────────────────────

class TestMockAdapter:

    def test_not_loaded_initially(self):
        adapter = ModelRegistry.create("mock")
        assert adapter.is_loaded is False

    def test_load_and_unload(self, mock_config):
        adapter = ModelRegistry.create("mock")
        adapter.load(mock_config)
        assert adapter.is_loaded is True
        adapter.unload()
        assert adapter.is_loaded is False

    def test_transcribe_before_load_raises(self, silence_audio):
        adapter = ModelRegistry.create("mock")
        with pytest.raises(RuntimeError, match="not loaded"):
            adapter.transcribe(silence_audio)

    def test_transcribe(self, mock_config, silence_audio):
        adapter = ModelRegistry.create("mock")
        adapter.load(mock_config)

        result = adapter.transcribe(silence_audio)

        assert isinstance(result, STTResult)
        assert result.is_final is True
        assert "[MOCK]" in result.transcript
        assert "5.00" in result.transcript  # 5 seconds
        adapter.unload()

    def test_transcribe_stream(self, mock_config, silence_audio):
        adapter = ModelRegistry.create("mock")
        adapter.load(mock_config)

        # Split into 10 chunks of 0.5 s
        chunk_size = 16_000 // 2
        chunks = [
            silence_audio[i : i + chunk_size]
            for i in range(0, len(silence_audio), chunk_size)
        ]

        results = list(adapter.transcribe_stream(iter(chunks)))

        # 10 partial + 1 final
        assert len(results) == len(chunks) + 1
        assert all(not r.is_final for r in results[:-1])
        assert results[-1].is_final is True
        adapter.unload()

    def test_model_info(self, mock_config):
        adapter = ModelRegistry.create("mock")
        adapter.load(mock_config)
        info = adapter.model_info
        assert info["type"] == "mock"
        assert info["streaming"] is True
        adapter.unload()

    def test_transcribe_timed(self, mock_config, silence_audio):
        adapter = ModelRegistry.create("mock")
        adapter.load(mock_config)

        result = adapter.transcribe_timed(silence_audio)

        assert result.latency_ms >= 0
        assert "rtf" in result.metadata
        adapter.unload()
