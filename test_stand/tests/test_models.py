"""
Unit tests for the STT adapter layer (via ModelRepository).

Run::

    pytest test_stand/tests/test_models.py -v

Supports both new per-model directory layout and legacy single config.yaml.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# ── Ensure project root is importable ────────────────────────────────
_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from server.model_manager import (
    BaseSTTModel,
    ModelRegistry,
    ModelRepository,
    STTConfig,
    STTResult,
    RuntimeHints,
    GlobalConfig,
)


# ── Fixtures ─────────────────────────────────────────────────────────

# Minimal mock model.yaml for self-contained tests
_MOCK_MODEL_YAML = """\
id: "mock"
adapter: "mock"
description: "Fake adapter for CI / load testing"
language_code: "any"
sample_rate: 16000
can_stream: true
latency: 0.0
dependencies:
  packages:
    - "numpy>=1.24.0"
runtime:
  min_vram_gb: 0.0
  max_batch_size: 128
"""

_MODELS_YAML = """\
defaults:
  device: "cpu"
  sample_rate: 16000
vad:
  threshold: 0.5
"""


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory) -> Path:
    """Create a temporary models/ directory with a mock model."""
    root = tmp_path_factory.mktemp("models")
    mock_dir = root / "mock"
    mock_dir.mkdir()
    (mock_dir / "model.yaml").write_text(_MOCK_MODEL_YAML)
    (root / "models.yaml").write_text(_MODELS_YAML)
    return root


@pytest.fixture(scope="module")
def repo(models_dir) -> ModelRepository:
    return ModelRepository.from_model_dir(models_dir)


@pytest.fixture(scope="module")
def real_repo() -> ModelRepository | None:
    """Load real models/ if available (for local testing)."""
    real_dir = _root / "models"
    if real_dir.exists() and (real_dir / "models.yaml").exists():
        return ModelRepository.from_model_dir(real_dir)
    return None


@pytest.fixture(scope="module")
def legacy_config_path() -> Path:
    return _root / "server" / "model_manager" / "config.yaml"


@pytest.fixture(scope="module")
def legacy_repo(legacy_config_path) -> ModelRepository:
    if legacy_config_path.exists():
        return ModelRepository.from_config(legacy_config_path)
    return None


@pytest.fixture
def mock_config() -> STTConfig:
    return STTConfig(model_id="mock", language_code="any", device="cpu")


@pytest.fixture
def silence_audio() -> np.ndarray:
    """5 seconds of silence at 16 kHz."""
    return np.zeros(16_000 * 5, dtype=np.float32)


# ── Registry tests ───────────────────────────────────────────────────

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


# ── Repository tests (per-model dir layout) ─────────────────────────

class TestModelRepository:

    def test_list_models(self, repo):
        models = repo.list_models()
        assert "mock" in models
        assert len(models) >= 1

    def test_discovers_all_models(self, repo):
        models = repo.list_models()
        # At minimum, mock should always exist
        assert "mock" in models

    def test_get_entry(self, repo):
        entry = repo.get_entry("mock")
        assert entry.model_id == "mock"
        assert entry.sample_rate == 16_000

    def test_entry_has_model_dir(self, repo):
        """Per-model dir layout should set model_dir on each entry."""
        entry = repo.get_entry("mock")
        assert entry.model_dir is not None
        assert entry.model_dir.is_dir()

    def test_unknown_model_raises(self, repo):
        with pytest.raises(KeyError, match="Unknown model"):
            repo.get_entry("nonexistent_xyz")

    def test_get_creates_and_loads(self, repo):
        adapter = repo.get("mock", device="cpu", auto_load=True)
        assert adapter.is_loaded
        adapter.unload()

    def test_get_without_autoload(self, repo):
        adapter = repo.get("mock", device="cpu", auto_load=False)
        assert not adapter.is_loaded

    def test_dependencies(self, repo):
        deps = repo.get_dependencies("mock")
        assert isinstance(deps.packages, list)

    def test_all_packages(self, repo):
        pkgs = repo.get_all_packages("mock")
        assert isinstance(pkgs, list)

    def test_system_packages(self, repo):
        sys_pkgs = repo.get_system_packages("mock")
        assert isinstance(sys_pkgs, list)

    def test_runtime_hints(self, repo):
        hints = repo.get_runtime_hints("mock")
        assert isinstance(hints, RuntimeHints)
        assert hints.min_vram_gb >= 0.0

    def test_global_config(self, repo):
        cfg = repo.global_config
        assert isinstance(cfg, GlobalConfig)
        assert isinstance(cfg.vad, dict)


# ── Mock adapter tests ───────────────────────────────────────────────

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
        assert "5.00" in result.transcript
        adapter.unload()

    def test_transcribe_stream(self, mock_config, silence_audio):
        adapter = ModelRegistry.create("mock")
        adapter.load(mock_config)

        chunk_size = 16_000 // 2
        chunks = [
            silence_audio[i : i + chunk_size]
            for i in range(0, len(silence_audio), chunk_size)
        ]

        results = list(adapter.transcribe_stream(iter(chunks)))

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
