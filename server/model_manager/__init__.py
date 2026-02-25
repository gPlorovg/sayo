"""
STT Model Adapter Layer.

Provides an abstract interface (BaseSTTModel) for plugging in different
Speech-to-Text engines, a model registry/factory, concrete adapters,
and a high-level ModelRepository for config-driven adapter management.
"""

from .base import BaseSTTModel, STTConfig, STTResult
from .registry import (
    ModelRegistry,
    ModelRepository,
    ModelEntry,
    ModelDependencies,
    RuntimeHints,
    GlobalConfig,
)

# Trigger adapter auto-registration
from . import adapters  # noqa: F401

__all__ = [
    "BaseSTTModel",
    "STTConfig",
    "STTResult",
    "ModelRegistry",
    "ModelRepository",
    "ModelEntry",
    "ModelDependencies",
    "RuntimeHints",
    "GlobalConfig",
]
