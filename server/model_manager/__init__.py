"""
STT Model Adapter Layer.

Provides an abstract interface (BaseSTTModel) for plugging in different
Speech-to-Text engines, a model registry/factory, and concrete adapters.
"""

from .base import BaseSTTModel, STTConfig, STTResult
from .registry import ModelRegistry

__all__ = [
    "BaseSTTModel",
    "STTConfig",
    "STTResult",
    "ModelRegistry",
]
