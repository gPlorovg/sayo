"""
Model Registry — a simple factory for STT adapters.

Usage::

    from models.registry import ModelRegistry

    # Registration (typically at module level via decorator):
    @ModelRegistry.register("nemo_fastconformer")
    class NemoFastConformerAdapter(BaseSTTModel): ...

    # Creation:
    adapter = ModelRegistry.create("nemo_fastconformer")
"""

from __future__ import annotations

import logging
from typing import Type

from .base import BaseSTTModel

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Global registry mapping ``model_type`` strings to adapter classes.

    Adapters self-register via the :meth:`register` decorator or by
    calling ``ModelRegistry.register_class(type_name, cls)`` directly.
    """

    _adapters: dict[str, Type[BaseSTTModel]] = {}

    # ── Public API ───────────────────────────────────────────────────────

    @classmethod
    def register(cls, model_type: str):
        """
        Class decorator to register an adapter.

        Example::

            @ModelRegistry.register("mock")
            class MockAdapter(BaseSTTModel): ...
        """
        def decorator(adapter_cls: Type[BaseSTTModel]):
            cls.register_class(model_type, adapter_cls)
            return adapter_cls
        return decorator

    @classmethod
    def register_class(cls, model_type: str, adapter_cls: Type[BaseSTTModel]):
        """Imperatively register *adapter_cls* under *model_type*."""
        if model_type in cls._adapters:
            logger.warning(
                "Overwriting existing adapter for type '%s': %s -> %s",
                model_type,
                cls._adapters[model_type].__name__,
                adapter_cls.__name__,
            )
        cls._adapters[model_type] = adapter_cls
        logger.debug("Registered adapter '%s' -> %s", model_type, adapter_cls.__name__)

    @classmethod
    def create(cls, model_type: str) -> BaseSTTModel:
        """
        Instantiate (but do NOT load) an adapter by *model_type*.

        Raises
        ------
        KeyError
            If *model_type* has not been registered.
        """
        if model_type not in cls._adapters:
            available = ", ".join(sorted(cls._adapters)) or "(none)"
            raise KeyError(
                f"Unknown model type '{model_type}'. "
                f"Available: {available}"
            )
        return cls._adapters[model_type]()

    @classmethod
    def list_available(cls) -> list[str]:
        """Return sorted list of registered model type strings."""
        return sorted(cls._adapters.keys())
