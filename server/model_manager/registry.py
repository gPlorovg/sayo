"""
Model Registry — factory + dependency resolver for STT adapters.

Supports two configuration modes:

1. **Per-model directories** (recommended)::

       models/
       ├── models.yaml          # global config (VAD, defaults)
       ├── nemo-fastconformer/
       │   └── model.yaml
       └── mock/
           └── model.yaml

       repo = ModelRepository.from_model_dir("models/")

2. **Legacy single file**::

       repo = ModelRepository.from_config("path/to/config.yaml")

Usage::

    from server.model_manager.registry import ModelRegistry, ModelRepository

    @ModelRegistry.register("nemo_fastconformer")
    class NemoFastConformerAdapter(BaseSTTModel): ...

    repo = ModelRepository.from_model_dir("models/")
    adapter = repo.get("nemo-fastconformer")
    deps = repo.get_dependencies("nemo-fastconformer")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type

import yaml

from .base import BaseSTTModel, STTConfig

logger = logging.getLogger(__name__)


# ── Config Schema ────────────────────────────────────────────────────────────
# Central schema definition for model.yaml.
# Used for parsing, validation, and documentation.
#
# Format per field:
#   "yaml_key": {
#       "entry_attr":  attribute name on ModelEntry,
#       "type":        expected Python type (for validation),
#       "required":    True if field must be present,
#       "default":     default value if missing (ignored when required=True),
#   }

MODEL_SCHEMA: dict[str, dict[str, Any]] = {
    "id": {
        "entry_attr": "model_id",
        "type": str,
        "required": True,
    },
    "adapter": {
        "entry_attr": "adapter",
        "type": str,
        "required": True,
    },
    "description": {
        "entry_attr": "description",
        "type": str,
        "required": False,
        "default": "",
    },
    "language_code": {
        "entry_attr": "language_code",
        "type": str,
        "required": False,
        "default": "en",
    },
    "sample_rate": {
        "entry_attr": "sample_rate",
        "type": int,
        "required": False,
        "default": 16_000,
    },
    "can_stream": {
        "entry_attr": "can_stream",
        "type": bool,
        "required": False,
        "default": False,
    },
    "latency": {
        "entry_attr": "latency",
        "type": (int, float),
        "required": False,
        "default": 0.0,
    },
}
"""Schema for top-level model fields (excluding nested sections)."""

DEPENDENCY_SCHEMA: dict[str, dict[str, Any]] = {
    "packages": {
        "entry_attr": "packages",
        "type": list,
        "required": False,
        "default": [],
    },
    "weights": {
        "entry_attr": "weights",
        "type": list,
        "required": False,
        "default": [],
    },
    "requirements_file": {
        "entry_attr": "requirements_file",
        "type": str,
        "required": False,
        "default": None,
    },
    "system_packages": {
        "entry_attr": "system_packages",
        "type": list,
        "required": False,
        "default": [],
    },
}
"""Schema for the ``dependencies`` section."""

RUNTIME_SCHEMA: dict[str, dict[str, Any]] = {
    "min_vram_gb": {
        "entry_attr": "min_vram_gb",
        "type": (int, float),
        "required": False,
        "default": 0.0,
    },
    "max_batch_size": {
        "entry_attr": "max_batch_size",
        "type": int,
        "required": False,
        "default": 1,
    },
    "quantization": {
        "entry_attr": "quantization",
        "type": str,
        "required": False,
        "default": None,
    },
}
"""Schema for the ``runtime`` section."""

# Nested section keys (not part of MODEL_SCHEMA, but known top-level keys)
_NESTED_SECTIONS = {"dependencies", "runtime"}

# All known top-level YAML keys (for extracting `extra`)
_ALL_KNOWN_KEYS = set(MODEL_SCHEMA.keys()) | _NESTED_SECTIONS


# ── Schema helpers ───────────────────────────────────────────────────────────

def _validate_block(
    block: dict,
    schema: dict[str, dict[str, Any]],
    context: str,
) -> list[str]:
    """
    Validate a YAML block against a schema.

    Returns a list of error strings (empty if valid).
    """
    errors: list[str] = []

    for key, spec in schema.items():
        if spec["required"] and key not in block:
            errors.append(f"{context}: missing required field '{key}'")
            continue

        if key in block:
            value = block[key]
            expected = spec["type"]
            # None is always valid for optional fields
            if value is not None and not isinstance(value, expected):
                errors.append(
                    f"{context}: field '{key}' expected {expected}, "
                    f"got {type(value).__name__}"
                )

    return errors


def _extract_fields(
    block: dict,
    schema: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Extract fields from a YAML block according to schema.

    Returns a dict mapping ``entry_attr`` → value (with defaults applied).
    """
    result = {}
    for key, spec in schema.items():
        value = block.get(key, spec.get("default"))
        result[spec["entry_attr"]] = value
    return result


def _extract_extra(block: dict, schema: dict[str, dict[str, Any]]) -> dict:
    """Return fields from *block* that are NOT in *schema*."""
    known = set(schema.keys())
    return {k: v for k, v in block.items() if k not in known}


# ── Adapter Class Registry ───────────────────────────────────────────────────

class ModelRegistry:
    """
    Global registry mapping ``model_type`` strings to adapter *classes*.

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


# ── Dependency Info ──────────────────────────────────────────────────────────

@dataclass
class ModelDependencies:
    """Resolved dependency information for a single model entry."""

    packages: list[str] = field(default_factory=list)
    """Pip-installable package specifiers, e.g. ``["torch>=2.1.0"]``."""

    weights: list[str] = field(default_factory=list)
    """Paths to local weight files (relative to model dir or absolute)."""

    requirements_file: str | None = None
    """Path to a pip requirements file (relative to model dir)."""

    system_packages: list[str] = field(default_factory=list)
    """System (apt) packages needed by this model."""

    def all_packages(self, config_root: Path | None = None) -> list[str]:
        """
        Merge inline ``packages`` with lines from ``requirements_file``.

        Parameters
        ----------
        config_root : Path, optional
            Base directory for resolving ``requirements_file`` path.
            Defaults to CWD.

        Returns
        -------
        list[str]
            Deduplicated list of pip requirement specifiers.
        """
        result = list(self.packages)

        if self.requirements_file:
            root = config_root or Path.cwd()
            req_path = root / self.requirements_file
            if req_path.exists():
                with open(req_path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            if line not in result:
                                result.append(line)
            else:
                logger.warning(
                    "Requirements file not found: %s", req_path
                )

        return result

    @classmethod
    def from_block(cls, block: dict) -> "ModelDependencies":
        """Create from a YAML ``dependencies`` block using schema."""
        fields = _extract_fields(block, DEPENDENCY_SCHEMA)
        return cls(**fields)


# ── Runtime Hints ────────────────────────────────────────────────────────────

@dataclass
class RuntimeHints:
    """Resource and scheduling hints for distributed model placement."""

    min_vram_gb: float = 0.0
    """Minimum VRAM (GB) required to load the model."""

    max_batch_size: int = 1
    """Maximum concurrent inference batch size."""

    quantization: str | None = None
    """Quantization scheme if any: ``"int8"``, ``"fp16"``, ``None``."""

    extra: dict[str, Any] = field(default_factory=dict)
    """Arbitrary runtime parameters."""

    @classmethod
    def from_block(cls, block: dict) -> "RuntimeHints":
        """Create from a YAML ``runtime`` block using schema."""
        fields = _extract_fields(block, RUNTIME_SCHEMA)
        extra = _extract_extra(block, RUNTIME_SCHEMA)
        return cls(**fields, extra=extra)


# ── Model Entry (single model from config) ───────────────────────────────────

@dataclass
class ModelEntry:
    """Parsed representation of one model block from ``model.yaml``."""

    name: str
    """Config key / directory name, e.g. ``"nemo-fastconformer"``."""

    model_id: str
    """Framework-specific model identifier, e.g.
    ``"stt_en_fastconformer_hybrid_large_streaming_480ms"``."""

    adapter: str = ""
    """Adapter registry key matching ``@ModelRegistry.register(...)``."""

    sample_rate: int = 16_000
    language_code: str = "en"
    description: str = ""
    can_stream: bool = False
    latency: float = 0.0

    dependencies: ModelDependencies = field(default_factory=ModelDependencies)
    """Dependency info (packages, weights, requirements file)."""

    runtime: RuntimeHints = field(default_factory=RuntimeHints)
    """Resource hints for distributed scheduling."""

    model_dir: Path | None = None
    """Absolute path to the model directory (for per-model layout)."""

    extra: dict = field(default_factory=dict)
    """Any additional model-specific parameters from config."""


# ── Global Config ────────────────────────────────────────────────────────────

@dataclass
class GlobalConfig:
    """Parsed global settings from ``models/models.yaml``."""

    defaults: dict[str, Any] = field(default_factory=dict)
    enabled_models: list[str] | None = None
    vad: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path) -> "GlobalConfig":
        """Load from a YAML file. Returns empty config if file doesn't exist."""
        if not path.exists():
            logger.debug("No global config at %s, using defaults.", path)
            return cls()

        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        return cls(
            defaults=raw.get("defaults", {}),
            enabled_models=raw.get("enabled_models"),
            vad=raw.get("vad", {}),
        )


# ── Model Repository ─────────────────────────────────────────────────────────

class ModelRepository:
    """
    High-level repository that combines config, the adapter registry,
    and dependency information.

    Responsibilities
    ----------------
    1. Discover and parse model configs (per-model dirs or legacy single file).
    2. On ``get(name)`` — create the adapter via :class:`ModelRegistry`,
       build an :class:`STTConfig` from the entry, and inject it via
       ``adapter.load(config)``.
    3. Expose dependency information for any registered model.
    """

    def __init__(
        self,
        entries: dict[str, ModelEntry],
        config_root: Path,
        global_config: GlobalConfig | None = None,
    ) -> None:
        self._entries = entries
        self._config_root = config_root
        self._global = global_config or GlobalConfig()

    # ── Factory: per-model directories (recommended) ─────────────────────

    @classmethod
    def from_model_dir(cls, models_dir: str | Path) -> "ModelRepository":
        """
        Auto-discover models from ``models/<name>/model.yaml``.

        Parameters
        ----------
        models_dir : str | Path
            Root ``models/`` directory.

        Returns
        -------
        ModelRepository
        """
        models_dir = Path(models_dir)

        # Load global config
        global_cfg = GlobalConfig.from_file(models_dir / "models.yaml")

        entries: dict[str, ModelEntry] = {}

        for model_subdir in sorted(models_dir.iterdir()):
            if not model_subdir.is_dir():
                continue

            model_yaml = model_subdir / "model.yaml"
            if not model_yaml.exists():
                continue

            name = model_subdir.name

            # Skip if not in enabled list (when filter is specified)
            if (
                global_cfg.enabled_models is not None
                and name not in global_cfg.enabled_models
            ):
                logger.debug("Model '%s' not in enabled_models, skipping.", name)
                continue

            entry = cls._parse_model_yaml(name, model_yaml, model_subdir)
            entries[name] = entry

        logger.info(
            "Discovered %d models from %s: %s",
            len(entries), models_dir, ", ".join(entries.keys()),
        )
        return cls(
            entries=entries,
            config_root=models_dir,
            global_config=global_cfg,
        )

    # ── Factory: legacy single config.yaml ───────────────────────────────

    @classmethod
    def from_config(cls, config_path: str | Path) -> "ModelRepository":
        """
        Build a repository from a legacy single YAML config file.

        Parameters
        ----------
        config_path : str | Path
            Path to ``config.yaml``.

        Returns
        -------
        ModelRepository
        """
        config_path = Path(config_path)
        config_root = config_path.parent

        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        models_raw: dict = raw.get("models", {})
        entries: dict[str, ModelEntry] = {}

        for name, block in models_raw.items():
            entry = cls._build_entry(name, block, model_dir=None)
            entries[name] = entry

        # Load VAD config into global
        vad_raw = raw.get("vad", {})
        global_cfg = GlobalConfig(vad=vad_raw)

        logger.info(
            "Loaded %d model entries from %s: %s",
            len(entries), config_path, ", ".join(entries.keys()),
        )
        return cls(entries=entries, config_root=config_root, global_config=global_cfg)

    # ── Public API ───────────────────────────────────────────────────────

    def get(
        self,
        name: str,
        *,
        device: str = "cuda",
        auto_load: bool = True,
    ) -> BaseSTTModel:
        """
        Create an adapter instance and inject its config.

        Parameters
        ----------
        name : str
            Model name (config key), e.g. ``"nemo-fastconformer"``.
        device : str
            PyTorch device string.
        auto_load : bool
            If ``True`` (default), call ``adapter.load(config)``
            immediately after creation.

        Returns
        -------
        BaseSTTModel
            Ready-to-use adapter instance (if ``auto_load=True``).

        Raises
        ------
        KeyError
            If *name* is not in the config or the adapter type is not
            registered.
        """
        entry = self._get_entry(name)

        # Create adapter via registry key from model.yaml
        adapter = ModelRegistry.create(entry.adapter)

        # Build STTConfig from the parsed entry.
        # Inject resolved weight paths so adapters don't need
        # a separate field — they read config.extra["weights"].
        extra = dict(entry.extra)
        root = entry.model_dir or self._config_root
        extra["weights"] = [
            str((root / w).resolve())
            for w in entry.dependencies.weights
        ]

        config = STTConfig(
            model_id=entry.model_id,
            language_code=entry.language_code,
            sample_rate=entry.sample_rate,
            device=device,
            extra=extra,
        )

        if auto_load:
            adapter.load(config)
            logger.info("Adapter for '%s' loaded on device '%s'.", name, device)

        return adapter

    def get_dependencies(self, name: str) -> ModelDependencies:
        """Return the dependency descriptor for model *name*."""
        return self._get_entry(name).dependencies

    def get_all_packages(self, name: str) -> list[str]:
        """
        Return a merged list of pip requirements for model *name*.

        Combines inline ``packages`` and lines from ``requirements_file``.
        """
        entry = self._get_entry(name)
        # For per-model layout, resolve requirements relative to model dir
        root = entry.model_dir or self._config_root
        return entry.dependencies.all_packages(config_root=root)

    def get_system_packages(self, name: str) -> list[str]:
        """Return list of system (apt) packages required by model *name*."""
        return self._get_entry(name).dependencies.system_packages

    def get_weights_paths(self, name: str) -> list[Path]:
        """Return resolved absolute paths to weight files for model *name*."""
        entry = self._get_entry(name)
        root = entry.model_dir or self._config_root
        return [
            (root / w).resolve()
            for w in entry.dependencies.weights
        ]

    def get_entry(self, name: str) -> ModelEntry:
        """Return the raw :class:`ModelEntry` for *name*."""
        return self._get_entry(name)

    def get_runtime_hints(self, name: str) -> RuntimeHints:
        """Return the :class:`RuntimeHints` for model *name*."""
        return self._get_entry(name).runtime

    @property
    def global_config(self) -> GlobalConfig:
        """Access the global configuration (defaults, VAD, etc.)."""
        return self._global

    def list_models(self) -> list[str]:
        """Return sorted list of model names from config."""
        return sorted(self._entries.keys())

    def list_entries(self) -> list[ModelEntry]:
        """Return all model entries."""
        return list(self._entries.values())

    # ── Internal ─────────────────────────────────────────────────────────

    @classmethod
    def _build_entry(
        cls,
        name: str,
        block: dict,
        model_dir: Path | None,
    ) -> ModelEntry:
        """
        Build a :class:`ModelEntry` from a raw YAML dict.

        Validates against ``MODEL_SCHEMA``, ``DEPENDENCY_SCHEMA``,
        and ``RUNTIME_SCHEMA``.
        """
        context = f"model '{name}'"

        # Validate required fields
        errors = _validate_block(block, MODEL_SCHEMA, context)
        if errors:
            raise ValueError(
                f"Invalid config for {context}:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

        # Extract model fields from schema
        model_fields = _extract_fields(block, MODEL_SCHEMA)

        # Parse nested sections
        deps_block = block.get("dependencies", {})
        dependencies = ModelDependencies.from_block(deps_block)

        runtime_block = block.get("runtime", {})
        runtime = RuntimeHints.from_block(runtime_block)

        # Anything not in schema or nested sections → extra
        extra = {k: v for k, v in block.items() if k not in _ALL_KNOWN_KEYS}

        return ModelEntry(
            name=name,
            model_id=model_fields["model_id"],
            adapter=model_fields["adapter"],
            sample_rate=model_fields["sample_rate"],
            language_code=model_fields["language_code"],
            description=model_fields["description"],
            can_stream=model_fields["can_stream"],
            latency=model_fields["latency"],
            dependencies=dependencies,
            runtime=runtime,
            model_dir=model_dir.resolve() if model_dir else None,
            extra=extra,
        )

    @classmethod
    def _parse_model_yaml(
        cls,
        name: str,
        yaml_path: Path,
        model_dir: Path,
    ) -> ModelEntry:
        """Parse a single ``model.yaml`` into a :class:`ModelEntry`."""
        with open(yaml_path, encoding="utf-8") as f:
            block = yaml.safe_load(f)

        if not block:
            raise ValueError(f"Empty model.yaml at {yaml_path}")

        entry = cls._build_entry(name, block, model_dir)
        logger.debug("Parsed model '%s' from %s", name, yaml_path)
        return entry

    def _get_entry(self, name: str) -> ModelEntry:
        if name not in self._entries:
            available = ", ".join(sorted(self._entries)) or "(none)"
            raise KeyError(
                f"Unknown model '{name}'. "
                f"Available in config: {available}"
            )
        return self._entries[name]
