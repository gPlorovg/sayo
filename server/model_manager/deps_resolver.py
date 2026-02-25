#!/usr/bin/env python3
"""
Dependency Resolver CLI — resolves and outputs model dependencies.

Used by entrypoint.sh to query pip packages, system packages, and weight
paths for a given model without embedding Python code into shell scripts.

Usage::

    # Show pip packages (one per line, for piping into pip install)
    python -m server.model_manager.deps_resolver --model mock --pip

    # Show system packages (for apt-get install)
    python -m server.model_manager.deps_resolver --model mock --system

    # Show weight file paths
    python -m server.model_manager.deps_resolver --model mock --weights

    # Show full model info (human-readable)
    python -m server.model_manager.deps_resolver --model mock --info

    # List all discovered models
    python -m server.model_manager.deps_resolver --list

    # Validate all model configs
    python -m server.model_manager.deps_resolver --validate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from server.model_manager.registry import ModelRepository


def _build_repo(models_dir: str) -> ModelRepository:
    """Build ModelRepository from either per-model dir or legacy config."""
    path = Path(models_dir)

    if path.is_dir():
        return ModelRepository.from_model_dir(path)
    elif path.is_file() and path.suffix in (".yaml", ".yml"):
        return ModelRepository.from_config(path)
    else:
        print(f"ERROR: '{models_dir}' is neither a directory nor a YAML file.", file=sys.stderr)
        sys.exit(1)


def cmd_pip(repo: ModelRepository, model: str) -> None:
    """Print pip packages, one per line."""
    packages = repo.get_all_packages(model)
    for pkg in packages:
        print(pkg)


def cmd_system(repo: ModelRepository, model: str) -> None:
    """Print system packages, one per line."""
    packages = repo.get_system_packages(model)
    for pkg in packages:
        print(pkg)


def cmd_weights(repo: ModelRepository, model: str) -> None:
    """Print weight file paths, one per line."""
    paths = repo.get_weights_paths(model)
    for p in paths:
        print(p)


def cmd_info(repo: ModelRepository, model: str) -> None:
    """Print human-readable model info."""
    entry = repo.get_entry(model)
    deps = repo.get_dependencies(model)

    print(f"Model:        {entry.name}")
    print(f"ID:           {entry.model_id}")
    print(f"Description:  {entry.description}")
    print(f"Language:     {entry.language_code}")
    print(f"Sample Rate:  {entry.sample_rate}")
    print(f"Can Stream:   {entry.can_stream}")
    print(f"Latency:      {entry.latency}s")

    if entry.model_dir:
        print(f"Model Dir:    {entry.model_dir}")

    print(f"\nRuntime Hints:")
    print(f"  Min VRAM:    {entry.runtime.min_vram_gb} GB")
    print(f"  Max Batch:   {entry.runtime.max_batch_size}")
    print(f"  Quantization: {entry.runtime.quantization or 'none'}")

    pip_pkgs = repo.get_all_packages(model)
    print(f"\nPip Packages ({len(pip_pkgs)}):")
    for p in pip_pkgs:
        print(f"  - {p}")

    sys_pkgs = deps.system_packages
    print(f"\nSystem Packages ({len(sys_pkgs)}):")
    for p in sys_pkgs:
        print(f"  - {p}")

    weight_paths = repo.get_weights_paths(model)
    print(f"\nWeight Files ({len(weight_paths)}):")
    for w in weight_paths:
        exists_marker = "✓" if w.exists() else "✗ MISSING"
        print(f"  [{exists_marker}] {w}")


def cmd_list(repo: ModelRepository) -> None:
    """Print all discovered model names."""
    for name in repo.list_models():
        print(name)


def cmd_validate(repo: ModelRepository) -> None:
    """Validate all model configs and print report."""
    entries = repo.list_entries()
    errors = []

    for entry in entries:
        prefix = f"[{entry.name}]"

        if not entry.model_id:
            errors.append(f"{prefix} Missing 'id'")

        # Check requirements file exists
        if entry.dependencies.requirements_file:
            root = entry.model_dir or Path.cwd()
            req_path = root / entry.dependencies.requirements_file
            if not req_path.exists():
                errors.append(f"{prefix} Requirements file not found: {req_path}")

        # Check weight files exist
        root = entry.model_dir or Path.cwd()
        for w in entry.dependencies.weights:
            weight_path = (root / w).resolve()
            if not weight_path.exists():
                errors.append(f"{prefix} Weight file not found: {weight_path}")

    print(f"Validated {len(entries)} models.")

    if errors:
        print(f"\n{len(errors)} issue(s) found:")
        for e in errors:
            print(f"  ⚠ {e}")
        sys.exit(1)
    else:
        print("All configs valid. ✓")


def cmd_json(repo: ModelRepository, model: str) -> None:
    """Print full model info as JSON (for programmatic use)."""
    entry = repo.get_entry(model)
    root = entry.model_dir or repo._config_root

    data = {
        "name": entry.name,
        "id": entry.model_id,
        "description": entry.description,
        "language_code": entry.language_code,
        "sample_rate": entry.sample_rate,
        "can_stream": entry.can_stream,
        "latency": entry.latency,
        "dependencies": {
            "pip_packages": repo.get_all_packages(model),
            "system_packages": entry.dependencies.system_packages,
            "weights": [str(p) for p in repo.get_weights_paths(model)],
        },
        "runtime": {
            "min_vram_gb": entry.runtime.min_vram_gb,
            "max_batch_size": entry.runtime.max_batch_size,
            "quantization": entry.runtime.quantization,
        },
    }
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve and inspect model dependencies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--models-dir",
        default="/app/models",
        help="Path to models/ directory or legacy config.yaml (default: /app/models)",
    )
    parser.add_argument(
        "--model", "-m",
        help="Model name to query.",
    )

    # Action flags (mutually exclusive)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--pip", action="store_true", help="Print pip packages")
    actions.add_argument("--system", action="store_true", help="Print system packages")
    actions.add_argument("--weights", action="store_true", help="Print weight file paths")
    actions.add_argument("--info", action="store_true", help="Print human-readable model info")
    actions.add_argument("--json", action="store_true", help="Print model info as JSON")
    actions.add_argument("--list", action="store_true", help="List all discovered models")
    actions.add_argument("--validate", action="store_true", help="Validate all model configs")

    args = parser.parse_args()

    repo = _build_repo(args.models_dir)

    # Actions that don't require --model
    if args.list:
        cmd_list(repo)
        return
    if args.validate:
        cmd_validate(repo)
        return

    # All other actions require --model
    if not args.model:
        parser.error("--model is required for this action.")

    if args.model not in repo.list_models():
        print(
            f"ERROR: Unknown model '{args.model}'. "
            f"Available: {', '.join(repo.list_models())}",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.pip:
        cmd_pip(repo, args.model)
    elif args.system:
        cmd_system(repo, args.model)
    elif args.weights:
        cmd_weights(repo, args.model)
    elif args.info:
        cmd_info(repo, args.model)
    elif args.json:
        cmd_json(repo, args.model)


if __name__ == "__main__":
    main()
