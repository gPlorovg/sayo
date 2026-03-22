#!/usr/bin/env python3
"""
Scaffold generator for new STT models.

Creates:
  - models/<name>/model.yaml      (config from template)
  - server/model_manager/adapters/<adapter>.py  (adapter skeleton)

Usage:
    # Interactive wizard (recommended):
    python -m server.model_manager.scaffold

    # Non-interactive:
    python -m server.model_manager.scaffold --name whisper-large --adapter whisper
"""

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree
from rich.prompt import Prompt, Confirm
from rich.rule import Rule
from rich import box

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
ADAPTERS_DIR = PROJECT_ROOT / "server" / "model_manager" / "adapters"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

console = Console()

# ── Templates ────────────────────────────────────────────────────────────────

def _load_template(name: str) -> str:
    """Load a template file from the templates/ directory."""
    path = TEMPLATES_DIR / name
    if not path.exists():
        console.print(f"[bold red]Template not found:[/bold red] {path}")
        sys.exit(1)
    return path.read_text(encoding="utf-8")


# ── Adapter discovery ────────────────────────────────────────────────────────

def _discover_existing_adapters() -> list[str]:
    """Scan adapters/ for existing adapter keys (filenames without .py)."""
    adapters = []
    if ADAPTERS_DIR.exists():
        for f in sorted(ADAPTERS_DIR.iterdir()):
            if f.suffix == ".py" and f.stem not in ("__init__",):
                adapters.append(f.stem)
    return adapters


def _discover_existing_models() -> list[str]:
    """Scan models/ for existing model directories."""
    models = []
    if MODELS_DIR.exists():
        for d in sorted(MODELS_DIR.iterdir()):
            if d.is_dir() and (d / "model.yaml").exists():
                models.append(d.name)
    return models


# ── Helpers ──────────────────────────────────────────────────────────────────

LANGUAGE_CHOICES = {
    "ru": "Русский",
    "en": "English",
}


def _to_class_name(adapter: str) -> str:
    """whisper_large → WhisperLargeAdapter"""
    parts = adapter.replace("-", "_").split("_")
    return "".join(p.capitalize() for p in parts) + "Adapter"


def _relative(path: Path) -> str:
    """Show path relative to project root for readability."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# ── Interactive wizard ───────────────────────────────────────────────────────

def _interactive_wizard() -> dict:
    """Guide the user through model setup with rich prompts."""
    console.print()
    console.print(
        Panel(
            "[bold]New STT Model Wizard[/bold]\n"
            "[dim]Answer a few questions to scaffold a new model.[/dim]",
            border_style="bright_cyan",
            padding=(1, 2),
        )
    )
    console.print()

    # ── Show existing models/adapters for context ────────────────────
    existing_models = _discover_existing_models()
    existing_adapters = _discover_existing_adapters()

    if existing_models:
        table = Table(
            title="[dim]Existing models[/dim]",
            box=box.SIMPLE,
            show_edge=False,
            title_style="dim",
            header_style="dim bold",
            padding=(0, 1),
        )
        table.add_column("Model", style="cyan")
        table.add_column("Dir", style="dim")
        for m in existing_models:
            table.add_row(m, f"models/{m}/")
        console.print(table)
        console.print()

    # ── Model name ───────────────────────────────────────────────────
    model_name = Prompt.ask(
        "[bold cyan]Model name[/bold cyan] [dim](directory name, e.g. whisper-large)[/dim]",
    ).strip()

    if not model_name:
        console.print("[bold red]Model name is required.[/bold red]")
        sys.exit(1)

    if model_name in existing_models:
        console.print(
            f"[yellow]⚠  Model [bold]{model_name}[/bold] already exists. "
            f"Files that exist will be skipped.[/yellow]"
        )

    # ── Adapter key ──────────────────────────────────────────────────
    default_adapter = model_name.replace("-", "_").split("_")[0]

    if existing_adapters:
        console.print()
        adapter_list = ", ".join(
            f"[cyan]{a}[/cyan]" for a in existing_adapters
        )
        console.print(f"  [dim]Existing adapters:[/dim] {adapter_list}")

    # Set up tab-completion for adapters if readline is available (Linux/Mac/WSL)
    try:
        import readline
        def completer(text, state):
            options = [x for x in existing_adapters if x.startswith(text)]
            return options[state] if state < len(options) else None

        readline.set_completer(completer)
        if "libedit" in getattr(readline, "__doc__", ""): 
            readline.parse_and_bind("bind ^I rl_complete") # macOS
        else:
            readline.parse_and_bind("tab: complete") # Linux/WSL
    except ImportError:
        pass

    adapter_key = Prompt.ask(
        "\n[bold cyan]Adapter key[/bold cyan] [dim](registry key, e.g. whisper, press Tab to autocomplete)[/dim]",
        default=default_adapter,
    ).strip()

    # Disable completion so it doesn't affect subsequent prompts
    try:
        import readline
        readline.set_completer(None)
    except ImportError:
        pass

    reuse_adapter = adapter_key in existing_adapters
    if reuse_adapter:
        console.print(
            f"  [green]✓[/green] Reusing existing adapter "
            f"[bold]{adapter_key}[/bold].py"
        )

    # ── Model ID ─────────────────────────────────────────────────────
    model_id = Prompt.ask(
        "[bold cyan]Model ID[/bold cyan] [dim](framework identifier)[/dim]",
        default=model_name,
    ).strip()

    # ── Description ──────────────────────────────────────────────────
    description = Prompt.ask(
        "[bold cyan]Description[/bold cyan]",
        default="TODO: describe your model",
    ).strip()

    # ── Language ─────────────────────────────────────────────────────
    console.print()
    lang_table = Table(
        box=box.SIMPLE, show_edge=False, show_header=False, padding=(0, 2),
    )
    lang_table.add_column("Code", style="bold cyan")
    lang_table.add_column("Language", style="dim")
    for code, name in LANGUAGE_CHOICES.items():
        lang_table.add_row(code, name)
    console.print(lang_table)

    language = Prompt.ask(
        "[bold cyan]Language code[/bold cyan]",
        default="ru",
        choices=list(LANGUAGE_CHOICES.keys()),
    ).strip()

    # ── Sample rate ──────────────────────────────────────────────────
    sample_rate = Prompt.ask(
        "[bold cyan]Sample rate[/bold cyan] [dim](Hz)[/dim]",
        default="16000",
    ).strip()

    # ── Streaming ────────────────────────────────────────────────────
    can_stream = Confirm.ask(
        "[bold cyan]Supports streaming?[/bold cyan]",
        default=False,
    )

    # ── Confirmation ─────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold]Review", style="bright_cyan"))
    console.print()

    summary = Table(box=box.ROUNDED, border_style="bright_cyan", padding=(0, 1))
    summary.add_column("Parameter", style="bold")
    summary.add_column("Value", style="cyan")
    summary.add_row("Model name", model_name)
    summary.add_row("Adapter key", adapter_key + (" [dim](existing)[/dim]" if reuse_adapter else " [dim](new)[/dim]"))
    summary.add_row("Model ID", model_id)
    summary.add_row("Description", description)
    summary.add_row("Language", f"{language} ({LANGUAGE_CHOICES.get(language, '?')})")
    summary.add_row("Sample rate", f"{sample_rate} Hz")
    summary.add_row("Streaming", "Yes" if can_stream else "No")
    summary.add_row("Class name", _to_class_name(adapter_key))
    console.print(summary)
    console.print()

    if not Confirm.ask("[bold]Proceed?[/bold]", default=True):
        console.print("[dim]Aborted.[/dim]")
        sys.exit(0)

    return {
        "model_name": model_name,
        "adapter_key": adapter_key,
        "model_id": model_id,
        "description": description,
        "language": language,
        "sample_rate": sample_rate,
        "can_stream": str(can_stream).lower(),
        "reuse_adapter": reuse_adapter,
    }


# ── Core scaffold logic ─────────────────────────────────────────────────────

def _scaffold(
    model_name: str,
    adapter_key: str,
    model_id: str,
    description: str = "TODO: describe your model",
    language: str = "en",
    sample_rate: str = "16000",
    can_stream: str = "false",
    skip_adapter: bool = False,
) -> dict:
    """
    Create scaffold files. Returns a dict describing what was created/skipped.
    """
    class_name = _to_class_name(adapter_key)
    model_dir = MODELS_DIR / model_name
    adapter_file = ADAPTERS_DIR / f"{adapter_key}.py"
    yaml_path = model_dir / "model.yaml"

    result = {
        "model_dir": model_dir,
        "yaml_path": yaml_path,
        "adapter_file": adapter_file,
        "class_name": class_name,
        "model_dir_created": False,
        "yaml_created": False,
        "yaml_content": "",
        "adapter_created": False,
        "adapter_content": "",
    }

    # ── Create model directory ───────────────────────────────────────
    if not model_dir.exists():
        model_dir.mkdir(parents=True)
        (model_dir / "weights").mkdir()
        result["model_dir_created"] = True

    # ── Write model.yaml ─────────────────────────────────────────────
    if not yaml_path.exists():
        template = _load_template("model.yaml.tpl")
        yaml_content = template.format(
            name=model_name,
            adapter=adapter_key,
            model_id=model_id,
            description=description,
            language=language,
            sample_rate=sample_rate,
            can_stream=can_stream,
        )
        yaml_path.write_text(yaml_content)
        result["yaml_created"] = True
        result["yaml_content"] = yaml_content

    # ── Write adapter ────────────────────────────────────────────────
    if not skip_adapter and not adapter_file.exists():
        template = _load_template("adapter.py.tpl")
        adapter_content = template.format(
            adapter=adapter_key,
            class_name=class_name,
        )
        adapter_file.write_text(adapter_content)
        result["adapter_created"] = True
        result["adapter_content"] = adapter_content

    return result


# ── Rich output ──────────────────────────────────────────────────────────────

def _print_result(result: dict, model_name: str) -> None:
    """Pretty-print the scaffold results."""
    console.print()

    # ── File tree ────────────────────────────────────────────────────
    tree = Tree(
        f"[bold bright_cyan]📁 {_relative(PROJECT_ROOT)}[/bold bright_cyan]",
        guide_style="dim",
    )

    models_branch = tree.add("[bold]models/[/bold]")
    model_branch = models_branch.add(f"[bold cyan]{model_name}/[/bold cyan]")

    if result["model_dir_created"]:
        model_branch.add("[green]✓[/green] [bold]model.yaml[/bold]  [dim]— config[/dim]")
        model_branch.add("[green]✓[/green] [dim]weights/[/dim]  [dim]— place model weights here[/dim]")
    else:
        if result["yaml_created"]:
            model_branch.add("[green]✓[/green] [bold]model.yaml[/bold]  [dim]— config (created)[/dim]")
        else:
            model_branch.add("[yellow]⚠[/yellow] [bold]model.yaml[/bold]  [dim]— already exists[/dim]")
        model_branch.add("[dim]weights/[/dim]")

    server_branch = tree.add("[bold]server/model_manager/adapters/[/bold]")
    adapter_name = result["adapter_file"].name
    if result["adapter_created"]:
        server_branch.add(
            f"[green]✓[/green] [bold]{adapter_name}[/bold]  "
            f"[dim]— {result['class_name']}[/dim]"
        )
    else:
        server_branch.add(
            f"[yellow]⚠[/yellow] [bold]{adapter_name}[/bold]  "
            f"[dim]— already exists (reusing)[/dim]"
        )

    console.print(Panel(tree, title="[bold]Created files", border_style="green", padding=(1, 2)))

    # ── Preview generated YAML ───────────────────────────────────────
    if result["yaml_created"] and result["yaml_content"]:
        console.print()
        syntax = Syntax(
            result["yaml_content"].strip(),
            "yaml",
            theme="monokai",
            line_numbers=True,
            word_wrap=True,
        )
        console.print(
            Panel(
                syntax,
                title=f"[bold]models/{model_name}/model.yaml",
                border_style="bright_cyan",
                padding=(1, 1),
            )
        )

    # ── Preview generated adapter (first 35 lines) ───────────────────
    if result["adapter_created"] and result["adapter_content"]:
        console.print()
        preview_lines = result["adapter_content"].strip().split("\n")
        if len(preview_lines) > 35:
            preview_text = "\n".join(preview_lines[:35]) + f"\n\n# ... ({len(preview_lines) - 35} more lines)"
        else:
            preview_text = "\n".join(preview_lines)
        syntax = Syntax(
            preview_text,
            "python",
            theme="monokai",
            line_numbers=True,
            word_wrap=True,
        )
        console.print(
            Panel(
                syntax,
                title=f"[bold]adapters/{result['adapter_file'].name}",
                border_style="bright_cyan",
                padding=(1, 1),
            )
        )

    # ── Next steps ───────────────────────────────────────────────────
    console.print()

    yaml_rel = _relative(result["yaml_path"])
    adapter_rel = _relative(result["adapter_file"])
    weights_rel = _relative(result["model_dir"] / "weights")

    steps = Text()
    steps.append("  1. ", style="bold cyan")
    steps.append(f"Edit {yaml_rel}\n", style="bold")
    steps.append("     Set dependencies, language_code, sample_rate\n\n", style="dim")

    steps.append("  2. ", style="bold cyan")
    steps.append(f"Edit {adapter_rel}\n", style="bold")
    steps.append("     Implement load(), transcribe(), unload()\n\n", style="dim")

    steps.append("  3. ", style="bold cyan")
    steps.append(f"Place weights in {weights_rel}/\n\n", style="bold")

    steps.append("  4. ", style="bold cyan")
    steps.append(f"make build-model MODEL={model_name}\n", style="bold white")
    steps.append("     Build Docker image with model dependencies\n\n", style="dim")

    steps.append("  5. ", style="bold cyan")
    steps.append(f"make run MODEL={model_name}\n", style="bold white")
    steps.append("     Start gRPC server with the model", style="dim")

    console.print(
        Panel(
            steps,
            title="[bold]Next steps",
            border_style="bright_yellow",
            padding=(1, 2),
        )
    )
    console.print()


# ── CLI entrypoint ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Scaffold a new STT model",
        epilog="Run without arguments for interactive wizard mode.",
    )
    parser.add_argument("--name", default=None,
                        help="Model directory name (e.g. whisper-large)")
    parser.add_argument("--adapter", default=None,
                        help="Adapter registry key (e.g. whisper)")
    parser.add_argument("--id", default=None,
                        help="Model ID for the framework (defaults to --name)")
    args = parser.parse_args()

    # ── Interactive mode ─────────────────────────────────────────────
    if args.name is None:
        params = _interactive_wizard()

        result = _scaffold(
            model_name=params["model_name"],
            adapter_key=params["adapter_key"],
            model_id=params["model_id"],
            description=params["description"],
            language=params["language"],
            sample_rate=params["sample_rate"],
            can_stream=params["can_stream"],
            skip_adapter=params["reuse_adapter"],
        )

        _print_result(result, params["model_name"])

    # ── Non-interactive mode ─────────────────────────────────────────
    else:
        if not args.adapter:
            args.adapter = args.name

        result = _scaffold(
            model_name=args.name,
            adapter_key=args.adapter,
            model_id=args.id or args.name,
        )

        _print_result(result, args.name)


if __name__ == "__main__":
    main()
