"""Interactive CLI for LLM Benchmark Suite."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import click
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt

from .prompts import PROMPTS
from .providers import ModelConfig, ProviderConfig, check_health, resolve_api_key
from .tester import run_tests, save_results, TestResult
from .reporter import generate_scorecard, generate_running_scorecard, latest_metrics_by_model, _row_attrs

console = Console()

# ───────────────────── Config Loading ─────────────────────

def get_base_dir() -> Path:
    """Find the llm-benchmark directory."""
    # Check relative to this file
    d = Path(__file__).parent.parent
    if (d / "config.yaml").exists():
        return d
    return Path.cwd()


def load_config(base_dir: Path = None) -> dict:
    """Load config.yaml."""
    base_dir = base_dir or get_base_dir()
    config_path = base_dir / "config.yaml"
    if not config_path.exists():
        console.print("[red]No config.yaml found. Run from llm-benchmark/ directory.[/red]")
        sys.exit(1)
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_env(base_dir: Path = None):
    """Load .env file."""
    base_dir = base_dir or get_base_dir()
    env_path = base_dir / ".env"
    if env_path.exists():
        load_dotenv(env_path)


def parse_providers(config: dict) -> dict:
    """Parse provider configs from yaml."""
    providers = {}
    for name, pconf in config.get("providers", {}).items():
        providers[name] = ProviderConfig(
            name=name,
            base_url=pconf["base_url"],
            api_key_env=pconf.get("api_key_env"),
            api_key=pconf.get("api_key"),
        )
    return providers


def parse_models(config: dict) -> list:
    """Parse model configs from yaml. Applies family sampler profiles from
    `model_sampling` (longest name-prefix match); a per-entry `sampling:` overrides."""
    fam = config.get("model_sampling") or {}
    models = []
    for m in config.get("models", []):
        name = m["name"]
        match = ""
        for prefix in fam:                       # longest matching prefix wins
            if name.startswith(prefix) and len(prefix) > len(match):
                match = prefix
        sampling = dict(fam[match]) if match else {}
        if m.get("sampling"):                    # per-entry override
            sampling.update(m["sampling"])
        models.append(ModelConfig(
            name=m["name"],
            provider=m["provider"],
            model_id=m.get("model_id", m["name"]),
            description=m.get("description", ""),
            type=m.get("type", "cloud"),
            port=m.get("port"),
            grammar=m.get("grammar"),
            temperature=m.get("temperature"),
            sampling=sampling or None,
            thinking=m.get("thinking"),
        ))
    return models


def parse_model_matrix(config: dict) -> dict:
    """model_matrix: section — {model_name: {sd, tq, kc}} for the structured table."""
    return config.get("model_matrix") or {}


# ───────────────────── Display Helpers ─────────────────────

def _model_status(m, providers: dict) -> str:
    """Compute the status string for one model (may do a network health probe)."""
    provider = providers.get(m.provider)
    if m.type == "local":
        if provider:
            healthy = check_health(provider, m)
            return "[green]ONLINE[/green]" if healthy else "[red]OFFLINE[/red]"
        return "[red]NO PROVIDER[/red]"
    key = resolve_api_key(provider) if provider else None
    if key and key != "not-needed":
        return "[green]READY[/green]"
    return f"[yellow]NO KEY ({provider.api_key_env if provider else '?'})[/yellow]"


def show_models(models: list, providers: dict, verbose: bool = False, results_dir: str = None, model_matrix: dict = None):
    """Display available models with structured attrs + last-run metrics + status."""
    metrics = latest_metrics_by_model(results_dir) if results_dir else {}
    models_by_name = {m.name: m for m in models}

    # Probe health concurrently so one hung server doesn't stall the whole table.
    with ThreadPoolExecutor(max_workers=8) as ex:
        statuses = list(ex.map(lambda m: _model_status(m, providers), models))

    table = Table(title="Available Models", show_lines=False)
    table.add_column("#", style="dim", width=3)
    table.add_column("Name", style="cyan")
    table.add_column("SD", width=7)
    table.add_column("Think", width=5)
    table.add_column("TQ", width=3, justify="center")
    table.add_column("KC", width=5)
    table.add_column("Card", width=5)
    table.add_column("tok/s", justify="right")
    table.add_column("Wall", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Date", width=11)
    table.add_column("Status", style="bold")

    for i, (m, status) in enumerate(zip(models, statuses), 1):
        a = _row_attrs(m.name, model_matrix, models_by_name)
        m_metrics = metrics.get(m.name)
        if m_metrics:
            tps = f"{m_metrics['tok_per_sec']:.1f}"
            wall = m_metrics['wall']
            wall_str = f"{wall:.0f}s" if wall < 60 else f"{wall/60:.1f}m"
            score, mx = m_metrics['score'], m_metrics['max_score']
            ratio = score / mx if mx else 0
            if ratio >= 0.9:
                score_str = f"[green]{score}/{mx}[/green]"
            elif ratio <= 0.5:
                score_str = f"[red]{score}/{mx}[/red]"
            else:
                score_str = f"{score}/{mx}"
            date_str = m_metrics.get("date") or "-"
        else:
            tps, wall_str, score_str, date_str = "[dim]-[/dim]", "[dim]-[/dim]", "[dim]-[/dim]", "[dim]-[/dim]"

        table.add_row(str(i), m.name, a['sd'], a['think'], a['tq'], a['kc'], a['card'], tps, wall_str, score_str, date_str, status)

    console.print(table)


def show_prompts():
    """Display available test prompts."""
    table = Table(title="Test Prompts")
    table.add_column("#", style="dim", width=3)
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Preview", style="dim", max_width=60)

    for i, p in enumerate(PROMPTS, 1):
        preview = p.text[:80] + "..." if len(p.text) > 80 else p.text
        table.add_row(str(i), p.name, p.description, preview)

    console.print(table)


def show_results_table(results: dict):
    """Display test results in a formatted table."""
    if not results:
        console.print("[yellow]No results to display.[/yellow]")
        return

    prompt_names = [p.name for p in PROMPTS]
    model_names = list(results.keys())

    # Quality table
    table = Table(title="Quality Scores (0-10)")
    table.add_column("Test", style="bold")
    for m in model_names:
        table.add_column(m, justify="center")

    for pname in prompt_names:
        row = [pname]
        for mname in model_names:
            model_results = results.get(mname, [])
            score = next((r.score for r in model_results if r.prompt_name == pname), None)
            if score is None:
                row.append("-")
            elif score >= 9:
                row.append(f"[bold green]{score}[/bold green]")
            elif score <= 3:
                row.append(f"[bold red]{score}[/bold red]")
            else:
                row.append(str(score))
        table.add_row(*row)

    # Total row
    total_row = ["[bold]TOTAL[/bold]"]
    for mname in model_names:
        model_results = results.get(mname, [])
        total = sum(r.score for r in model_results)
        total_row.append(f"[bold]{total}/{len(prompt_names) * 10}[/bold]")
    table.add_row(*total_row)

    console.print(table)

    # Speed table
    speed_table = Table(title="Latency & Speed")
    speed_table.add_column("Model", style="bold")
    speed_table.add_column("Total Wall", justify="right")
    speed_table.add_column("Avg Latency", justify="right")
    speed_table.add_column("Output Tokens", justify="right")
    speed_table.add_column("Avg tok/s", justify="right", style="dim")

    for mname in model_names:
        model_results = results.get(mname, [])
        valid = [r for r in model_results if r.response.error is None and r.response.elapsed > 0]
        if valid:
            avg_tps = sum(r.response.tok_per_sec for r in valid) / len(valid)
            avg_lat = sum(r.response.elapsed for r in valid) / len(valid)
            total_wall = sum(r.response.elapsed for r in model_results)
            total_tok = sum(r.response.output_tokens for r in valid)
            wall_str = f"{total_wall:.0f}s" if total_wall < 60 else f"{total_wall/60:.1f}m"
            speed_table.add_row(mname, wall_str, f"{avg_lat:.1f}s", str(total_tok), f"{avg_tps:.1f}")
        else:
            speed_table.add_row(mname, "-", "-", "-", "[red]ERROR[/red]")

    console.print(speed_table)


# ───────────────────── CLI Commands ─────────────────────

def _register_extra_prompts(base_dir: Path) -> None:
    """Register dataset-sourced prompts (MMLU-Pro/AIME/GPQA; +HumanEval+ if exec)
    from config.yaml `extra_prompts`. Env LLMBENCH_EXTRA_PROMPTS=1/0 overrides.
    No-op if disabled (base 21-prompt suite used)."""
    try:
        config = load_config(base_dir)
    except Exception:
        return
    ep = (config or {}).get("extra_prompts") or {}
    env = os.environ.get("LLMBENCH_EXTRA_PROMPTS")
    if env == "1":
        enabled = True
    elif env == "0":
        enabled = False
    else:
        enabled = bool(ep.get("enabled"))
    if not enabled:
        return
    include_exec = bool(ep.get("exec")) or os.environ.get("LLMBENCH_EXEC_PROMPTS") == "1"
    try:
        from .prompts_datasets import register_extra
        added = register_extra(samples=ep.get("samples"), include_exec=include_exec)
        if added:
            console.print(f"[dim]  +{added} dataset prompts "
                          f"({'exec on' if include_exec else 'exec off'})[/dim]")
    except Exception as e:
        console.print(f"[yellow]  extra prompts disabled: {e}[/yellow]")


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """LLM Benchmark Suite — test local and cloud models."""
    ctx.ensure_object(dict)
    base_dir = get_base_dir()
    load_env(base_dir)
    ctx.obj["base_dir"] = base_dir

    # Register dataset prompts for commands that use prompts (config-driven).
    if ctx.invoked_subcommand in (None, "test", "prompts", "history", "results"):
        _register_extra_prompts(base_dir)

    if ctx.invoked_subcommand is None:
        # Default: show interactive menu
        interactive(base_dir)


@cli.command()
@click.pass_context
def models(ctx):
    """List available models and their status."""
    base_dir = ctx.obj.get("base_dir", get_base_dir())
    config = load_config(base_dir)
    providers = parse_providers(config)
    model_list = parse_models(config)
    show_models(model_list, providers, results_dir=str(base_dir / "results"), model_matrix=parse_model_matrix(config))


@cli.command()
@click.pass_context
def prompts(ctx):
    """List available test prompts."""
    show_prompts()


@cli.command()
@click.option("--models", "-m", "model_spec", default=None,
              help="Models to test (comma-separated numbers or 'all')")
@click.option("--prompts", "-p", "prompt_spec", default=None,
              help="Prompts to run (comma-separated names or 'all')")
@click.option("--output", "-o", default=None, help="Output directory for results")
@click.pass_context
def test(ctx, model_spec, prompt_spec, output):
    """Run quality + latency tests."""
    base_dir = ctx.obj.get("base_dir", get_base_dir())
    config = load_config(base_dir)
    providers = parse_providers(config)
    model_list = parse_models(config)
    defaults = config.get("defaults", {})

    # Resolve models
    if model_spec and model_spec != "all":
        indices = [int(x.strip()) - 1 for x in model_spec.split(",")]
        selected_models = [model_list[i] for i in indices if 0 <= i < len(model_list)]
    else:
        selected_models = model_list

    # Resolve prompts
    prompt_names = None
    if prompt_spec and prompt_spec != "all":
        prompt_names = [x.strip() for x in prompt_spec.split(",")]

    if not selected_models:
        console.print("[red]No models selected.[/red]")
        return

    console.print(Panel(
        f"Models: {', '.join(m.name for m in selected_models)}\n"
        f"Prompts: {', '.join(prompt_names or ['all'])}",
        title="Running Tests",
        border_style="cyan",
    ))

    results_dir = output or str(base_dir / "results")
    run_name = f"quality_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    results = run_tests(
        models=selected_models,
        providers=providers,
        prompt_names=prompt_names,
        max_tokens=defaults.get("max_tokens", 4096),
        temperature=defaults.get("temperature", 0.3),
        timeout=defaults.get("timeout", 300),
        base_dir=str(base_dir),
        results_dir=results_dir,
        run_name=run_name,
    )

    if not results:
        console.print("[red]No results collected.[/red]")
        return

    # Display results
    show_results_table(results)

    # run_tests already saved incrementally (cancel-safe); final save is idempotent.
    run_dir = save_results(results, results_dir, run_name)

    # Generate scorecard
    model_descs = {m.name: m.description for m in selected_models}
    model_provs = {m.name: m.provider for m in selected_models}
    _mx = parse_model_matrix(config)
    _mbn = {m.name: m for m in selected_models}
    scorecard = generate_scorecard(results, model_descs, model_provs, str(base_dir), _mx, _mbn)
    scorecard = scorecard.replace("$DATE", datetime.now().strftime("%Y-%m-%d"))

    scorecard_path = run_dir / "scorecard.md"
    with open(scorecard_path, "w") as f:
        f.write(scorecard)

    console.print(f"\n[green]Results saved to: {run_dir}[/green]")
    console.print(f"[green]Scorecard: {scorecard_path}[/green]")


@cli.command()
@click.argument("path", required=False)
@click.pass_context
def results(ctx, path):
    """View results from a previous run."""
    base_dir = ctx.obj.get("base_dir", get_base_dir())
    results_dir = base_dir / "results"

    if path:
        scorecard = Path(path) / "scorecard.md"
    else:
        # Find latest
        quality_dirs = sorted(results_dir.glob("quality_*"))
        if not quality_dirs:
            console.print("[yellow]No results found.[/yellow]")
            return
        scorecard = quality_dirs[-1] / "scorecard.md"

    if not scorecard.exists():
        console.print(f"[red]No scorecard at: {scorecard}[/red]")
        return

    # Read and display (strip markdown formatting for console)
    content = scorecard.read_text()
    # Show as plain text in console, or use rich markdown
    console.print(Panel(content, title=str(scorecard.parent.name), border_style="green"))


@cli.command()
@click.pass_context
def history(ctx):
    """Show running scorecard across all results to date."""
    base_dir = ctx.obj.get("base_dir", get_base_dir())
    results_dir = str(base_dir / "results")
    try:
        _cfg = load_config(base_dir)
        _mx = parse_model_matrix(_cfg)
        _mbn = {m.name: m for m in parse_models(_cfg)}
    except Exception:
        _mx, _mbn = None, None
    scorecard = generate_running_scorecard(results_dir, _mx, _mbn)
    console.print(Panel(scorecard, title="All-Time Scorecard", border_style="magenta"))


# ───────────────────── Interactive Mode ─────────────────────

def interactive(base_dir: Path):
    """Interactive menu-driven mode."""
    config = load_config(base_dir)
    providers = parse_providers(config)
    model_list = parse_models(config)

    console.print(Panel(
        "[bold cyan]LLM Benchmark Suite[/bold cyan]\n"
        f"Config: {base_dir / 'config.yaml'}",
        border_style="cyan",
    ))

    while True:
        console.print("\n[bold]Commands:[/bold]")
        console.print("  [cyan]models[/cyan]   — list models & status")
        console.print("  [cyan]prompts[/cyan]   — list test prompts")
        console.print("  [cyan]test[/cyan]      — run tests (interactive selection)")
        console.print("  [cyan]results[/cyan]   — view last scorecard")
        console.print("  [cyan]history[/cyan]   — running scorecard (all results to date)")
        console.print("  [cyan]quit[/cyan]      — exit")
        console.print()

        cmd = Prompt.ask("[bold]>", default="test")

        if cmd in ("quit", "q", "exit"):
            break
        elif cmd == "models":
            show_models(model_list, providers, results_dir=str(base_dir / "results"), model_matrix=parse_model_matrix(config))
        elif cmd == "prompts":
            show_prompts()
        elif cmd == "results":
            results_dir = base_dir / "results"
            quality_dirs = sorted(results_dir.glob("quality_*"))
            if not quality_dirs:
                console.print("[yellow]No results found. Run tests first.[/yellow]")
            else:
                scorecard = quality_dirs[-1] / "scorecard.md"
                if scorecard.exists():
                    content = scorecard.read_text()
                    console.print(Panel(content, title=str(scorecard.parent.name), border_style="green"))
                else:
                    console.print(f"[yellow]No scorecard in latest run.[/yellow]")
        elif cmd == "history":
            _mx = parse_model_matrix(config)
            _mbn = {m.name: m for m in model_list}
            scorecard = generate_running_scorecard(str(base_dir / "results"), _mx, _mbn)
            console.print(Panel(scorecard, title="All-Time Scorecard", border_style="magenta"))
        elif cmd == "test":
            show_models(model_list, providers, results_dir=str(base_dir / "results"), model_matrix=parse_model_matrix(config))
            console.print()
            model_input = Prompt.ask(
                "[bold]Select models[/bold] (numbers, comma-separated, or 'all')",
                default="1",
            )

            # Allow bailing out with a top-level command
            COMMANDS = {"models", "prompts", "results", "history", "quit", "q", "exit"}
            if model_input.strip().lower() in COMMANDS:
                # Fall through to next loop iteration — the command will be lost,
                # so just print a hint and restart
                console.print("[dim]Tip: type commands at the main > prompt, not during test selection.[/dim]")
                continue

            if model_input == "all":
                selected = model_list
            else:
                try:
                    indices = [int(x.strip()) - 1 for x in model_input.split(",")]
                    selected = [model_list[i] for i in indices if 0 <= i < len(model_list)]
                except (ValueError, IndexError):
                    console.print("[red]Invalid selection.[/red]")
                    continue

            if not selected:
                console.print("[red]No models selected.[/red]")
                continue

            # Filter to available models
            available = []
            from .tester import PORT_TO_SERVE_TARGET
            managed_ports = set(PORT_TO_SERVE_TARGET.keys())
            for m in selected:
                provider = providers.get(m.provider)
                if m.type == "local":
                    if m.port in managed_ports:
                        available.append(m)
                    elif check_health(provider, m):
                        available.append(m)
                    else:
                        console.print(f"[yellow]Skipping {m.name}: server offline[/yellow]")
                else:
                    key = resolve_api_key(provider) if provider else None
                    if key and key != "not-needed":
                        available.append(m)
                    else:
                        console.print(f"[yellow]Skipping {m.name}: no API key[/yellow]")

            if not available:
                console.print("[red]No available models. Check servers and API keys.[/red]")
                continue

            show_prompts()
            prompt_input = Prompt.ask(
                "[bold]Select prompts[/bold] (numbers, comma-separated, or 'all')",
                default="all",
            )

            if prompt_input == "all":
                prompt_names = None
            else:
                try:
                    indices = [int(x.strip()) - 1 for x in prompt_input.split(",")]
                    prompt_names = [PROMPTS[i].name for i in indices if 0 <= i < len(PROMPTS)]
                except (ValueError, IndexError):
                    console.print("[red]Invalid selection.[/red]")
                    continue

            defaults = config.get("defaults", {})
            console.print(Panel(
                f"Models: {', '.join(m.name for m in available)}\n"
                f"Prompts: {', '.join(prompt_names or [p.name for p in PROMPTS])}",
                title="Running Tests",
                border_style="cyan",
            ))

            _results_dir = str(base_dir / "results")
            _run_name = f"quality_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            test_results = run_tests(
                models=available,
                providers=providers,
                prompt_names=prompt_names,
                max_tokens=defaults.get("max_tokens", 4096),
                temperature=defaults.get("temperature", 0.3),
                timeout=defaults.get("timeout", 300),
                base_dir=str(base_dir),
                results_dir=_results_dir,
                run_name=_run_name,
            )

            if test_results:
                show_results_table(test_results)

                run_dir = save_results(test_results, _results_dir, _run_name)
                model_descs = {m.name: m.description for m in available}
                model_provs = {m.name: m.provider for m in available}
                _mx = parse_model_matrix(config)
                _mbn = {m.name: m for m in available}
                scorecard = generate_scorecard(test_results, model_descs, model_provs, str(base_dir), _mx, _mbn)
                scorecard = scorecard.replace("$DATE", datetime.now().strftime("%Y-%m-%d"))
                scorecard_path = run_dir / "scorecard.md"
                with open(scorecard_path, "w") as f:
                    f.write(scorecard)

                console.print(f"\n[green]Scorecard: {scorecard_path}[/green]")
        else:
            console.print(f"[red]Unknown command: {cmd}[/red]")
