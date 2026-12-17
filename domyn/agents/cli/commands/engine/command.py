"""``domyn engine`` — the local Domyn Edge server, without an agent.

The same code ``domyn run`` uses for a ``type: local`` provider (``LocalEngine``), as
commands: install what it needs, start it, see it, stop it, delete it. The server is
shared by every session and project on the machine and stays up when a session ends, so
``stop`` is how its memory is given back (it also unloads the model by itself after
15 minutes idle).
"""

import typer
from rich.console import Console

from domyn.agents.interfaces.cli import Theme
from domyn.agents.interfaces.cli.local_engine import (
    ALLOW_DOWNLOAD_ENV,
    ALLOW_DOWNLOAD_HELP,
    _Downloads,
    _pending_or_none,
    running_hint,
)
from domyn.agents.interfaces.cli.prompt import interactive_terminal, read_line
from domyn.agents.llm.engines import (
    DoesNotFitError,
    DownloadNotAllowedError,
    LocalEngine,
    LocalEngineError,
    human,
)

console = Console()
engine_app = typer.Typer(
    name="engine",
    help="Install, start, inspect, stop and remove the local Domyn Edge server",
    no_args_is_help=True,
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)

QuantOption = typer.Option(
    None,
    "--quant",
    help="Which file of the model to use (default: the best one that fits this machine)",
)
ContextOption = typer.Option(
    None,
    "--context",
    help="The context window, in tokens (default: the largest that fits this machine)",
)


def _fail(theme: Theme, error: Exception) -> typer.Exit:
    console.print(f"  {error}", style=theme.style("error"), highlight=False, markup=False)
    return typer.Exit(1)


def _notice(theme: Theme, style: str = "meta"):  # type: ignore[no-untyped-def]
    def say(message: str) -> None:
        console.print(f"  {message}", style=theme.style(style), highlight=False, markup=False)

    return say


@engine_app.command("install")
def install_command(quant: str | None = QuantOption) -> None:
    """Download llama.cpp and the model that fit this machine. Starts nothing."""
    theme = Theme.build(allow_animation=False)
    engine = LocalEngine()
    try:
        if quant is None:
            quant = engine.check_fits().file.quant
        with _Downloads(console) as downloads:
            file = engine.install(on_notice=_notice(theme), on_progress=downloads, quant=quant)
    except LocalEngineError as exc:
        raise _fail(theme, exc) from exc
    console.print(
        f"  Domyn Edge ({file.quant}) is installed in {engine.models_dir}. "
        "`domyn engine start` runs it; `domyn run` does too.",
        style=theme.style("meta"),
        highlight=False,
        markup=False,
    )


@engine_app.command("start")
def start_command(
    allow_download: bool = typer.Option(
        False, "--allow-local-download", envvar=ALLOW_DOWNLOAD_ENV, help=ALLOW_DOWNLOAD_HELP
    ),
    quant: str | None = QuantOption,
    context: int | None = ContextOption,
) -> None:
    """Start the server (or find it running) and leave it up."""
    theme = Theme.build(allow_animation=False)
    engine = LocalEngine()
    try:
        if quant is None or context is None:
            # What was not given is the recommendation for this machine.
            try:
                plan = engine.check_fits(quant)
            except DoesNotFitError as exc:
                raise DoesNotFitError(
                    f"{exc} Pass --quant and --context to run one anyway."
                ) from exc
            quant = quant or plan.file.quant
            context = context or plan.context
        if not allow_download and interactive_terminal():
            pending = _pending_or_none(engine, quant)
            if pending:
                names = " and ".join(f"{item.what} ({human(item.size)})" for item in pending)
                answer = read_line(console, f"  Download {names} now? [Y/n]: ").strip().lower()
                if answer not in ("", "y", "yes"):
                    raise DownloadNotAllowedError("Domyn Edge was not downloaded.")
                allow_download = True
        with _Downloads(console) as downloads:
            running = engine.ensure_running(
                quant=quant,
                context=context,
                allow_download=allow_download,
                on_notice=_notice(theme),
                on_warning=_notice(theme, "warning"),
                on_progress=downloads,
            )
    except LocalEngineError as exc:
        raise _fail(theme, exc) from exc
    verb = "started" if running.started_here else "was already running"
    console.print(
        f"  Domyn Edge {verb} on port {running.port} ({running.quant}, "
        f"{running.context // 1024}k context).",
        style=theme.style("meta"),
        highlight=False,
        markup=False,
    )


@engine_app.command("stop")
def stop_command() -> None:
    """Stop the server, which frees its memory."""
    theme = Theme.build(allow_animation=False)
    try:
        stopped = LocalEngine().stop()
    except LocalEngineError as exc:
        raise _fail(theme, exc) from exc
    console.print(
        "  Domyn Edge stopped." if stopped else "  Domyn Edge was not running.",
        style=theme.style("meta"),
        highlight=False,
    )


@engine_app.command("status")
def status_command() -> None:
    """Show whether the server runs, and what is installed."""
    theme = Theme.build(allow_animation=False)
    engine = LocalEngine()
    status = engine.status()
    lines = []
    if status.running and status.state is not None:
        state = status.state
        asleep = ", model unloaded (idle)" if status.sleeping else ""
        lines.append(
            f"running: yes, port {state.port}, pid {state.pid}, {state.quant}, "
            f"{state.context // 1024}k context, llama.cpp b{state.build} ({state.variant})"
            f"{asleep}"
        )
        lines.append(running_hint(engine))
    else:
        lines.append("running: no")
    lines.append(
        f"llama.cpp installed: {', '.join(status.engines) or 'none'} ({status.engines_dir})"
    )
    lines.append(f"model files: {', '.join(status.models) or 'none'} ({status.models_dir})")
    lines.append(f"log: {status.log}")
    for line in lines:
        console.print(f"  {line}", style=theme.style("meta"), highlight=False, markup=False)


@engine_app.command("remove")
def remove_command(
    keep_model: bool = typer.Option(
        False, "--keep-model", help="Keep the downloaded model (about 4 GB), remove the rest"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask first"),
) -> None:
    """Stop the server and delete what `domyn engine install` downloaded."""
    theme = Theme.build(allow_animation=False)
    engine = LocalEngine()
    if not yes:
        if not interactive_terminal():
            console.print(
                "  Nothing was removed: pass --yes to remove without asking.",
                style=theme.style("error"),
                highlight=False,
            )
            raise typer.Exit(1)
        what = "llama.cpp" if keep_model else "llama.cpp and the model"
        answer = read_line(console, f"  Stop Domyn Edge and delete {what}? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            raise typer.Exit(1)
    try:
        removed = engine.remove(keep_model=keep_model)
    except LocalEngineError as exc:
        raise _fail(theme, exc) from exc
    for path in removed:
        console.print(f"  removed {path}", style=theme.style("meta"), highlight=False, markup=False)
    if not removed:
        console.print("  Nothing to remove.", style=theme.style("meta"), highlight=False)
