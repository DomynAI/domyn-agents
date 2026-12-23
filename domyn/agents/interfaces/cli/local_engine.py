"""What a session says and asks about running Domyn Edge on this machine.

``LocalEngine`` (``llm/engines``) does the work and never prompts; this module is the
terminal around it, shared by ``domyn run``, ``run-headless``, ``serve`` and ``connect``:

* find the agents' ``type: local`` providers and prepare each one before the first turn;
* ask before downloading when a person is there to ask, refuse when nobody is
  (``--allow-local-download`` is the permission, which ``run-headless`` has by default).
  ``domyn run`` asks on a terminal, and so does ``run-headless`` with
  ``--ask-local-download``; ``serve`` and ``connect`` never do, even on a terminal;
* say, when the session ends, that the server stays up and how to stop it, or stop it
  when ``--stop-local-engine`` asked for that and this session started it.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TransferSpeedColumn,
)

from domyn.agents.interfaces.cli.prompt import interactive_terminal
from domyn.agents.interfaces.cli.theme import Theme
from domyn.agents.llm.engines import (
    Download,
    DownloadNotAllowedError,
    LocalEngine,
    LocalEngineError,
    RunningServer,
    human,
)
from domyn.agents.llm.engines.fit import need_bytes
from domyn.agents.llm.local import LocalProvider

ALLOW_DOWNLOAD_ENV = "DOMYN_ALLOW_LOCAL_DOWNLOAD"
STOP_ENGINE_ENV = "DOMYN_STOP_LOCAL_ENGINE"

# The first sentence of the download help is shared; what follows says what the command
# does by default, which `run-headless` (on, as nobody is there to ask) does not share.
_ALLOW_DOWNLOAD = (
    "Let a local model (provider type `local`) download what it needs, the llama.cpp "
    "server and the model, without asking."
)
ALLOW_DOWNLOAD_HELP = (
    f"{_ALLOW_DOWNLOAD} Without it, an interactive run asks and a non-interactive one "
    "stops and says what to run."
)
SERVICE_ALLOW_DOWNLOAD_HELP = (
    f"{_ALLOW_DOWNLOAD} Without it nothing is downloaded and nothing is asked, on a "
    "terminal too: it says what to run."
)
HEADLESS_ALLOW_DOWNLOAD_HELP = (
    f"{_ALLOW_DOWNLOAD} On by default; with --ask-local-download it asks before downloading what it needs. "
    "Without it, it proceeds without asking."
)
STOP_ENGINE_HELP = (
    "When this ends, stop the local model's server if this command started it. "
    "By default it stays running for the next session."
)


@dataclass(frozen=True)
class LocalEnginePolicy:
    allow_download: bool = False
    stop_on_exit: bool = False
    # Whether a person may be asked, on a terminal. Not in a service (`serve`, `connect`):
    # nobody is expected to answer, and the question holds the event loop, and with it
    # every space served, until somebody does.
    ask: bool = True


def local_providers(agent: Any) -> list[LocalProvider]:
    """The ``type: local`` providers of ``agent`` and every sub-agent, each once."""
    found: list[LocalProvider] = []
    seen: set[int] = set()

    def walk(one: Any) -> None:
        if one is None or id(one) in seen:
            return
        seen.add(id(one))
        provider = getattr(one, "llm_provider", None)
        if isinstance(provider, LocalProvider) and provider not in found:
            found.append(provider)
        for sub in getattr(one, "sub_agents", None) or ():
            walk(sub)

    walk(agent)
    return found


class _Downloads:
    """Progress bars for the downloads a preparation makes, drawn from its thread.

    One bar per download, live only while it runs: rich prints above a live bar, so a bar
    left live after its download would sit under every notice that follows (the server
    starting), where it is missed. Ended, the bar stays in the scrollback above them."""

    def __init__(self, console: Console) -> None:
        self._console = console
        self._progress: Progress | None = None
        self._what = ""
        self._task: TaskID | None = None

    def __enter__(self) -> "_Downloads":
        return self

    def __exit__(self, *_exc: object) -> None:
        self._end()

    def __call__(self, what: str, done: int, total: int) -> None:
        if self._progress is None or self._task is None or self._what != what:
            self._end()
            self._progress = Progress(
                TextColumn("  {task.description}"),
                BarColumn(bar_width=30),
                DownloadColumn(),
                TransferSpeedColumn(),
                console=self._console,
            )
            self._progress.start()
            self._what = what
            self._task = self._progress.add_task(what, total=total)
        self._progress.update(self._task, completed=done, total=total)
        if done >= total:
            self._end()

    def _end(self) -> None:
        if self._progress is not None:
            self._progress.stop()
        self._progress = None
        self._task = None


async def prepare_local_providers(
    agent: Any,
    console: Console,
    theme: Theme,
    policy: LocalEnginePolicy,
) -> list[RunningServer]:
    """Prepare every local provider of ``agent``: find or start the server, download
    first when allowed. Raises ``LocalEngineError`` with what the person should do."""
    providers = local_providers(agent)
    if not providers:
        return []
    engine = LocalEngine()
    allow = policy.allow_download
    if not allow and policy.ask and interactive_terminal():
        pending: list[Download] = []
        for quant in dict.fromkeys(provider.quant for provider in providers):
            for item in await asyncio.to_thread(_pending_or_none, engine, quant):
                if item not in pending:
                    pending.append(item)
        if pending:
            # One yes/no question, in the line editor every question of the CLI uses.
            from domyn.agents.interfaces.cli.prompt import read_line

            described = " and ".join(f"{item.what} ({human(item.size)})" for item in pending)
            console.print(
                f"  Domyn Edge runs on this machine and needs to download {described}. "
                "This happens once.",
                style=theme.style("meta"),
                highlight=False,
                markup=False,
            )
            answer = read_line(console, "  Download now? [Y/n]: ").strip().lower()
            if answer not in ("", "y", "yes"):
                raise DownloadNotAllowedError(
                    "Domyn Edge was not downloaded. Run `domyn setup` to choose another "
                    "model provider."
                )
            allow = True

    def notice(message: str) -> None:
        console.print(f"  {message}", style=theme.style("meta"), highlight=False, markup=False)

    def warning(message: str) -> None:
        console.print(f"  {message}", style=theme.style("warning"), highlight=False, markup=False)

    servers: list[RunningServer] = []
    with _Downloads(console) as downloads:
        for provider in providers:
            servers.append(
                await provider.prepare(
                    allow_download=allow,
                    on_notice=notice,
                    on_warning=warning,
                    on_progress=downloads,
                    engine=engine,
                )
            )
    return servers


def _pending_or_none(engine: LocalEngine, quant: str) -> list[Download]:
    """What a start of ``quant`` would download, ``[]`` when nothing or when the question
    cannot be answered here (the start itself reports why)."""
    try:
        return engine.pending(quant)
    except LocalEngineError:
        return []


def stopped_or_hint(
    console: Console,
    theme: Theme,
    servers: list[RunningServer],
    policy: LocalEnginePolicy,
) -> None:
    """The last line about the local server: stopped, left alone, or still running."""
    if not servers:
        return
    engine = LocalEngine()
    style = theme.style("meta")
    if policy.stop_on_exit:
        # Only the server this session started: another session may have started a new
        # one since (after a `domyn engine stop`), and is using it.
        mine = {server.pid for server in servers if server.started_here}
        if mine:
            try:
                if engine.stop(only=mine):
                    message = "  Domyn Edge stopped."
                elif engine.current() is not None:
                    message = (
                        "  Domyn Edge was restarted by another session, so it was left running."
                    )
                else:
                    message = "  Domyn Edge was no longer running."
                console.print(message, style=style, highlight=False)
            except LocalEngineError as exc:
                console.print(f"  {exc}", style=theme.style("warning"), highlight=False)
        else:
            console.print(
                "  Domyn Edge was already running, so it was left running.",
                style=style,
                highlight=False,
            )
        return
    console.print(f"  {running_hint(engine)}", style=style, highlight=False, markup=False)


def running_hint(engine: LocalEngine) -> str:
    state = engine.current()
    if state is None:
        return "Domyn Edge is still running. Stop it with: domyn engine stop"
    file = engine.model.file_for(state.quant)
    size = f", about {human(need_bytes(engine.model, file, state.context))}" if file else ""
    return (
        f"Domyn Edge is still running on port {state.port} ({state.context // 1024}k context"
        f"{size}; it unloads after {state.idle_seconds // 60} min idle). "
        "Stop it with: domyn engine stop"
    )
