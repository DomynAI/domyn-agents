"""domyn serve — serve an agent via REST or relay a runnable to the Domyn relay.

Channel values
--------------
  rest   — Start a local FastAPI/uvicorn server (default when a .py/.yaml file is given).
  relay  — Connect outbound to the Domyn relay WebSocket and process invoke requests.
           Requires DOMYN_API_KEY, --channel-id, --space-id, --base-url (or env vars).
           Accepts either a .py/.yaml agent file OR a 'module:symbol' runnable entrypoint.
           --target may be repeated to serve the agent on several relay channels —
           even across different spaces/relay deployments — at once; one WebSocket
           connection is opened per --target, and each target gets an agent and an
           adapter of its own, loaded with the target's DOMYN_* variables set and
           given the platform tools of its own space (see targets.py). Each value is
           a comma-separated 'channel_id=...,space_id=...,base_url=...,
           configuration_id=...' set, e.g.::

               --target "channel_id=a,space_id=s1,base_url=relay1.example.com"
               --target "channel_id=b,space_id=s2,base_url=relay2.example.com,configuration_id=cfg2"

           'channel_id' is required; 'space_id'/'base_url' fall back to
           --space-id/--base-url when omitted. 'configuration_id' is per-space: it is
           NOT inherited from --configuration-id unless the target also omits
           'space_id' (the shared --configuration-id belongs to the shared/default
           space). When --target is omitted entirely, exactly one relay connection is
           built from the plain --channel-id/--space-id/--base-url/--configuration-id
           options (or their env vars) — the original single-target behavior.
           --targets-file names a YAML file listing the targets instead, read again
           every 10 seconds: a space added is started, one removed stops taking turns
           and is closed once its running turns end (see targets_file.py and
           supervisor.py). It cannot be given with --target.
           The adapter is auto-detected:
             * Agent instance          → DomynAgentAdapter
             * object with .ainvoke    → LangGraphAdapter
             * zero-arg callable, sync or async → called once per target, and its
                                         result detected as above
  multi  — Run several InputChannel implementations concurrently. Each ``relay``
           entry gets an agent and an adapter of its own, as each --target does; every
           other channel shares the first relay entry's (or, with none, one built from
           the DOMYN_* variables), and whichever channel an AGENT_START arrives on gets
           the reply. Requires a .yaml/.yml agent file with a top-level
           ``serve.channels`` list, e.g.::

               entrypoint: MyAgent
               serve:
                 channels:
                   - type: relay
                     channel_id: my-channel   # optional, falls back to DOMYN_CHANNEL_ID
                     space_id: my-space       # optional, falls back to DOMYN_SPACE_ID
                     base_url: relay.example.com  # optional, falls back to DOMYN_BASE_URL
                   - type: telegram
                     token_env: TELEGRAM_BOT_TOKEN   # env var holding the bot token
                     transcriber: {type: local}       # voice notes to text (audio extra)
                     progress: {read_file: Reading}   # optional: a status message of steps
                   - type: slack
                     bot_token_env: SLACK_BOT_TOKEN
                     app_token_env: SLACK_APP_TOKEN
                     progress: {read_file: Reading}   # optional, as for telegram
                   - type: whatsapp
                     token_env: WHATSAPP_TOKEN
                     phone_number_id_env: WHATSAPP_PHONE_ID
                     verify_token_env: WHATSAPP_VERIFY_TOKEN
                     app_secret_env: WHATSAPP_APP_SECRET  # checks Meta's signature

               agents:
                 - name: MyAgent
                   ...

           A ``kafka`` entry reads turns from Kafka topics and writes events to one
           (``domyn[kafka]``; see ``domyn/agents/channels/kafka.py``)::

                   - type: kafka
                     bootstrap_servers: localhost:9092
                     topics: [alerts, decisions]   # turns in, and approval answers
                     output_topic: events          # approval requests, answers, ends
                     group_id: domyn-serve         # optional
                     max_in_flight: 8              # optional: turns at once
                     options: {}                   # optional: passed to aiokafka

           ``serve.transcriber`` (beside ``channels``) gives every channel that names
           none of its own a transcriber for voice notes; without one, the agent is
           told a voice message arrived that it cannot read.

           Then simply: ``domyn serve agent.yaml --channel multi``.

           With --targets-file, the relay spaces come from that file, followed while the
           process runs as for ``--channel relay``, and ``serve.channels`` lists the
           other channels only (a ``relay`` entry is refused). Those channels then get an
           agent of their own, loaded with the ``DOMYN_*`` variables as they are, since
           any space of the file may go away.
"""

import asyncio
import contextlib
import os
from collections.abc import Callable, Coroutine, Iterator
from pathlib import Path
from typing import Any, cast

import typer
import yaml
from rich.console import Console
from rich.markup import escape

from domyn.agents.cli.commands.run.command import (
    collect_all_agents,
    find_main_agent,
    load_agent_from_yaml,
    load_module_from_path,
)
from domyn.agents.cli.commands.serve.server import ServerInterface
from domyn.agents.cli.commands.serve.supervisor import FixedChannel, TargetsSupervisor
from domyn.agents.cli.commands.serve.targets import (
    LoadedTarget,
    RelayTarget,
    ServedTarget,
    TargetSetupError,
    build_targets,
    describe_adapter,
    ensure_distinct,
    platform_catalog,
)
from domyn.agents.cli.commands.serve.targets_file import POLL_SECONDS, TargetDefaults
from domyn.agents.integrations.domyn_platform_sdk import (
    PlatformSDKNotInstalledError,
    platform_tools_enabled,
)
from domyn.agents.interfaces.cli.local_engine import (
    ALLOW_DOWNLOAD_ENV,
    SERVICE_ALLOW_DOWNLOAD_HELP,
    STOP_ENGINE_ENV,
    STOP_ENGINE_HELP,
    LocalEnginePolicy,
    local_providers,
    prepare_local_providers,
    stopped_or_hint,
)
from domyn.agents.interfaces.cli.theme import Theme
from domyn.agents.llm.engines import LocalEngineError, RunningServer
from domyn.agents.logger import get_logger

logger = get_logger()
console = Console()

# ---------------------------------------------------------------------------
# Helpers shared with expose_command (which becomes an alias below)
# ---------------------------------------------------------------------------


_TARGET_SPEC_KEYS = {"channel_id", "space_id", "base_url", "configuration_id"}


def _parse_target_spec(spec: str) -> dict[str, str]:
    """Parse a --target value: comma-separated 'key=value' pairs.

    'channel_id' is required; 'space_id', 'base_url', 'configuration_id' are
    optional and, when omitted, fall back to the shared --space-id/--base-url/
    --configuration-id, e.g.::

        channel_id=a                                              shared space/base-url
        channel_id=a,space_id=s1                                  own space, shared base-url
        channel_id=b,space_id=s2,base_url=relay2.example.com      own space AND base-url
    """
    fields: dict[str, str] = {}
    for part in spec.split(","):
        key, sep, value = part.partition("=")
        if not sep or key not in _TARGET_SPEC_KEYS:
            raise ValueError(
                f"invalid --target field {part!r} in {spec!r}; expected "
                f"'key=value' with key in {sorted(_TARGET_SPEC_KEYS)}"
            )
        fields[key] = value
    if "channel_id" not in fields:
        raise ValueError(f"--target {spec!r} is missing the required 'channel_id=...' field")
    return fields


_policy = LocalEnginePolicy(ask=False)
_servers: list[RunningServer] = []


@contextlib.contextmanager
def _local_engine_scope(allow_download: bool, stop_on_exit: bool) -> Iterator[None]:
    """The permission a served agent's ``type: local`` provider has, and what is said or
    done about its server when the service ends: nobody is there to ask, so downloading
    needs ``--allow-local-download`` (or ``domyn engine install`` beforehand)."""
    global _policy
    _policy = LocalEnginePolicy(allow_download=allow_download, stop_on_exit=stop_on_exit, ask=False)
    _servers.clear()
    try:
        yield
    finally:
        stopped_or_hint(console, Theme.build(allow_animation=False), list(_servers), _policy)


async def _prepare_local_async(obj: Any) -> None:
    """Prepare the local providers of a loaded agent. Raises ``LocalEngineError`` saying
    what to do: at startup the process ends with it (``_run_until_stopped``), and a space
    the supervisor starts later reports it and the others go on."""
    if not local_providers(obj):
        return
    _servers.extend(
        await prepare_local_providers(obj, console, Theme.build(allow_animation=False), _policy)
    )


def _prepare_local(obj: Any) -> None:
    if not local_providers(obj):
        return
    try:
        asyncio.run(_prepare_local_async(obj))
    except LocalEngineError as exc:
        console.print(f"[red]ERROR:[/red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(1) from exc


# ---------------------------------------------------------------------------
# serve command
# ---------------------------------------------------------------------------


def serve_command(
    entrypoint: str = typer.Argument(
        ...,
        help=(
            "For --channel rest: path to the .py or .yaml agent file.  "
            "For --channel relay: 'module:symbol' or 'path/file.py:symbol'."
        ),
        metavar="FILE_OR_ENTRYPOINT",
    ),
    channel: str = typer.Option(
        "rest",
        "--channel",
        "-c",
        help="Transport channel: rest | relay | multi",
    ),
    # ---- REST options ----
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host (rest only, default: 0.0.0.0)"),
    port: int = typer.Option(8000, "--port", help="Bind port (rest only, default: 8000)"),
    agent_name: str | None = typer.Option(
        None,
        "--agent-name",
        help="Agent to serve; auto-detected when omitted (rest only)",
    ),
    # ---- relay options ----
    channel_id: str | None = typer.Option(
        None, "--channel-id", envvar="DOMYN_CHANNEL_ID", help="Relay channel ID (relay only)"
    ),
    space_id: str | None = typer.Option(
        None, "--space-id", envvar="DOMYN_SPACE_ID", help="Relay space ID (relay only)"
    ),
    configuration_id: str | None = typer.Option(
        None,
        "--configuration-id",
        envvar="DOMYN_CONFIGURATION_ID",
        help="Relay configuration ID (relay only, optional)",
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", envvar="DOMYN_BASE_URL", help="Relay server hostname (relay only)"
    ),
    target: list[str] = typer.Option(
        [],
        "--target",
        help=(
            "Relay target (relay only). Repeatable — each one is a comma-separated "
            "'channel_id=...,space_id=...,base_url=...,configuration_id=...' set, "
            "letting one process serve several relay channels (even across different "
            "spaces/relay deployments) at once, each with an agent of its own. "
            "'channel_id' is required; 'space_id'/"
            "'base_url' fall back to --space-id/--base-url when omitted. "
            "'configuration_id' is optional and per-space — NOT inherited from "
            "--configuration-id unless the target also omits 'space_id'. When omitted "
            "entirely, falls back to a single target built from "
            "--channel-id/--space-id/--base-url/--configuration-id. Example: "
            "--target 'channel_id=a,space_id=s1,base_url=relay1.example.com'."
        ),
    ),
    targets_file: Path | None = typer.Option(
        None,
        "--targets-file",
        help=(
            "YAML file listing the relay targets, read again every 10 seconds so that "
            "spaces can be added and removed while the process runs (relay/multi only; "
            "not with --target). Each entry of its 'targets' list takes the fields of a "
            "--target."
        ),
    ),
    max_concurrency: int = typer.Option(
        8,
        "--max-concurrency",
        help="Max concurrent in-flight invocations (relay only, default: 8)",
        min=1,
    ),
    attach_platform_tools: bool | None = typer.Option(
        None,
        "--platform-tools/--no-platform-tools",
        help=(
            "Attach every undeclared platform tool to the entrypoint agent "
            "(relay/multi only; default: on when domyn-platform-sdk is installed, off otherwise)"
        ),
    ),
    tool_refresh_interval: float = typer.Option(
        0.0,
        "--tool-refresh-interval",
        help=(
            "Re-run platform tool discovery every N seconds while the process "
            "runs (relay/multi only; requires platform tools; default: 0 = disabled)"
        ),
        min=0.0,
    ),
    allow_local_download: bool = typer.Option(
        False, "--allow-local-download", envvar=ALLOW_DOWNLOAD_ENV, help=SERVICE_ALLOW_DOWNLOAD_HELP
    ),
    stop_local_engine: bool = typer.Option(
        False, "--stop-local-engine", envvar=STOP_ENGINE_ENV, help=STOP_ENGINE_HELP
    ),
) -> None:
    r"""Serve an agent via a REST API or the Domyn relay.

    Examples::

        domyn serve agent.py                          # REST on :8000
        domyn serve agent.py --port 9000              # REST on :9000
        domyn serve agent.py:my_agent --channel relay \
            --channel-id <id> --space-id <id> --base-url <host>
    """
    ch = channel.lower()
    # Called as a plain function (as the tests do), an option left out is typer's OptionInfo.
    targets_file = targets_file if isinstance(targets_file, Path) else None
    attach_platform_tools = platform_tools_enabled(attach_platform_tools)

    with _local_engine_scope(allow_local_download, stop_local_engine):
        if ch == "rest":
            if targets_file is not None:
                typer.echo("Error: --targets-file is for --channel relay or multi.", err=True)
                raise typer.Exit(1)
            _serve_rest(entrypoint, host=host, port=port, agent_name=agent_name)
        elif ch == "relay":
            _serve_relay(
                entrypoint,
                channel_id=channel_id,
                space_id=space_id,
                configuration_id=configuration_id,
                base_url=base_url,
                target=target,
                targets_file=targets_file,
                max_concurrency=max_concurrency,
                attach_platform_tools=attach_platform_tools,
                tool_refresh_interval=tool_refresh_interval,
            )
        elif ch == "multi":
            _serve_multi(
                entrypoint,
                targets_file=targets_file,
                max_concurrency=max_concurrency,
                attach_platform_tools=attach_platform_tools,
                tool_refresh_interval=tool_refresh_interval,
            )
        else:
            typer.echo(f"Error: Unknown channel '{channel}'. Choose: rest, relay, multi", err=True)
            raise typer.Exit(1)


# ---------------------------------------------------------------------------
# connect_command — `serve --channel relay` (`expose` is kept as an alias)
# ---------------------------------------------------------------------------


def connect_command(
    entrypoint: str = typer.Argument(
        ...,
        help="Runnable entrypoint as 'module:symbol' or 'path/to/file.py:symbol'",
        metavar="MODULE:SYMBOL",
    ),
    channel_id: str | None = typer.Option(
        None, "--channel-id", envvar="DOMYN_CHANNEL_ID", help="Relay channel ID"
    ),
    space_id: str | None = typer.Option(
        None, "--space-id", envvar="DOMYN_SPACE_ID", help="Relay space ID"
    ),
    configuration_id: str | None = typer.Option(
        None,
        "--configuration-id",
        envvar="DOMYN_CONFIGURATION_ID",
        help="Relay configuration ID",
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", envvar="DOMYN_BASE_URL", help="Relay server hostname"
    ),
    target: list[str] = typer.Option(
        [],
        "--target",
        help=(
            "Relay target. Repeatable — each one is a comma-separated "
            "'channel_id=...,space_id=...,base_url=...,configuration_id=...' set, "
            "letting one process serve several relay channels (even across different "
            "spaces/relay deployments) at once, each with an agent of its own. "
            "'channel_id' is required; 'space_id'/"
            "'base_url' fall back to --space-id/--base-url when omitted. "
            "'configuration_id' is optional and per-space — NOT inherited from "
            "--configuration-id unless the target also omits 'space_id'. When omitted "
            "entirely, falls back to a single target built from "
            "--channel-id/--space-id/--base-url/--configuration-id. Example: "
            "--target 'channel_id=a,space_id=s1,base_url=relay1.example.com'."
        ),
    ),
    targets_file: Path | None = typer.Option(
        None,
        "--targets-file",
        help=(
            "YAML file listing the relay targets, read again every 10 seconds so that "
            "spaces can be added and removed while the process runs (not with --target). "
            "Each entry of its 'targets' list takes the fields of a --target."
        ),
    ),
    max_concurrency: int = typer.Option(
        8,
        "--max-concurrency",
        help="Max concurrent in-flight invocations before WorkerBusy rejection",
        min=1,
    ),
    # --framework kept for backward compat but ignored (auto-detected)
    framework: str | None = typer.Option(
        None,
        "--framework",
        hidden=True,
        help="Deprecated — adapter is auto-detected from the entrypoint symbol.",
    ),
    attach_platform_tools: bool | None = typer.Option(
        None,
        "--platform-tools/--no-platform-tools",
        help=(
            "Attach every undeclared platform tool to the entrypoint agent "
            "(default: on when domyn-platform-sdk is installed, off otherwise)"
        ),
    ),
    tool_refresh_interval: float = typer.Option(
        0.0,
        "--tool-refresh-interval",
        help=(
            "Re-run platform tool discovery every N seconds while the process "
            "runs (requires --platform-tools; default: 0 = disabled)"
        ),
        min=0.0,
    ),
    allow_local_download: bool = typer.Option(
        False, "--allow-local-download", envvar=ALLOW_DOWNLOAD_ENV, help=SERVICE_ALLOW_DOWNLOAD_HELP
    ),
    stop_local_engine: bool = typer.Option(
        False, "--stop-local-engine", envvar=STOP_ENGINE_ENV, help=STOP_ENGINE_HELP
    ),
) -> None:
    """Connect a runnable to the Domyn platform as a relay worker (same as serve --channel relay).

    Also available as `domyn expose`.

    The DOMYN_API_KEY environment variable must be set.
    """
    if framework is not None:
        console.print(
            "[yellow]--framework is deprecated and ignored; the adapter is now "
            "auto-detected from the entrypoint symbol.[/yellow]"
        )
    with _local_engine_scope(allow_local_download, stop_local_engine):
        _serve_relay(
            entrypoint,
            channel_id=channel_id,
            space_id=space_id,
            configuration_id=configuration_id,
            base_url=base_url,
            target=target,
            targets_file=targets_file,
            max_concurrency=max_concurrency,
            attach_platform_tools=platform_tools_enabled(attach_platform_tools),
            tool_refresh_interval=tool_refresh_interval,
        )


expose_command = connect_command


# ---------------------------------------------------------------------------
# Internal implementations
# ---------------------------------------------------------------------------


def _serve_rest(
    file: str,
    *,
    host: str,
    port: int,
    agent_name: str | None,
) -> None:
    path = Path(file)
    try:
        if path.suffix in (".yaml", ".yml"):
            main_agent = asyncio.run(load_agent_from_yaml(str(path)))
            all_agents = {main_agent.name: main_agent}
        else:
            module = load_module_from_path(str(path))
            all_agents = collect_all_agents(module)
            main_agent = find_main_agent(all_agents, agent_name)
    except Exception as e:
        typer.echo(f"Error loading agent from {file}: {e}", err=True)
        raise typer.Exit(1) from e

    _prepare_local(main_agent)
    typer.echo(f"Starting REST server for agent '{main_agent.name}' on {host}:{port}")
    try:
        server = ServerInterface(main_agent, all_agents)
        asyncio.run(server.start_async(host=host, port=port))
    except KeyboardInterrupt:
        typer.echo("\nServer stopped.")
    except Exception as e:
        typer.echo(f"Error starting server: {e}", err=True)
        raise typer.Exit(1) from e


async def _tool_refresh_loop(
    adapter: Any,
    interval: float,
    *,
    api_key: str,
    space_id: str | None,
    channel_id: str | None,
    base_url: str | None,
    configuration_id: str | None,
    attach_new_tools: bool,
    catalog: Any = None,
) -> None:
    """Periodically re-run platform tool discovery against a live adapter."""
    while True:
        await asyncio.sleep(interval)
        try:
            await adapter.refresh_delegate_tools(
                api_key=api_key,
                space_id=space_id,
                channel_id=channel_id,
                base_url=base_url,
                configuration_id=configuration_id,
                attach_new_tools=attach_new_tools,
                catalog=catalog,
            )
        except Exception as exc:
            console.print(
                f"[yellow]WARNING:[/yellow] scheduled platform tool refresh "
                f"failed: {type(exc).__name__}"
            )


def _serve_relay(
    entrypoint: str,
    *,
    channel_id: str | None,
    space_id: str | None,
    configuration_id: str | None,
    base_url: str | None,
    target: list[str] | None,
    max_concurrency: int,
    attach_platform_tools: bool = False,
    tool_refresh_interval: float = 0.0,
    targets_file: Path | None = None,
) -> None:
    if targets_file is not None and target:
        console.print("[red]ERROR:[/red] --targets-file and --target cannot be used together.")
        raise typer.Exit(1)
    api_key = os.environ.get("DOMYN_API_KEY")
    if not api_key:
        console.print("[red]ERROR:[/red] DOMYN_API_KEY environment variable is not set.")
        raise typer.Exit(1)

    # Propagate CLI values into env so DelegateTool / platform helpers can read them.
    if channel_id is not None:
        os.environ["DOMYN_CHANNEL_ID"] = channel_id
    if space_id is not None:
        os.environ["DOMYN_SPACE_ID"] = space_id
    if configuration_id is not None:
        os.environ["DOMYN_CONFIGURATION_ID"] = configuration_id
    if base_url is not None:
        os.environ["DOMYN_BASE_URL"] = base_url

    eff_channel_id = channel_id or os.environ.get("DOMYN_CHANNEL_ID")
    eff_space_id = space_id or os.environ.get("DOMYN_SPACE_ID")
    eff_base_url = base_url or os.environ.get("DOMYN_BASE_URL", "")
    eff_cfg_id = configuration_id or os.environ.get("DOMYN_CONFIGURATION_ID")
    defaults = TargetDefaults(
        space_id=eff_space_id or "", base_url=eff_base_url, configuration_id=eff_cfg_id
    )

    if targets_file is not None:
        _serve_targets_file(
            entrypoint,
            targets_file,
            title="domyn connect",
            defaults=defaults,
            api_key=api_key,
            max_concurrency=max_concurrency,
            attach_platform_tools=attach_platform_tools,
            tool_refresh_interval=tool_refresh_interval,
        )
        return

    try:
        targets = [_parse_target_spec(spec) for spec in target] if target else None
    except ValueError as exc:
        console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(1) from exc

    # No --target at all: fall back to the original single-target behavior, built
    # entirely from --channel-id/--space-id/--base-url/--configuration-id.
    if not targets:
        targets = [{"channel_id": eff_channel_id or ""}]

    from domyn.agents.channels import DomynRelayChannel

    # Each target resolves its own space_id/base_url/configuration_id: a field set
    # on the target wins, otherwise it falls back to the shared value — EXCEPT
    # configuration_id, which is a per-space concept (TargetDefaults.resolve).
    resolved = [defaults.resolve(fields) for fields in targets]
    try:
        ensure_distinct(resolved)
    except TargetSetupError as exc:
        console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(1) from exc

    try:
        channel_objs = [
            DomynRelayChannel.from_env(
                api_key=api_key,
                channel_id=t.channel_id,
                space_id=t.space_id,
                base_url=t.base_url,
                configuration_id=t.configuration_id,
            )
            for t in resolved
        ]
    except Exception as exc:
        # The message of a missing SDK already says what to install; anything
        # else is named by type, with the detail left to debug.
        if isinstance(exc, PlatformSDKNotInstalledError):
            console.print(f"[red]ERROR:[/red] {exc}", soft_wrap=True)
        else:
            console.print(
                f"[red]ERROR:[/red] could not set up the relay connection: {type(exc).__name__}"
            )
            logger.debug(f"relay connection setup failed, detail: {exc}")
        raise typer.Exit(1) from None

    console.print(f"[bold]domyn connect[/bold] {entrypoint}")
    for t, channel_obj in zip(resolved, channel_objs, strict=True):
        console.print(f"  relay           : {channel_obj._ws_url}  ({t.describe()})")
    console.print(f"  max-concurrency : {max_concurrency}")
    refresh_interval = _refresh_interval(tool_refresh_interval, attach_platform_tools)

    async def _run_all() -> None:
        try:
            # One agent and one adapter per target: see targets.py.
            served = await build_targets(
                entrypoint,
                resolved,
                api_key=api_key,
                max_concurrency=max_concurrency,
                attach_new_tools=attach_platform_tools,
                prepare=_prepare_local_async,
            )
            _print_adapters(served, refresh_interval)
            await _serve_all(
                [(ch, s.adapter) for ch, s in zip(channel_objs, served, strict=True)],
                served,
                api_key=api_key,
                refresh_interval=refresh_interval,
                attach_new_tools=attach_platform_tools,
            )
        finally:
            for ch in channel_objs:
                await ch.close()

    _run_until_stopped(_run_all)


def _refresh_interval(interval: float, attach_platform_tools: bool) -> float:
    """The platform tool refresh interval in effect: none without platform tools."""
    if interval > 0 and not attach_platform_tools:
        console.print(
            "[yellow]WARNING:[/yellow] --tool-refresh-interval has no effect "
            "without --platform-tools; ignoring."
        )
        return 0.0
    return interval


def _print_adapters(served: list[ServedTarget], refresh_interval: float) -> None:
    several = len(served) > 1
    for s in served:
        where = f" for {s.target.channel_id}" if several else ""
        console.print(f"  adapter         : {describe_adapter(s.adapter)}{where}")
    if refresh_interval > 0:
        if any(hasattr(s.adapter, "refresh_delegate_tools") for s in served):
            console.print(f"  tool-refresh    : every {refresh_interval:g}s")
        else:
            console.print(
                "[yellow]WARNING:[/yellow] --tool-refresh-interval has no effect for this "
                "adapter type."
            )
    console.print("Press Ctrl+C to stop.")


async def _serve_all(
    pairs: list[tuple[Any, Any]],
    served: list[ServedTarget],
    *,
    api_key: str,
    refresh_interval: float,
    attach_new_tools: bool,
) -> None:
    """Serve every ``(channel, adapter)`` pair, and refresh each target's platform tools."""
    from domyn.agents.server import AgentServer

    tasks = [AgentServer(channel=ch, adapter=adapter).serve() for ch, adapter in pairs]
    if refresh_interval > 0:
        tasks.extend(
            _tool_refresh_loop(
                s.adapter,
                refresh_interval,
                api_key=api_key,
                space_id=s.target.space_id,
                channel_id=s.target.channel_id,
                base_url=s.target.base_url,
                configuration_id=s.target.configuration_id,
                attach_new_tools=attach_new_tools,
                catalog=platform_catalog(s.target, api_key),
            )
            for s in served
            if hasattr(s.adapter, "refresh_delegate_tools")
        )
    await asyncio.gather(*tasks)


def _open_relay(target: RelayTarget, api_key: str, cursor_store: Any = None) -> Any:
    """The relay connection of *target*. A failure is a ``TargetSetupError`` saying why.

    *cursor_store* keeps where each channel's connection stopped reading, by channel
    id: given the same one, a channel connected again resumes there instead of being
    sent again every request the relay still holds.
    """
    from domyn.agents.channels import DomynRelayChannel

    try:
        return DomynRelayChannel.from_env(
            api_key=api_key,
            channel_id=target.channel_id,
            space_id=target.space_id,
            base_url=target.base_url,
            configuration_id=target.configuration_id,
            cursor_store=cursor_store,
        )
    except PlatformSDKNotInstalledError as exc:
        raise TargetSetupError(str(exc)) from exc
    except Exception as exc:
        logger.debug(f"relay connection setup failed, detail: {exc}")
        raise TargetSetupError(
            f"could not set up the relay connection: {type(exc).__name__}"
        ) from exc


def _refresh_loops(
    served: ServedTarget, *, api_key: str, refresh_interval: float, attach_new_tools: bool
) -> list[Coroutine[Any, Any, None]]:
    """The platform tool refresh of *served*, when there is one to run."""
    if refresh_interval <= 0 or not hasattr(served.adapter, "refresh_delegate_tools"):
        return []
    target = served.target
    return [
        _tool_refresh_loop(
            served.adapter,
            refresh_interval,
            api_key=api_key,
            space_id=target.space_id,
            channel_id=target.channel_id,
            base_url=target.base_url,
            configuration_id=target.configuration_id,
            attach_new_tools=attach_new_tools,
            catalog=platform_catalog(target, api_key),
        )
    ]


def _serve_targets_file(
    entrypoint: str,
    path: Path,
    *,
    title: str,
    defaults: TargetDefaults,
    api_key: str,
    max_concurrency: int,
    attach_platform_tools: bool,
    tool_refresh_interval: float,
    channels: list[tuple[dict[str, Any], Any]] | None = None,
) -> None:
    """Serve the spaces *path* lists, following the file, and *channels* beside them.

    *channels* are the other channels of ``--channel multi`` with their entries: they
    share an agent loaded with the ``DOMYN_*`` variables as they are.
    """
    console.print(f"[bold]{title}[/bold] {entrypoint}")
    console.print(f"  targets-file    : {escape(str(path))} (read every {POLL_SECONDS:g}s)")
    console.print(f"  max-concurrency : {max_concurrency}")
    refresh_interval = _refresh_interval(tool_refresh_interval, attach_platform_tools)

    def background(served: ServedTarget) -> list[Any]:
        return _refresh_loops(
            served,
            api_key=api_key,
            refresh_interval=refresh_interval,
            attach_new_tools=attach_platform_tools,
        )

    # One for the whole run: a channel changed, added back or restarted is connected
    # again, and must not be sent again what it already handled.
    from domyn.agents.channels.cursor_store import InMemoryCursorStore

    cursor_store = InMemoryCursorStore()

    async def _run_all() -> None:
        fixed: list[FixedChannel] = []
        fixed_loaded: tuple[LoadedTarget, ...] = ()
        shown: list[ServedTarget] = []
        if channels:
            [shared] = await build_targets(
                entrypoint,
                [_relay_entry_target({})],
                api_key=api_key,
                max_concurrency=max_concurrency,
                attach_new_tools=attach_platform_tools,
                prepare=_prepare_local_async,
            )
            fixed_loaded = (shared.loaded,) if shared.loaded is not None else ()
            fixed = [FixedChannel(channel=ch, adapter=shared.adapter) for _, ch in channels]
            fixed[0].beside = background(shared)
            shown.append(shared)
        supervisor = TargetsSupervisor(
            entrypoint,
            path,
            defaults=defaults,
            api_key=api_key,
            max_concurrency=max_concurrency,
            attach_new_tools=attach_platform_tools,
            open_channel=lambda target: _open_relay(target, api_key, cursor_store),
            background=background,
            fixed=fixed,
            fixed_loaded=fixed_loaded,
            console=console,
            prepare=_prepare_local_async,
        )
        try:
            served = await supervisor.start()
            for s in served:
                console.print(f"  relay           : {escape(s.target.describe())}")
            _print_adapters([*shown, *served], refresh_interval)
            await supervisor.run()
        finally:
            await supervisor.close()
            for _, ch in channels or []:
                close = getattr(ch, "close", None)
                if close is not None:
                    await close()

    _run_until_stopped(_run_all)


def _run_until_stopped(main: Callable[[], Coroutine[Any, Any, None]]) -> None:
    try:
        asyncio.run(main())
    except TargetSetupError as exc:
        console.print(f"[red]ERROR:[/red] {exc}", soft_wrap=True)
        raise typer.Exit(1) from exc
    except LocalEngineError as exc:
        # A local model that cannot be prepared at startup (`_prepare_local_async`).
        console.print(f"[red]ERROR:[/red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(1) from exc
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped.[/dim]")


def _read_serve_channels_config(path: Path) -> list[dict[str, Any]]:
    """Read the ``serve.channels`` list from a raw YAML agent config file.

    This is independent of ``ConfigurationV1`` (which ignores unknown top-level
    keys like ``serve``) — it just re-reads the same file as plain YAML.
    """
    serve = _read_serve_section(path)
    channels = serve.get("channels")
    if not channels or not isinstance(channels, list):
        console.print(
            f"[red]ERROR:[/red] {path} has no 'serve.channels' list. "
            "--channel multi requires a YAML file with a top-level:\n\n"
            "serve:\n  channels:\n    - type: telegram\n      token_env: TELEGRAM_BOT_TOKEN\n    - type: slack\n      ..."
        )
        raise typer.Exit(1)
    # `serve.transcriber` is every channel's, unless an entry names its own
    # (or `transcriber: null` for none).
    shared = serve.get("transcriber")
    if shared is not None:
        channels = [
            entry if "transcriber" in entry else {**entry, "transcriber": shared}
            for entry in channels
            if isinstance(entry, dict)
        ]
    return cast(list[dict[str, Any]], channels)


def _read_serve_section(path: Path) -> dict[str, Any]:
    """The file's ``serve`` block, with ``${VAR}`` resolved as in the rest of the file."""
    from domyn.agents.loader import interpolate_env_vars

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        serve = (raw or {}).get("serve") or {}
        return cast(dict[str, Any], interpolate_env_vars(serve, str(path)))
    except Exception as exc:
        console.print(f"[red]ERROR:[/red] failed to read 'serve' in {path}: {exc}")
        raise typer.Exit(1) from exc


def _channel_transcriber(entry: dict[str, Any]) -> Any:
    """The entry's ``transcriber``, built, or None; a bad one stops the server
    before it starts rather than at the first voice note."""
    config = entry.get("transcriber")
    if config is None:
        return None
    from domyn.agents.audio import resolve_transcriber

    try:
        return resolve_transcriber(config)
    except (ValueError, TypeError) as exc:
        console.print(
            f"[red]ERROR:[/red] channel '{entry.get('type')}': invalid transcriber: {exc}"
        )
        raise typer.Exit(1) from exc


def _build_channel_from_config(entry: dict[str, Any]) -> Any:
    """Build one ``InputChannel`` from a ``serve.channels[i]`` YAML entry.

    Secrets are read from the environment variable *named* by the entry (e.g.
    ``token_env: TELEGRAM_BOT_TOKEN``), never inlined in the YAML itself.
    """
    channel_type = str(entry.get("type", "")).lower()

    def _env(key: str, default_var: str, required: bool = True) -> str:
        var_name = entry.get(key, default_var)
        value = os.environ.get(var_name, "")
        if required and not value:
            console.print(
                f"[red]ERROR:[/red] channel '{channel_type}': environment variable "
                f"'{var_name}' (from '{key}') is not set."
            )
            raise typer.Exit(1)
        return value

    def _progress() -> Any:
        """The entry's ``progress`` labels, checked: a status message of named steps."""
        from domyn.agents.channels._progress import valid_labels

        progress = entry.get("progress")
        if progress is not None and not valid_labels(progress):
            console.print(
                f"[red]ERROR:[/red] channel '{channel_type}': progress must map tool or agent "
                "names to the labels shown, e.g. {search: Searching the web}."
            )
            raise typer.Exit(1)
        return progress

    if channel_type == "relay":
        from domyn.agents.channels import DomynRelayChannel

        api_key = _env("api_key_env", "DOMYN_API_KEY")
        channel_id = entry.get("channel_id") or os.environ.get("DOMYN_CHANNEL_ID", "")
        space_id = entry.get("space_id") or os.environ.get("DOMYN_SPACE_ID", "")
        base_url = entry.get("base_url") or os.environ.get("DOMYN_BASE_URL", "")
        configuration_id = entry.get("configuration_id") or os.environ.get("DOMYN_CONFIGURATION_ID")
        return DomynRelayChannel.from_env(
            api_key=api_key,
            channel_id=channel_id,
            space_id=space_id,
            base_url=base_url,
            configuration_id=configuration_id,
        )

    if channel_type == "telegram":
        try:
            from domyn.agents.channels.telegram import TelegramChannel
        except ImportError as exc:
            console.print(
                "[red]ERROR:[/red] Telegram channel not available. "
                "Install with: pip install 'domyn[telegram]'"
            )
            raise typer.Exit(1) from exc
        token = _env("token_env", "TELEGRAM_BOT_TOKEN")
        return TelegramChannel(
            token=token,
            poll_timeout=entry.get("poll_timeout", 30),
            transcriber=_channel_transcriber(entry),
            progress=_progress(),
        )

    if channel_type == "slack":
        try:
            from domyn.agents.channels.slack import SlackChannel
        except ImportError as exc:
            console.print(
                "[red]ERROR:[/red] Slack channel not available. "
                "Install with: pip install 'domyn[slack]'"
            )
            raise typer.Exit(1) from exc
        bot_token = _env("bot_token_env", "SLACK_BOT_TOKEN")
        app_token = _env("app_token_env", "SLACK_APP_TOKEN")
        return SlackChannel(
            bot_token=bot_token,
            app_token=app_token,
            transcriber=_channel_transcriber(entry),
            progress=_progress(),
        )

    if channel_type == "whatsapp":
        from domyn.agents.channels.whatsapp import WhatsAppChannel

        token = _env("token_env", "WHATSAPP_TOKEN")
        phone_number_id = _env("phone_number_id_env", "WHATSAPP_PHONE_ID")
        verify_token = _env("verify_token_env", "WHATSAPP_VERIFY_TOKEN")
        # Every webhook request is checked against it: without it, the server does not start.
        app_secret = _env("app_secret_env", "WHATSAPP_APP_SECRET")
        return WhatsAppChannel(
            token=token,
            phone_number_id=phone_number_id,
            verify_token=verify_token,
            app_secret=app_secret,
            webhook_host=entry.get("webhook_host", "0.0.0.0"),
            webhook_port=entry.get("webhook_port", 8080),
            transcriber=_channel_transcriber(entry),
        )

    if channel_type == "kafka":
        try:
            from domyn.agents.channels.kafka import DEFAULT_EVENTS, KafkaChannel

            missing = [k for k in ("bootstrap_servers", "topics", "output_topic") if k not in entry]
            if missing:
                raise ValueError(f"missing {', '.join(missing)}")
            return KafkaChannel(
                bootstrap_servers=entry["bootstrap_servers"],
                topics=entry["topics"],
                output_topic=entry["output_topic"],
                group_id=entry.get("group_id", "domyn-serve"),
                events=entry.get("events", DEFAULT_EVENTS),
                max_in_flight=entry.get("max_in_flight", 8),
                options=entry.get("options"),
            )
        except ImportError as exc:
            console.print(
                "[red]ERROR:[/red] Kafka channel not available. "
                "Install with: pip install 'domyn[kafka]'"
            )
            raise typer.Exit(1) from exc
        except (ValueError, TypeError) as exc:
            console.print(f"[red]ERROR:[/red] channel 'kafka': {exc}")
            raise typer.Exit(1) from exc

    console.print(
        f"[red]ERROR:[/red] unknown channel type '{channel_type}' in serve.channels. "
        "Choose: relay, telegram, slack, whatsapp, kafka"
    )
    raise typer.Exit(1)


def _relay_entry_target(entry: dict[str, Any]) -> RelayTarget:
    """The target of a ``relay`` entry, its fields falling back to the ``DOMYN_*``
    variables as the channel built from it does."""
    return RelayTarget(
        channel_id=entry.get("channel_id") or os.environ.get("DOMYN_CHANNEL_ID", ""),
        space_id=entry.get("space_id") or os.environ.get("DOMYN_SPACE_ID", ""),
        base_url=entry.get("base_url") or os.environ.get("DOMYN_BASE_URL", ""),
        configuration_id=(
            entry.get("configuration_id") or os.environ.get("DOMYN_CONFIGURATION_ID") or None
        ),
    )


def _is_relay(entry: dict[str, Any]) -> bool:
    return str(entry.get("type", "")).lower() == "relay"


def _serve_multi(
    entrypoint: str,
    *,
    max_concurrency: int,
    attach_platform_tools: bool = False,
    tool_refresh_interval: float = 0.0,
    targets_file: Path | None = None,
) -> None:
    """Run several channels concurrently.

    Each ``relay`` entry gets its own agent and adapter, built for its space and
    channel (see ``targets.py``). Every other channel shares the first relay entry's
    adapter, or, with no relay entry, one built from the ``DOMYN_*`` variables: whichever
    channel an ``AGENT_START`` arrives on gets the reply on that same channel. See the
    module docstring for the expected ``serve.channels`` YAML shape.
    """
    path = Path(entrypoint)
    if path.suffix not in (".yaml", ".yml"):
        console.print(
            "[red]ERROR:[/red] --channel multi requires a .yaml/.yml agent file "
            "with a top-level 'serve.channels' list (see 'domyn serve --help')."
        )
        raise typer.Exit(1)

    channel_configs = _read_serve_channels_config(path)
    api_key = os.environ.get("DOMYN_API_KEY", "")
    if targets_file is not None:
        _serve_multi_with_targets_file(
            entrypoint,
            targets_file,
            channel_configs,
            api_key=api_key,
            max_concurrency=max_concurrency,
            attach_platform_tools=attach_platform_tools,
            tool_refresh_interval=tool_refresh_interval,
        )
        return
    targets = [_relay_entry_target(c) for c in channel_configs if _is_relay(c)] or [
        _relay_entry_target({})
    ]
    try:
        ensure_distinct(targets)
    except TargetSetupError as exc:
        console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(1) from exc

    channels = [_build_channel_from_config(entry) for entry in channel_configs]

    console.print(f"[bold]domyn serve --channel multi[/bold] {entrypoint}")
    for entry, ch in zip(channel_configs, channels, strict=True):
        console.print(f"  channel         : {entry.get('type')} ({type(ch).__name__})")
        transcriber = getattr(ch, "transcriber", None)
        if transcriber is not None:
            ready = "" if transcriber.is_ready() else ", model downloaded on the first voice note"
            console.print(f"    voice notes   : {transcriber.describe()}{ready}")
    console.print(f"  max-concurrency : {max_concurrency}")
    refresh_interval = _refresh_interval(tool_refresh_interval, attach_platform_tools)

    async def _run_all() -> None:
        try:
            served = await build_targets(
                entrypoint,
                targets,
                api_key=api_key,
                max_concurrency=max_concurrency,
                attach_new_tools=attach_platform_tools,
                prepare=_prepare_local_async,
            )
            _print_adapters(served, refresh_interval)
            relay_adapters = iter(s.adapter for s in served)
            pairs = [
                (ch, next(relay_adapters) if _is_relay(entry) else served[0].adapter)
                for entry, ch in zip(channel_configs, channels, strict=True)
            ]
            await _serve_all(
                pairs,
                served,
                api_key=api_key,
                refresh_interval=refresh_interval,
                attach_new_tools=attach_platform_tools,
            )
        finally:
            for ch in channels:
                close = getattr(ch, "close", None)
                if close is not None:
                    await close()

    _run_until_stopped(_run_all)


def _serve_multi_with_targets_file(
    entrypoint: str,
    targets_file: Path,
    channel_configs: list[dict[str, Any]],
    *,
    api_key: str,
    max_concurrency: int,
    attach_platform_tools: bool,
    tool_refresh_interval: float,
) -> None:
    """``--channel multi`` whose relay spaces come from *targets_file*."""
    if any(_is_relay(entry) for entry in channel_configs):
        console.print(
            "[red]ERROR:[/red] with --targets-file the relay spaces are listed in that "
            f"file: remove the 'relay' entries from serve.channels in {entrypoint}."
        )
        raise typer.Exit(1)
    if not api_key:
        console.print("[red]ERROR:[/red] DOMYN_API_KEY environment variable is not set.")
        raise typer.Exit(1)
    # The other channels belong to no space of the file, which may go away: their agent
    # is loaded for the space the process's own variables name, so they must name one.
    missing = [
        name
        for name in ("DOMYN_SPACE_ID", "DOMYN_CHANNEL_ID", "DOMYN_BASE_URL")
        if not os.environ.get(name)
    ]
    if missing:
        console.print(
            f"[red]ERROR:[/red] {', '.join(missing)} not set. With --targets-file, the "
            "channels of serve.channels share an agent of their own, loaded for the space "
            "DOMYN_SPACE_ID, DOMYN_CHANNEL_ID and DOMYN_BASE_URL name: set them."
        )
        raise typer.Exit(1)
    channels = [_build_channel_from_config(entry) for entry in channel_configs]
    for entry, ch in zip(channel_configs, channels, strict=True):
        console.print(f"  channel         : {entry.get('type')} ({type(ch).__name__})")
    _serve_targets_file(
        entrypoint,
        targets_file,
        title="domyn serve --channel multi",
        defaults=TargetDefaults(
            space_id=os.environ.get("DOMYN_SPACE_ID", ""),
            base_url=os.environ.get("DOMYN_BASE_URL", ""),
            configuration_id=os.environ.get("DOMYN_CONFIGURATION_ID") or None,
        ),
        api_key=api_key,
        max_concurrency=max_concurrency,
        attach_platform_tools=attach_platform_tools,
        tool_refresh_interval=tool_refresh_interval,
        channels=list(zip(channel_configs, channels, strict=True)),
    )
