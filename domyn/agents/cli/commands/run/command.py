import asyncio
import functools
import importlib.util
import inspect
import shlex
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
import yaml
from rich.console import Console
from rich.text import Text

from domyn.agents import __version__, instructions
from domyn.agents.agents import Agent
from domyn.agents.cli.cli_dependencies import install_cli_requirements_here
from domyn.agents.cli.project import ProjectOption, select_project
from domyn.agents.interfaces.cli import Theme, conversations, render_banner
from domyn.agents.interfaces.cli import config as cli_config
from domyn.agents.interfaces.cli.config import (
    active_project,
    apply_context_window,
    config_path,
    current_settings_from,
    home_dir,
    is_configuration_v1_usable,
    is_skill_autodiscovery,
    project_location,
    read_raw_config,
    resolve_instruction_dirs,
    skill_workspace_roots,
    takes_extra_skills,
    unique_paths,
    with_builtin_skills_read_only,
)
from domyn.agents.interfaces.cli.global_state import banner_is_due, touch_last_session
from domyn.agents.interfaces.cli.local_engine import (
    ALLOW_DOWNLOAD_ENV,
    ALLOW_DOWNLOAD_HELP,
    STOP_ENGINE_ENV,
    STOP_ENGINE_HELP,
    LocalEnginePolicy,
    prepare_local_providers,
    stopped_or_hint,
)
from domyn.agents.interfaces.cli.prompt import interactive_terminal
from domyn.agents.interfaces.cli.repl import APPLICATION_NAME, USER_ID, Repl
from domyn.agents.interfaces.cli.setup import run_setup
from domyn.agents.interfaces.cli.update_check import update_notice
from domyn.agents.llm.context_window import has_assumed_window
from domyn.agents.llm.engines import LocalEngineError
from domyn.agents.loader import load_application_from_config_new, load_from_file
from domyn.agents.logger import get_logger
from domyn.agents.resources.source_entries import combine_sources
from domyn.agents.skills import (
    AllSkillsSelector,
    IndexSelector,
    LocalDirSkillSource,
    SkillIndex,
    SkillQuery,
    SkillSelector,
    SkillsRuntime,
)
from domyn.agents.skills.external_files import missing_external_files
from domyn.agents.skills.integration import attach_skills
from domyn.agents.skills.layout import listed_path_is_linked
from domyn.agents.skills.sources import local_source_paths
from domyn.agents.tools.builtin.backends import (
    BackendUnavailableError,
    CommandBackend,
    is_docker_backend,
)

if TYPE_CHECKING:
    from domyn.agents.tools.builtin.backends import DockerBackend

# markup=False for the whole session: nothing here writes rich's square-bracket
# tags, and everything here prints text from somewhere else — tool arguments, a
# model's reasoning, a path, a command's own usage line. With markup on, rich
# reads `[revoke <n> | clear]` as a tag and silently deletes it, which is how
# /help came to hide the usage of the one command that has one.
console = Console(markup=False)


def load_module_from_path(file_path: str) -> Any:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix not in (".py",):
        raise ValueError(f"Expected a .py file, got: {file_path}")

    spec = importlib.util.spec_from_file_location("user_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["user_module"] = module
    spec.loader.exec_module(module)
    return module


async def load_agent_from_yaml(file_path: str) -> Agent:
    """Load root agent from a YAML config file."""
    from domyn.agents.loader import load_application_from_file

    return await load_application_from_file(file_path)


def collect_all_agents(module: Any) -> dict[str, Agent]:
    """Collect all Agent instances from the module and its imports.

    Returns a dictionary mapping agent variable names to Agent instances.
    """
    agents: dict[str, Agent] = {}
    visited_modules: set[Any] = set()

    def _collect_from_module(mod: Any, mod_name: str = "") -> None:
        if mod in visited_modules or mod is None:
            return
        visited_modules.add(mod)

        for attr_name in dir(mod):
            if attr_name.startswith("_"):
                continue
            try:
                attr = getattr(mod, attr_name)
                if isinstance(attr, Agent):
                    full_name = f"{mod_name}.{attr_name}" if mod_name else attr_name
                    agents[full_name.lower()] = attr
                    get_logger().debug(f"discovered agent: {full_name}")
            except (AttributeError, ImportError):
                continue

        for attr_name in dir(mod):
            if attr_name.startswith("_"):
                continue
            try:
                attr = getattr(mod, attr_name)
                is_imported_module = inspect.ismodule(attr) and hasattr(attr, "__file__")
                if (
                    is_imported_module
                    and attr.__file__
                    and not attr.__file__.startswith("/usr/")
                    and not attr.__file__.startswith("/opt/")
                    and "site-packages" not in attr.__file__
                ):
                    _collect_from_module(attr, attr_name)
            except (AttributeError, ImportError):
                continue

    _collect_from_module(module)
    return agents


def find_root_agents(agents: dict[str, Agent]) -> dict[str, Agent]:
    """Find agents that are not sub_agents of any other agent."""
    child_agents = {id(sub_agent) for a in agents.values() for sub_agent in a.sub_agents}
    return {name: a for name, a in agents.items() if id(a) not in child_agents}


def find_main_agent(all_agents: dict[str, Agent], agent_name: str | None = None) -> Agent:
    """Find the main agent using dependency tree analysis.

    Priority:
    1. Exact match by --agent-name
    2. Root agent (not a sub_agent of any other)
    3. Name-based fallback ("main", "service", "customer")
    4. First agent found
    """
    if not all_agents:
        raise ValueError("No Agent instances found in the module or its imports")

    get_logger().debug(f"discovered {len(all_agents)} agent(s): {list(all_agents.keys())}")

    if agent_name:
        agent_name = agent_name.lower()
        if agent := all_agents.get(agent_name):
            return agent
        matches = [a for a in all_agents if a.endswith(f".{agent_name}") or a == agent_name]
        if matches:
            return all_agents[matches[0]]
        raise ValueError(f"Agent '{agent_name}' not found. Available: {list(all_agents.keys())}")

    root_agents = find_root_agents(all_agents)

    if not root_agents:
        typer.echo("No root agents found. Falling back to name-based detection.", err=True)
        for name, agent in all_agents.items():
            if any(k in name.lower() for k in ("main", "service", "customer")):
                return agent
        return next(iter(all_agents.values()))

    if len(root_agents) > 1:
        typer.echo(
            f"Multiple root agents found: {list(root_agents.keys())}. Using: {next(iter(root_agents))}",
            err=True,
        )

    return next(iter(root_agents.values()))


def apply_session_instructions(agent: Any) -> None:
    """Give the root agent this session's standing instructions — the same rule
    the skills follow, so only the root is touched and every sub-agent keeps
    exactly what its own definition declares.

    A ``local_dir`` source the agent declares keeps its paths, through
    `resolve_instruction_dirs`; ``./.domyn`` and ``./.agents`` are among them when
    setup turned autodiscovery on, and read from the folder the session starts in.
    An agent that declares none gets none. Any other kind of source is its
    author's and is kept as it is.
    """
    declared = getattr(agent, "standing_instructions", None)
    local = (
        local_source_paths(declared.source)
        if isinstance(declared, instructions.InstructionRuntime)
        else None
    )
    if isinstance(declared, instructions.InstructionRuntime) and local is not None:
        # A `resource` source over local folders is read as the folders it names, so
        # the same rules apply to it as to a `local_dir` one; the folders it walks
        # (its entries saying `walk: true`, a `local_dir` one's `.domyn` and
        # `.agents`) are walked still.
        source = declared.source
        walked_paths = getattr(source, "walked_paths", None)
        walked = walked_paths() if callable(walked_paths) else []
        paths = resolve_instruction_dirs(local, walked)
        # A copy, not an edit: the declared runtime may be shared with
        # another agent built from the same config.
        agent.standing_instructions = declared.model_copy(
            update={
                "source": instructions.LocalDirInstructionsSource.walking(
                    paths, [one for one in walked if one in paths]
                )
            }
        )


def build_skills_runtime(
    directories: list[Path] | None,
    *,
    expand_all: bool,
    index_sections: bool = False,
) -> SkillsRuntime | None:
    """Build a skills runtime, or ``None`` when there is nothing to load.

    Returning ``None`` rather than an empty runtime keeps the promise that an
    agent without skills behaves exactly as before.
    """
    directories = unique_paths(directories or [])

    if not directories:
        return None

    selector: SkillSelector = AllSkillsSelector() if expand_all else IndexSelector()
    return SkillsRuntime(
        source=LocalDirSkillSource(paths=directories),
        selector=selector,
        index_sections=index_sections,
    )


async def start_session(
    agent: Agent,
    theme: Theme,
    *,
    initial_prompt: str | None,
    verbose: bool,
    show_status: bool,
    config: dict[str, Any] | None = None,
    config_file: Path | None = None,
    resume: str | None = None,
    resuming: bool = False,
    run_command: str = "domyn run",
    reload: Callable[[], Awaitable[tuple[Agent, dict[str, Any]]]] | None = None,
    voice: bool = False,
    auto_approve: bool = False,
    single_turn: bool = False,
    steering: bool = True,
    extra_skills: tuple[Path, ...] = (),
    local_engine: LocalEnginePolicy | None = None,
) -> int:
    """Print the status line, then hand over to the REPL.

    A ``type: local`` provider is prepared first (its server found or started, the model
    downloaded when ``local_engine`` allows), and when the session ends the server is left
    running with a line saying how to stop it, or stopped on request.

    ``auto_approve``, ``single_turn`` and ``steering`` go to the `Repl` as they are:
    `domyn run-headless` turns the first two on and the third off.

    Skills and standing instructions are already on the agent (attached by the
    caller); they are read here only to say which are in play. The banner is drawn
    by the caller too, before anything else, so it appears even when the setup
    wizard has to run first — branding then belongs to the app, not to the happy
    path only.
    """
    # Before anything is said or asked: a configuration that runs commands in a
    # container backend cannot do its job without one, and finding that out at the first
    # command, after the user has typed a request, is the worse moment.
    if (refusal := await _unusable_backend(agent)) is not None:
        console.print(
            _refusal_text(refusal, config_file), style=theme.style("warning"), highlight=False
        )
        await agent.close()
        return 1
    for fallback in _fallbacks(agent):
        console.print(
            _fallback_text(fallback, config_file), style=theme.style("warning"), highlight=False
        )

    if _runs_from_home_in_a_container(agent):
        console.print(_home_text(config_file), style=theme.style("warning"), highlight=False)

    policy = local_engine or LocalEnginePolicy()
    try:
        local_servers = await prepare_local_providers(agent, console, theme, policy)
    except LocalEngineError as exc:
        console.print(f"  {exc}", style=theme.style("error"), highlight=False, markup=False)
        await agent.close()
        return 1
    try:
        return await _run_session(
            agent,
            theme,
            initial_prompt=initial_prompt,
            verbose=verbose,
            show_status=show_status,
            config=config,
            config_file=config_file,
            resume=resume,
            resuming=resuming,
            run_command=run_command,
            reload=reload,
            voice=voice,
            auto_approve=auto_approve,
            single_turn=single_turn,
            steering=steering,
            extra_skills=extra_skills,
            prepare_agent=functools.partial(
                prepare_local_providers, console=console, theme=theme, policy=policy
            ),
        )
    finally:
        stopped_or_hint(console, theme, local_servers, policy)


async def _run_session(
    agent: Agent,
    theme: Theme,
    *,
    initial_prompt: str | None,
    verbose: bool,
    show_status: bool,
    config: dict[str, Any] | None,
    config_file: Path | None,
    resume: str | None,
    resuming: bool,
    run_command: str,
    reload: Callable[[], Awaitable[tuple[Agent, dict[str, Any]]]] | None,
    voice: bool,
    auto_approve: bool,
    single_turn: bool,
    steering: bool,
    extra_skills: tuple[Path, ...],
    prepare_agent: Callable[[Any], Awaitable[object]],
) -> int:
    # Read once, for the status line and for the warning below: each listed skill file
    # is parsed here once and not once per use.
    index = await _startup_index(agent)
    if show_status:
        details = [agent.name]
        commands = _tools_status(agent)
        if commands:
            details.append(commands)
        skills = _skills_status(agent, index)
        if skills:
            details.append(skills)
        loaded_instructions = await instructions.load_declared(agent)
        if loaded_instructions:
            # Named, not counted. These files change how the agent behaves for the
            # whole session and may come from the folder it started in, so the one
            # moment to say which ones are in play is before the first message.
            details.append(", ".join(loaded_instructions.names))
        # Shift+Tab is said here because nothing else shows it while auto-approve
        # is off. Only where the editor runs: a pipe has no such key.
        keys = "  ·  shift+tab auto-approve" if interactive_terminal() else ""
        # Ctrl-V likewise: a terminal pastes text with Cmd+V, so pasting an image
        # is a key no one would guess. Only when the agent can look at one.
        if interactive_terminal() and agent.get_tool_by_name("read_image") is not None:
            keys += "  ·  Ctrl-V pastes an image"
        console.print(
            f"  {'  ·  '.join(details)}  ·  /help for commands{keys}  ·  Ctrl-C twice to quit\n",
            style=theme.style("meta"),
            highlight=False,
        )
        if _lacks_chosen_skills(config, config_file) and not extra_skills:
            console.print(
                "  No skills chosen: run `domyn setup` to pick the built-in ones.\n",
                style=theme.style("meta"),
                highlight=False,
            )

    # The CLI's own configuration: declared, else asked of the provider, else the
    # default. An explicit file is left to the runner, which asks per turn and
    # assumes nothing — as for any agent built outside the CLI.
    if config_file is not None and config_file.resolve() == config_path().resolve():
        provider = getattr(agent, "llm_provider", None)
        await apply_context_window(provider)
        if show_status and provider is not None and has_assumed_window(provider):
            console.print(
                f"  Context window not reported by the provider: {provider.context_window:,} "
                f"tokens assumed. Set `context_window` on the provider{_where(config_file)}, "
                "or an answer can be cut off at the model's limit.\n",
                style=theme.style("meta"),
                highlight=False,
                markup=False,
            )

    # Outside the status block: a listed skill that is not there is a warning, not
    # decoration, so `--no-banner` and a one-shot prompt still say it.
    missing = _missing_skills_warning(agent, index)
    if missing:
        console.print(missing, style=theme.style("warning"), highlight=False, markup=False)

    resumed = await _resolve_resume(theme, resume or "") if resuming else None
    if resuming and resumed is None:
        # Asked to continue something and there was nothing to continue: starting
        # a fresh conversation instead would silently discard the request.
        return 1

    repl = Repl(
        agent,
        console,
        theme,
        config=config,
        config_file=config_file,
        verbose=verbose,
        resumed=resumed,
        run_command=run_command,
        reload=reload,
        prepare_agent=prepare_agent,
        enable_steering=steering,
        auto_approve=auto_approve,
        single_turn=single_turn,
    )
    if resumed is not None:
        conversations.render_history(console, theme, resumed, verbose=verbose)
    if voice:
        await repl.toggle_voice()
    return await repl.run(initial_prompt)


def _builtin_bundles(agent: Any) -> list[Any]:
    """The built-in tool sets of the agent and of every sub-agent that has its own."""
    found: list[Any] = []
    seen: set[int] = set()

    def walk(one: Any) -> None:
        if id(one) in seen:
            return
        seen.add(id(one))
        found.extend(getattr(one, "builtin_tools", None) or [])
        for sub in getattr(one, "sub_agents", None) or []:
            walk(sub)

    walk(agent)
    return found


def _command_backends(agent: Any) -> list[CommandBackend]:
    """The command backends of the agent and of every sub-agent that has its own."""
    found: list[CommandBackend] = []
    for built in _builtin_bundles(agent):
        backend = getattr(built, "backend", None)
        if backend is not None and all(backend is not b for b in found):
            found.append(backend)
    return found


def _docker_backends(agent: Any) -> "list[DockerBackend]":
    return [b for b in _command_backends(agent) if is_docker_backend(b)]


async def _unusable_backend(agent: Any) -> BackendUnavailableError | None:
    """The first backend the configuration asks for that cannot be used, if any.

    An explicit ``backend: docker`` stops the session rather than falling back to
    running commands on this machine: someone who chose a container and gets none,
    without being told, has a boundary that is not there. ``backend: auto`` (the
    default) never fails ``check``: it falls back to this machine, which
    ``_fallbacks`` reports.
    """
    for backend in _docker_backends(agent):
        try:
            await backend.check()
        except BackendUnavailableError as exc:
            return exc
    return None


def _where(config_file: Path | None) -> str:
    return f" in {config_file}" if config_file is not None else ""


def _refusal_text(problem: BackendUnavailableError, config_file: Path | None) -> str:
    """What to tell someone whose Docker backend cannot start: both ways out are named, start
    Docker or run commands locally, and `domyn run` is run again."""
    lines = [
        f"\n  {problem.problem}",
        "  Shell commands in this configuration run in a Docker container, so it cannot start.",
    ]
    if problem.fix:
        lines.append(f"\n  To use Docker: {problem.fix} Then run `domyn run` again.")
    lines.append(
        "\n  To run commands on this machine instead (no container), "
        f"set `backend: local` in the cli tools bundle{_where(config_file)} "
        "(or `backend: auto` for an adaptive choice).\n"
        "  Then, run `domyn run` again."
    )
    return "\n".join(lines)


def _tools_status(agent: Any) -> str | None:
    """Where the agent's tools run, for the line under the banner: commands, files and
    the browser go together."""
    backends = _command_backends(agent)
    if not backends:
        return None
    return "tools: docker" if any(b.is_isolated for b in backends) else "tools: this machine"


def _fallbacks(agent: Any) -> list[BackendUnavailableError]:
    """Why each ``backend: auto`` backend that could not use Docker runs commands on this
    machine instead (``AutoBackend.fallback``)."""
    found = (getattr(backend, "fallback", None) for backend in _command_backends(agent))
    return [problem for problem in found if isinstance(problem, BackendUnavailableError)]


def _fallback_text(problem: BackendUnavailableError, config_file: Path | None) -> str:
    lines = [f"\n  {problem.problem} Commands run on this machine, not in a container."]
    if problem.fix:
        lines.append(f"  To run them in a container: {problem.fix} Then run `domyn run` again.")
    lines.append(
        "  To always run on this machine (and not see this): set `backend: local` "
        f"in the cli tools bundle{_where(config_file)}.\n"
    )
    return "\n".join(lines)


def _runs_from_home_in_a_container(agent: Any) -> bool:
    """Whether a container is in use with the user's home folder as its workspace."""
    home = Path.home().resolve()
    return any(
        b.is_isolated and getattr(b, "workspace_root", None) == home
        for b in _docker_backends(agent)
    )


def _home_text(config_file: Path | None) -> str:
    return (
        "\n  Running in a container from your home folder: its content is mounted, so extra"
        " permissions might be needed\n  for files to be readable. To avoid this, run from a"
        " less restricted folder. To run commands on this\n  machine instead, set"
        f" `backend: local` in the cli tools bundle{_where(config_file)}.\n"
    )


def _lacks_chosen_skills(config: dict[str, Any] | None, config_file: Path | None) -> bool:
    """Whether the saved configuration was never given a choice of skills.

    Only for the saved configuration: an agent file, or one named on the command
    line, declares its own skills (or none) and is not setup's to ask about. A
    configuration written before setup offered the choice has no ``skills`` entry,
    and with the package fallback gone it loads none of the built-in ones.
    """
    if not config or config_file is None or config_file != config_path():
        return False
    return not current_settings_from(config)[1].skills


_MISSING_SHOWN = 5


def _missing_skills_warning(agent: Agent, index: SkillIndex | None = None) -> str | None:
    """The warning for what the root agent's skills list names but is not there, or ``None``.

    Three things, all a check of what the config and ``--skills`` name. A ``--skills``
    path that is missing or a link is refused before the session starts
    (`run_command`), so of those only the ``external_files`` check applies here:

    * a listed **path** that goes through a symbolic link (`listed_path_is_linked`: the
      path itself, or for a relative one a folder on the way to it). The loader follows
      none, and would skip it without a word;
    * a listed **path** that does not exist. The loader skips it without a word, which
      would leave a stale relative entry — the folder was started from somewhere else, or
      the skill was deleted — looking like a skill that was never there. Not the
      ``.domyn/skills`` / ``.agents/skills`` autodiscovery entries, which are read from
      wherever domyn starts;
    * a listed **skill whose ``external_files``** are not there (``index`` is what the
      runtime loaded; without it this part is skipped).
    """
    runtime = getattr(agent, "skills", None)
    listed = local_source_paths(runtime.source) if isinstance(runtime, SkillsRuntime) else None
    if listed is None:
        return None

    lines: list[str] = []
    # Links first, so a broken one is named once, as a link: the loader follows none.
    linked = [path for path in listed if listed_path_is_linked(path.expanduser())]
    if linked:
        lines.append(
            "  Skills not loaded, the path is a symbolic link (links are not followed): "
            f"{_first_names(linked)}"
        )
    # The autodiscovery folders are read from wherever domyn starts, so their absence is normal.
    missing = [
        path
        for path in listed
        if path not in linked
        and not is_skill_autodiscovery(path)
        and not path.expanduser().exists()
    ]
    if missing:
        lines.append(f"  Skill not found: {_first_names(missing)}")
        relative = any(not path.expanduser().is_absolute() for path in missing)
        if relative:
            lines.append(
                f"  Relative paths are read from the folder domyn is started in ({Path.cwd()})."
            )
        lines.append(f"  Run `domyn setup`{' there' if relative else ''} to update the list.")

    lines.extend(_missing_external_files_lines(index))
    return "\n".join([*lines, ""]) if lines else None


def _first_names(paths: list[Path]) -> str:
    names = [path.as_posix() for path in paths[:_MISSING_SHOWN]]
    if len(paths) > _MISSING_SHOWN:
        names.append(f"and {len(paths) - _MISSING_SHOWN} more")
    return ", ".join(names)


def _missing_external_files_lines(index: SkillIndex | None) -> list[str]:
    """One line per listed skill whose ``external_files:`` are not all there."""
    if index is None:
        return []
    broken = [
        (skill.name, problems)
        for skill in index.skills
        if skill.path is not None and skill.requires.external_files
        if (problems := missing_external_files(skill.path, skill.requires.external_files))
    ]
    lines = [
        f"  Skill '{name}' needs files that are missing: {', '.join(problems)}"
        for name, problems in broken[:_MISSING_SHOWN]
    ]
    if len(broken) > _MISSING_SHOWN:
        lines.append(f"  and {len(broken) - _MISSING_SHOWN} more skills with missing files")
    return lines


def _skills_status(agent: Agent, index: SkillIndex | None) -> str | None:
    """What the status line says about skills; ``None`` when there are none or they cannot be read.

    The count, and whether the index is over its budget: the model then sees the
    skills in a shorter form, and the start of a session is the one moment that is
    said without being asked (``/skills`` says which). From the index `_startup_index`
    read once for the status line and the warnings.
    """
    runtime = getattr(agent, "skills", None)
    if index is None or not index.skills or not isinstance(runtime, SkillsRuntime):
        return None
    count = len(index.skills)
    status = f"{count} skill{'s' if count != 1 else ''}"
    layout = runtime.layout(index.skills)
    if layout.omitted:
        status += f" ({len(layout.omitted)} not listed, see /skills)"
    elif layout.tier == "names":
        status += " (by name only, see /skills)"
    elif layout.tier == "short":
        status += " (descriptions shortened, see /skills)"
    return status


async def _startup_index(agent: Agent) -> SkillIndex | None:
    """The root agent's skill index, for the startup status line and warnings.

    ``None`` when the agent has no skills or they cannot be read. Display and checks
    only: the runner loads the catalogue again at the top of every turn, and that is
    where an unreadable source or a required skill is dealt with — so a failure here
    must not stop the session from starting.
    """
    runtime = getattr(agent, "skills", None)
    if not isinstance(runtime, SkillsRuntime):
        return None
    try:
        return await runtime.index(SkillQuery(agent_name=agent.name))
    except Exception as exc:
        get_logger().warning(f"skills: cannot read the skills at startup: {type(exc).__name__}")
        get_logger().debug(f"skills: startup index detail: {exc}")
        return None


async def _resolve_resume(theme: Theme, resume: str) -> Any:
    """Turn ``--resume [id]`` into a conversation, or ``None`` with a reason said.

    Done before the REPL is built rather than inside it, so a bad id fails at
    the point the user typed it instead of one prompt later.
    """
    manager = conversations.build_manager()
    if resume:
        found = await conversations.find(manager, APPLICATION_NAME, USER_ID, resume)
        if found is None:
            console.print(
                f"  No conversation {resume}.  Run --resume with no id to choose one.",
                style=theme.style("warning"),
                highlight=False,
            )
        return found
    return conversations.pick(
        console, theme, await conversations.recent(manager, APPLICATION_NAME, USER_ID)
    )


def _project_of_conversation(conversation_id: str, theme: Theme) -> str | None:
    """The project holding ``conversation_id`` when the default history does not.

    The global history is asked first; only when it has no such conversation are the
    projects', in name order. Says which project is being used.
    """

    async def search() -> str | None:
        manager = conversations.build_manager()
        if await conversations.find(manager, APPLICATION_NAME, USER_ID, conversation_id):
            return None
        return await conversations.project_holding(APPLICATION_NAME, USER_ID, conversation_id)

    name = asyncio.run(search())
    if name is not None:
        console.print(
            f"  Conversation {conversation_id} is in project {name}: using it.",
            style=theme.style("meta"),
            highlight=False,
            markup=False,
        )
    return name


def _run_command_for(
    file: Path | None, agent_name: str | None, extra_skills: tuple[Path, ...] = ()
) -> str:
    """The command that opens this same agent again, for the resume hint.

    A conversation id alone is not enough for a session started from a file:
    `domyn run --resume <id>` would reopen it with the configured agent instead.
    Nor for one started with `--skills`: the folders are not saved anywhere, so
    without them the conversation would reopen without the skills it used.

    Paths are written with forward slashes: Windows takes them as well, and a
    backslash would make `shlex.quote` wrap every Windows path in quotes.
    """
    command = "domyn run"
    if file is not None:
        command += f" {shlex.quote(file.as_posix())}"
        if agent_name:
            command += f" --agent-name {shlex.quote(agent_name)}"
    for path in extra_skills:
        command += f" --skills {shlex.quote(path.as_posix())}"
    return command


def _looks_like_agent_file(value: Path) -> bool:
    """Whether a positional argument is meant as an agent file rather than a prompt."""
    # A part longer than the system's limit on a file name (255 bytes on macOS
    # and Linux) cannot be a file, so the value is a prompt. Checked here rather
    # than left to `exists()`: up to Python 3.13 it raises ENAMETOOLONG, from
    # 3.14 it answers False, and the suffix check below would then take a long
    # prompt ending in "main.py" for a file.
    if any(len(part.encode()) > 255 for part in value.parts):
        return False
    try:
        if value.exists():
            return True
    except OSError:
        return False
    return value.suffix.lower() in (".py", ".yaml", ".yml")


async def resolve_agent_from_file(
    path: Path, theme: Theme, *, allow_setup: bool, extra_skills: tuple[Path, ...] = ()
) -> tuple[Agent, dict[str, Any]] | None:
    """Load an agent from a ``ConfigurationV1`` YAML file, applying the skill
    directories its agents declare (``skills.source``) the same way regardless of
    whether the file is the saved default config or one named on the command line.

    ``allow_setup`` gates the interactive wizard — exclusive to the saved
    default config. A file the user named explicitly is a mistake to report
    if it's missing or incomplete, not something to interactively build.

    ``extra_skills`` are the ``--skills`` folders: the file tools reach them as they
    reach the ones the config declares.

    Returns ``None`` when the file can't be used, so the caller can exit
    quietly instead of raising at them.
    """

    raw = read_raw_config(path)

    if allow_setup and (raw is None or not is_configuration_v1_usable(raw)):
        if raw is None:
            console.print(
                f"  No agent file given and no configuration yet ({path}).",
                style=theme.style("meta"),
                highlight=False,
            )
        else:
            console.print(
                "  Configuration is incomplete.", style=theme.style("warning"), highlight=False
            )
        raw = run_setup(console, theme, raw)
        if raw is None or not is_configuration_v1_usable(raw):
            return None

    if raw is None:
        console.print(f"  Could not read {path}.", style=theme.style("error"), highlight=False)
        return None

    # The skill directories become reachable by the agent's built-in file
    # tools, so it can edit a skill it has been told about. Writing still
    # needs approval. Passed in rather than declared in the YAML — see
    # `ConfigurationV1.from_dict`'s `extra_workspace_roots`. The `--skills` folders
    # too, and here: the tools close over the workspace they are built with, so it
    # cannot be widened once the agent is loaded. Only when they will be loaded as
    # skills: a root with another kind of skill source ignores them.
    if not takes_extra_skills(raw):
        extra_skills = ()
    config_skill_dirs = skill_workspace_roots(raw)
    skill_dirs = unique_paths([*extra_skills, *config_skill_dirs])
    try:
        agent = await _load_session_file(path, skill_dirs)
    except (ValueError, FileNotFoundError) as exc:
        console.print(
            f"  Could not load {path}: {type(exc).__name__}: {exc}",
            style=theme.style("error"),
            highlight=False,
        )
        return None

    return agent, raw


async def _load_session_file(path: Path, skill_dirs: list[Path]) -> Agent:
    """The agent of the YAML file ``path``, its file tools reaching ``skill_dirs``, and
    the installed built-in skills read-only to them (`with_builtin_skills_read_only`)."""
    config = with_builtin_skills_read_only(load_from_file(str(path)), skill_dirs)
    return await load_application_from_config_new(
        config, extra_workspace_roots=[str(d) for d in skill_dirs]
    )


@dataclass(frozen=True)
class SessionOptions:
    """What the command line adds to the configuration's agent. Kept, so the agent can
    be rebuilt the same way when ``config.yaml`` changes mid-session.

    ``extra_skills`` (``--skills``) is read twice: by the loader, which builds the file
    tools able to reach those folders (`resolve_agent_from_file`, `load_session_agent`),
    and by `configure_session_agent`, which adds them to the skills loaded."""

    expand_skills: bool = False
    skill_sections: bool = False
    extra_skills: tuple[Path, ...] = ()
    local_engine: LocalEnginePolicy = field(default_factory=LocalEnginePolicy)
    """What a reload may do for a ``type: local`` provider (download, ...)."""


def configure_session_agent(
    agent: Any,
    options: SessionOptions,
    *,
    warn: Callable[[str], None] | None = None,
) -> Any:
    """Apply the session's options to the root agent: its skill paths, the `--skills`
    folders first, through `unique_paths` (a runtime built from them when it has none),
    the skill selector flags, and the standing instructions.
    The one place this happens, at startup and on every reload."""
    declared_skills = getattr(agent, "skills", None)
    existing_skills = declared_skills if isinstance(declared_skills, SkillsRuntime) else None
    updated_skill_runtime = existing_skills
    if existing_skills:
        local_skills = local_source_paths(existing_skills.source)
        if local_skills is not None:
            # A `resource` source over local folders becomes the folders it reads, so
            # the session treats it as it treats a `local_dir` one.
            skill_runtime_params: dict[str, LocalDirSkillSource | SkillSelector | bool] = {
                "source": LocalDirSkillSource(
                    paths=unique_paths([*options.extra_skills, *local_skills])
                )
            }
            if options.expand_skills:
                skill_runtime_params["selector"] = AllSkillsSelector()
            if options.skill_sections:
                skill_runtime_params["index_sections"] = True
            updated_skill_runtime = existing_skills.model_copy(update=skill_runtime_params)
        elif (
            options.expand_skills or options.skill_sections or options.extra_skills
        ) and warn is not None:
            # An agent can have only one type of skill source.
            warn(
                "The main agent already has a skill source that is not a local directory. "
                "--expand-skills, --skill-sections and --skills will be ignored."
            )
    elif options.extra_skills:
        updated_skill_runtime = build_skills_runtime(
            list(options.extra_skills),
            expand_all=options.expand_skills,
            index_sections=options.skill_sections,
        )

    if updated_skill_runtime:
        agent = attach_skills(agent, updated_skill_runtime)

    # Attached here rather than inside `start_session`: configuring the agent is part
    # of building it, and the session should be handed one that is already complete.
    # The files themselves are read by the runner per turn.
    apply_session_instructions(agent)
    return agent


async def load_session_agent(path: Path, options: SessionOptions) -> tuple[Agent, dict[str, Any]]:
    """Build the session's agent from the config file ``path`` as startup does, minus
    the setup wizard. For the REPL's reload when the file changes: raises when it
    cannot be read or loaded, and the session keeps the agent it has."""
    # Parsed here rather than through `read_raw_config`, which logs a warning of its
    # own: the session reports the failure, once, with where the YAML broke.
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        raise ValueError(f"not valid YAML{where}") from exc
    if not isinstance(raw, dict):
        raise ValueError("not a configuration: the top level is not a mapping")
    combine_sources(raw)
    if not is_configuration_v1_usable(raw):
        raise ValueError("incomplete: its agent has no usable model")
    extra_skills = options.extra_skills if takes_extra_skills(raw) else ()
    skill_dirs = unique_paths([*extra_skills, *skill_workspace_roots(raw)])
    agent = await _load_session_file(path, skill_dirs)
    # As `start_session` does for the CLI's own configuration: without it a reloaded
    # agent had neither the default window nor the `max_tokens` assigning it lowers.
    if path.resolve() == config_path().resolve():
        await apply_context_window(getattr(agent, "llm_provider", None))
    # A configuration that changed to (or still names) a local model: bind it to the
    # running server, which is found as it is. Raises with what to do, and the session
    # keeps the agent it has.
    await prepare_local_providers(
        agent, console, Theme.build(allow_animation=False), options.local_engine
    )
    return configure_session_agent(agent, options), raw


def run_command(
    file: Path | None = typer.Argument(
        None, help="Agent .py or .yaml file. Omit to use the saved configuration."
    ),
    prompt: str | None = typer.Argument(
        None, help="Optional first message. Omit it to open an interactive session."
    ),
    agent_name: str | None = typer.Option(
        None,
        "--agent-name",
        "-a",
        help="Variable name of the agent to run (auto-detected if omitted)",
    ),
    skills: list[Path] | None = typer.Option(
        None,
        "--skills",
        exists=True,
        help="Specify additional skill folders to load",
    ),
    expand_skills: bool = typer.Option(
        False,
        "--expand-skills",
        help="Load every skill body up front instead of on demand (costs more context)",
    ),
    skill_sections: bool = typer.Option(
        False,
        "--skill-sections",
        help="List each skill's sections in the index shown to the model (costs more context)",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show internal events (LLM, hooks, agent lifecycle)"
    ),
    no_banner: bool = typer.Option(False, "--no-banner", help="Skip the startup banner"),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Continue a past conversation: --resume <id>, or --resume alone to choose one",
    ),
    project: ProjectOption = None,
    voice: bool = typer.Option(
        False, "--voice", help="Talk instead of typing: hold space to speak (needs the audio extra)"
    ),
    allow_local_download: bool = typer.Option(
        False, "--allow-local-download", envvar=ALLOW_DOWNLOAD_ENV, help=ALLOW_DOWNLOAD_HELP
    ),
    stop_local_engine: bool = typer.Option(
        False, "--stop-local-engine", envvar=STOP_ENGINE_ENV, help=STOP_ENGINE_HELP
    ),
) -> None:
    """Run an agent interactively, or send it a single prompt.

    With no FILE, the agent comes from the saved configuration — and the setup
    wizard runs first if there is none, so a fresh install is usable immediately.
    """
    theme = Theme.build(allow_animation=not no_banner)
    config: dict[str, Any] | None = None
    config_file: Path | None = None
    # `domyn run "some question"` is what a user naturally types once FILE is
    # optional, and typer would bind that single argument to FILE. Treat a first
    # argument that is not an agent file as the prompt instead of failing with a
    # confusing "File not found".
    if file is not None and prompt is None and not _looks_like_agent_file(file):
        prompt, file = str(file), None

    if skills and file is not None and file.suffix.lower() not in (".yaml", ".yml"):
        console.print(
            "  --skills needs a YAML configuration",
            style=theme.style("error"),
            highlight=False,
        )
        raise typer.Exit(1)

    linked = [path for path in skills or () if listed_path_is_linked(path.expanduser())]
    if linked:
        console.print(
            "  --skills does not follow symbolic links: "
            + ", ".join(path.as_posix() for path in linked),
            style=theme.style("error"),
            highlight=False,
        )
        raise typer.Exit(1)
    # `--resume` takes its id as the next word rather than as an option value.
    # Typer builds `is_flag` itself and mis-parses an option declared to take an
    # optional one: `--resume --no-banner` resolved the id to "--no-banner".
    # Reading the positional is also what the command already does to tell an
    # agent file from a prompt.
    resume_id: str | None = None
    if resume and prompt is not None:
        resume_id, prompt = prompt, None

    # An id kept in a project's history opens that project, whichever folder this
    # runs in; with an agent file the history is the default one.
    if project is None and resume_id is not None and file is None:
        project = _project_of_conversation(resume_id, theme)

    # Before anything reads a path: the config, the history `--resume` opens and the
    # default instructions all come from the project's folder.
    select_project(project, console, theme, runs_code=True)

    # A `--skills` folder becomes a root of the file tools, which read without asking.
    # One that holds the home folder, or overlaps a domyn home (credentials, approvals,
    # history), would open all of that to the agent: it is left out, with a warning, and
    # the session starts with the others. After `select_project`, since with `--project`
    # the active home is the project's folder. `GLOBAL_DIR` is read from the module so
    # the tests' redirect applies.
    home = Path.home().resolve()
    domyn_homes = sorted({cli_config.GLOBAL_DIR.expanduser().resolve(), home_dir().resolve()})
    safe_skills: list[Path] = []
    for path in skills or ():
        folder = path.expanduser().resolve()
        if folder == Path(folder.anchor) or folder == home or folder in home.parents:
            exposed: str | None = "it holds the whole home folder"
        else:
            exposed = next(
                (
                    f"it overlaps {domyn_home}, which holds credentials, approvals and history"
                    for domyn_home in domyn_homes
                    if domyn_home == folder
                    or domyn_home in folder.parents
                    or folder in domyn_home.parents
                ),
                None,
            )
        if exposed is None:
            safe_skills.append(path)
            continue
        console.print(
            f"  --skills {path.as_posix()} is not loaded: the agent's file tools could read"
            f" everything in it without asking, and {exposed}",
            style=theme.style("warning"),
            highlight=False,
        )
    skills = safe_skills

    # Drawn first, before the agent is even resolved: on a fresh install the next
    # thing on screen is the setup wizard, and starting that with no branding at
    # all makes the tool feel like it crashed into a form.
    # Skipped when a session, in any project or terminal, started or ended in the last
    # five minutes: it has just been seen. Decided before this session moves the clock.
    show_banner = not no_banner and banner_is_due()
    touch_last_session()
    if show_banner:
        # The project is the one thing on screen saying which configuration, keys and
        # history this session uses, so it sits under the logo with the version.
        selected = active_project()
        subtitle = Text(f"v{__version__}", style=theme.style("meta"))
        if selected is not None:
            # The name in the brand colour: easy to miss in a dim line, and the one
            # word that says which keys and history this session uses.
            subtitle.append("  ·  Project ", style=theme.style("meta"))
            subtitle.append(selected.name, style=theme.style("accent_bold"))
            subtitle.append(f" ({project_location(selected)})", style=theme.style("meta"))
        render_banner(console, theme, subtitle=subtitle, animate=True)
        notice = update_notice()
        if notice is not None:
            console.print(f"  {notice}", style=theme.style("warning"), highlight=False)

    # Every read on a terminal goes through the line editor, the setup wizard's
    # first field included, so it has to be there before anything is asked. A pipe
    # is read with input() and needs nothing.
    if interactive_terminal():
        install_cli_requirements_here()

    options = SessionOptions(
        expand_skills=expand_skills,
        skill_sections=skill_sections,
        extra_skills=tuple(skills or ()),
        local_engine=LocalEnginePolicy(
            allow_download=allow_local_download, stop_on_exit=stop_local_engine
        ),
    )
    try:
        if file is None:
            resolved = asyncio.run(
                resolve_agent_from_file(
                    config_path(), theme, allow_setup=True, extra_skills=options.extra_skills
                )
            )
            if resolved is None:
                raise typer.Exit(1)
            agent, config = resolved
            config_file = config_path()
        else:
            path = Path(file)
            if path.suffix in (".yaml", ".yml"):
                resolved = asyncio.run(
                    resolve_agent_from_file(
                        path, theme, allow_setup=False, extra_skills=options.extra_skills
                    )
                )
                if resolved is None:
                    raise typer.Exit(1)
                agent, config = resolved
                config_file = path
            else:
                module = load_module_from_path(str(path))
                all_agents = collect_all_agents(module)
                agent = find_main_agent(all_agents, agent_name)

        agent = configure_session_agent(
            agent,
            options,
            warn=lambda message: console.print(
                f"  Warning: {message}", style=theme.style("warning"), highlight=False
            ),
        )
        exit_code = asyncio.run(
            start_session(
                agent,
                theme,
                initial_prompt=prompt,
                verbose=verbose,
                show_status=not no_banner,
                config=config,
                config_file=config_file,
                resume=resume_id if resume else None,
                resuming=resume,
                run_command=_run_command_for(file, agent_name, options.extra_skills),
                # Rebuilt from the file whenever it changes, with the same options.
                reload=(
                    functools.partial(load_session_agent, config_file, options)
                    if config_file is not None
                    else None
                ),
                voice=voice,
                extra_skills=options.extra_skills,
                local_engine=options.local_engine,
            )
        )
        raise typer.Exit(exit_code)

    except typer.Exit:
        raise
    except Exception as e:
        typer.echo(f"Error running agent: {type(e).__name__}: {e}", err=True)
        sys.exit(1)
    finally:
        # The end of a session counts as an interaction too: a long one is not
        # "five minutes ago" because it started long before.
        touch_last_session()
