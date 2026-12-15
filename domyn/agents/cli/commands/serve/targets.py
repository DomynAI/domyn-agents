"""One agent per relay target, for ``domyn serve --channel relay|multi`` and ``domyn connect``.

A process given several relay targets (repeated ``--target``, or several ``relay``
entries under ``serve.channels``) used to build ONE agent and ONE adapter for all of
them, from the first target's space: every space saw the first space's platform tools,
a ``domyn`` model provider answered from whichever space the environment named, and a
cancel without a conversation, or one server stopping, reached every space's turns.

Each target now gets its own:

* **object**, loaded again for it: a YAML file is read again, a ``.py`` file or the
  module of a ``module:symbol`` is executed again, and a factory (a zero-argument
  callable, sync or async) is called again. While it loads, the ``DOMYN_SPACE_ID``,
  ``DOMYN_CHANNEL_ID``, ``DOMYN_BASE_URL`` and ``DOMYN_CONFIGURATION_ID`` variables name
  the target (``target_environment``), so a ``domyn`` provider that leaves them out, a
  ``${DOMYN_SPACE_ID}`` in the YAML and the module's own code all read the target's
  values. Targets are loaded one after the other, before anything is served, so nothing
  else reads the variables meanwhile;
* **platform tools**, fetched for its space, channel and configuration;
* **adapter**, with its own runner, conversations and pending tool calls.

Two things the loading cannot make separate are checked instead (``ensure_separate``):
an agent object reached from two targets' trees (an agent built in another module the
entrypoint imports, which is executed once) is refused with a message saying how to
fix it, and a ``DelegateTool`` shared that way is copied, since each adapter wires the
tools of its own tree to itself.

A LangGraph graph is loaded per target the same way, so the platform tools it fetches
while it is built (``get_platform_tools`` reads the ``DOMYN_*`` variables) are the
target's. Its tool calls all go through one relay, which sends each to the adapter
running the graph that made it (``InvocationCtx.platform_runtime``). What the loading
cannot make separate is refused: the same graph object for two targets, and platform
tools fetched for the first target only (in a module the entrypoint imports) or for
another channel than the target's.
"""

import asyncio
import contextlib
import importlib
import importlib.util
import inspect
import os
import sys
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from domyn.agents.logger import get_logger

logger = get_logger()

# The variables a target names while its object is loaded.
TARGET_VARIABLES = (
    "DOMYN_CHANNEL_ID",
    "DOMYN_SPACE_ID",
    "DOMYN_BASE_URL",
    "DOMYN_CONFIGURATION_ID",
)

_SERVE_MODULE = "_domyn_serve_module"


class TargetSetupError(Exception):
    """A target could not be set up. The message is written for the person running it."""


@dataclass(frozen=True, slots=True)
class RelayTarget:
    """One relay channel of one space, with what its agent is built from."""

    channel_id: str
    space_id: str
    base_url: str
    configuration_id: str | None = None

    def describe(self) -> str:
        return (
            f"channel-id: {self.channel_id}, space-id: {self.space_id}, "
            f"base-url: {self.base_url}, configuration-id: {self.configuration_id}"
        )


@dataclass(slots=True)
class LoadedTarget:
    """A target, the object loaded for it, and the channels whose platform tools were
    fetched while it loaded: what a target loaded later is checked against."""

    target: RelayTarget
    obj: Any
    fetched: list[str]


@dataclass(slots=True)
class ServedTarget:
    """A target and the adapter built for it."""

    target: RelayTarget
    adapter: Any
    loaded: LoadedTarget | None = None


def ensure_distinct(targets: list[RelayTarget]) -> None:
    """Refuse two targets on one channel: the relay would give each frame to both."""
    seen: set[str] = set()
    for target in targets:
        if target.channel_id in seen:
            raise TargetSetupError(
                f"channel '{target.channel_id}' is given twice; each target needs a channel of its own."
            )
        seen.add(target.channel_id)


@contextlib.contextmanager
def target_environment(target: RelayTarget) -> Iterator[None]:
    """Set the ``DOMYN_*`` variables to *target*'s values, and put them back after.

    A target without a configuration id unsets ``DOMYN_CONFIGURATION_ID``: the id
    belongs to a space, so another target's must not reach it.
    """
    values = {
        "DOMYN_CHANNEL_ID": target.channel_id,
        "DOMYN_SPACE_ID": target.space_id,
        "DOMYN_BASE_URL": target.base_url,
        "DOMYN_CONFIGURATION_ID": target.configuration_id,
    }
    previous = {name: os.environ.get(name) for name in TARGET_VARIABLES}
    try:
        for name, value in values.items():
            _set_variable(name, value)
        yield
    finally:
        for name, value in previous.items():
            _set_variable(name, value)


def _set_variable(name: str, value: str | None) -> None:
    if value:
        os.environ[name] = value
    else:
        os.environ.pop(name, None)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def split_symbol(entrypoint: str) -> tuple[str, str] | None:
    """``(module or file, symbol)`` for ``module:symbol`` or ``path/file.py:symbol``,
    ``None`` for a path alone.

    The part after the last ``:`` is a symbol only when it is one: Python names joined
    by dots. A Windows path has a ``:`` of its own, after its drive letter
    (``C:/agents/agent.yaml``), and is a path, not ``C`` and a symbol.
    """
    module_path, sep, symbol = entrypoint.rpartition(":")
    if not sep or not module_path or not all(part.isidentifier() for part in symbol.split(".")):
        return None
    return module_path, symbol


def load_symbol(entrypoint: str, *, fresh: bool = False) -> Any:
    """Load ``module:symbol`` or ``path/to/file.py:symbol``.

    A file is executed on every call. A module is imported once, as usual, unless
    *fresh*: it is then executed again into a new module object, so the objects it
    builds at import are new ones. The modules it imports are not executed again.
    """
    parts = split_symbol(entrypoint)
    if parts is None:
        raise ValueError(f"entrypoint must be 'module:symbol', got: {entrypoint!r}")
    module_path, symbol = parts

    if module_path.endswith(".py") or os.sep in module_path or "/" in module_path:
        abs_path = os.path.abspath(module_path)
        spec = importlib.util.spec_from_file_location(_SERVE_MODULE, abs_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module from path: {abs_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_SERVE_MODULE] = mod
        spec.loader.exec_module(mod)
    else:
        cwd = os.getcwd()
        if cwd not in sys.path:
            sys.path.insert(0, cwd)
        mod = _execute_again(module_path) if fresh else importlib.import_module(module_path)

    obj = mod
    for attr in symbol.split("."):
        obj = getattr(obj, attr)
    return obj


def _execute_again(module_name: str) -> Any:
    """Execute *module_name* into a new module object, leaving ``sys.modules`` as it was.

    The new module is in ``sys.modules`` while it runs, as during an import:
    ``dataclasses`` and ``pickle`` look a class's module up there.
    """
    importlib.import_module(module_name)  # its parent packages, imported as usual
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name!r}")
    mod = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if previous is not None:
            sys.modules[module_name] = previous
        else:
            sys.modules.pop(module_name, None)
    return mod


async def load_entrypoint(entrypoint: str, *, fresh: bool = False) -> Any:
    """The object *entrypoint* names: a YAML file's root agent, a ``.py`` file's main
    agent, or the symbol of ``module:symbol``; a factory is called (and awaited).

    The user's Python code (the module and a factory) runs in a worker thread, with no
    event loop: it ran before the serving loop existed, and code that calls
    ``asyncio.run`` while it is imported, as a module building its agent from a YAML
    file does, must keep working.
    """
    from domyn.agents.cli.commands.run.command import (
        collect_all_agents,
        find_main_agent,
        load_agent_from_yaml,
        load_module_from_path,
    )

    path = Path(entrypoint)
    obj: Any
    try:
        if split_symbol(entrypoint) is not None:
            obj = await asyncio.to_thread(load_symbol, entrypoint, fresh=fresh)
        elif path.suffix in (".yaml", ".yml"):
            obj = await load_agent_from_yaml(str(path))
        else:
            obj = await asyncio.to_thread(
                lambda: find_main_agent(collect_all_agents(load_module_from_path(str(path))), None)
            )
    except Exception as exc:
        raise TargetSetupError(f"failed to load {entrypoint}: {exc}") from exc
    return await _call_factory(obj)


async def _call_factory(obj: Any) -> Any:
    """Call a factory: a callable that is neither an agent nor a graph."""
    from domyn.agents.agents import Agent

    if isinstance(obj, Agent) or hasattr(obj, "ainvoke") or not callable(obj):
        return obj
    try:
        built = await asyncio.to_thread(obj)
        if inspect.isawaitable(built):
            built = await built
    except Exception as exc:
        raise TargetSetupError(f"calling factory {obj!r} raised: {exc}") from exc
    return built


async def load_for_targets(entrypoint: str, targets: list[RelayTarget]) -> list[Any]:
    """Load *entrypoint* once per target, each with the target's variables set."""
    return [t.obj for t in await load_targets(entrypoint, targets)]


async def load_targets(
    entrypoint: str,
    targets: list[RelayTarget],
    *,
    loaded: tuple[LoadedTarget, ...] = (),
    fresh: bool = False,
) -> list[LoadedTarget]:
    """Load *entrypoint* once per target, each with the target's variables set.

    *loaded* are the targets already loaded, when targets are added while the process
    runs: what is loaded now is checked against them too. *fresh* executes the
    entrypoint again for the first target too, as for every target after it: a target
    added while the process runs must never get the object an earlier one was given,
    even when no other target is loaded any more.
    """
    from domyn.agents.integrations.domyn_platform_sdk import recording_tool_fetches

    new = []
    for index, target in enumerate(targets):
        with target_environment(target), recording_tool_fetches() as fetched:
            obj = await load_entrypoint(entrypoint, fresh=fresh or bool(loaded) or index > 0)
        new.append(LoadedTarget(target=target, obj=obj, fetched=fetched))
    every = [*loaded, *new]
    if len(every) > 1:
        ensure_separate([t.obj for t in new], existing=[t.obj for t in loaded])
        ensure_own_platform_tools(
            [t.obj for t in every],
            [t.target for t in every],
            [t.fetched for t in every],
            start=len(loaded),
        )
    return new


# ---------------------------------------------------------------------------
# Keeping targets apart
# ---------------------------------------------------------------------------


def _agent_tree(root: Any) -> list[Any]:
    """Every ``Agent`` reachable from *root* through ``sub_agents``, by identity."""
    from domyn.agents.agents import Agent

    found: list[Any] = []
    seen: set[int] = set()

    def walk(agent: Any) -> None:
        if not isinstance(agent, Agent) or id(agent) in seen:
            return
        seen.add(id(agent))
        found.append(agent)
        for sub in agent.sub_agents:
            walk(sub)

    walk(root)
    return found


_FIX = (
    "build it in the entrypoint's own file, or point the entrypoint at a function "
    "that builds and returns the agent."
)


_GRAPH_FIX = (
    "build the graph and fetch its platform tools in the entrypoint's own file, or point "
    "the entrypoint at a function that builds and returns the graph."
)


def ensure_own_platform_tools(
    objects: list[Any], targets: list[RelayTarget], fetches: list[list[str]], *, start: int = 0
) -> None:
    """Refuse a graph whose platform tools are not its target's.

    *fetches* holds, per target, the channels whose platform tools were fetched while
    it loaded. A graph's tools are bound into it when it is built, so they are its
    target's only when they were fetched then, for that target's channel. A graph that
    fetches none while it is built is not checked. Only the targets from *start* on are
    checked: those before are already serving, and were checked when they were loaded.
    """
    if not any(hasattr(obj, "ainvoke") for obj in objects):
        return
    first = targets[0]
    for target, fetched in list(zip(targets, fetches, strict=True))[start:]:
        other = next((channel for channel in fetched if channel != target.channel_id), None)
        if other is not None:
            raise TargetSetupError(
                f"the graph loaded for channel {target.channel_id} fetched the platform "
                f"tools of channel {other or '(none)'}: leave channel_id out of "
                "get_platform_tools, so that it reads DOMYN_CHANNEL_ID, which names each "
                "target while it is loaded."
            )
        if fetches[0] and not fetched:
            raise TargetSetupError(
                f"the graph's platform tools were fetched once, for channel "
                f"{first.channel_id}, and not again for channel {target.channel_id}: "
                f"they are probably fetched in a module the entrypoint imports, which runs "
                f"once. {_GRAPH_FIX[0].upper()}{_GRAPH_FIX[1:]}"
            )


def ensure_separate(objects: list[Any], *, existing: list[Any] | None = None) -> None:
    """Refuse what would be shared between targets, and copy their delegate tools.

    A graph that is the same object for two targets is refused. An agent object in two
    targets' trees is refused: its tools, instruction and conversation state would be
    one for every space. So is a ``domyn`` model that names no space: it took the space
    of the target that built it. Every ``DelegateTool`` is copied into the tree that holds it,
    as each adapter wires its own tree's tools to itself, and a tool shared between two
    trees would send every call through the adapter that wired it last.

    *existing* are the objects of targets already serving: *objects* are checked against
    them, and only the trees of *objects* get copies, as the serving ones are wired.
    """
    from domyn.agents.llm.domyn import DomynProvider
    from domyn.agents.tools import DelegateTool

    # The test build_adapter uses for a graph.
    every = [*(existing or []), *objects]
    graphs = [obj for obj in every if hasattr(obj, "ainvoke")]
    if len({id(graph) for graph in graphs}) < len(graphs):
        raise TargetSetupError(
            "the LangGraph graph is the same object for two targets, so every space would "
            "share it and its platform tools. It is probably built in a module the "
            f"entrypoint imports, which runs once: {_GRAPH_FIX}"
        )

    owner: dict[int, int] = {}
    model_owner: dict[int, int] = {}
    copied_from = len(every) - len(objects)
    for index, root in enumerate(every):
        for agent in _agent_tree(root):
            first = owner.setdefault(id(agent), index)
            if first != index:
                raise TargetSetupError(
                    f"agent '{agent.name}' is the same object for two targets, so every "
                    "space would share it. It is probably built in a module the entrypoint "
                    f"imports, which runs once: {_FIX}"
                )
            model = agent.llm_provider
            space_of_its_own = isinstance(model, DomynProvider) and (
                "space_id" in model.model_fields_set
            )
            if (
                isinstance(model, DomynProvider)
                and not space_of_its_own
                and model_owner.setdefault(id(model), index) != index
            ):
                raise TargetSetupError(
                    f"the domyn model of agent '{agent.name}' is the same object for two "
                    f"targets, so every space would use the space of the first: {_FIX}"
                )
            if index >= copied_from:
                agent.tools = [
                    tool.model_copy() if isinstance(tool, DelegateTool) else tool
                    for tool in agent.tools
                ]


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def platform_catalog(target: RelayTarget, api_key: str) -> Any:
    """Where *target*'s platform tools are listed, named by its values alone.

    Built from the values given, the settings would fall back to the ``DOMYN_*``
    variables for an empty one, and a target with no configuration of its own would be
    asked about with the process's ``DOMYN_CONFIGURATION_ID``, another space's.
    """
    from domyn.agents.integrations.domyn_platform_sdk import PlatformSettings, default_catalog

    return default_catalog(
        PlatformSettings(
            api_key=api_key,
            space_id=target.space_id,
            channel_id=target.channel_id,
            base_url=target.base_url,
            configuration_id=target.configuration_id,
        )
    )


async def build_adapter(
    obj: Any,
    target: RelayTarget,
    *,
    api_key: str,
    max_concurrency: int,
    attach_new_tools: bool,
) -> Any:
    """The adapter serving *obj* on *target*, the agent's platform tools fetched for it."""
    from domyn.agents.agents import Agent

    if isinstance(obj, Agent):
        from domyn.agents.adapters import DomynAgentAdapter

        if api_key:
            from domyn.agents.integrations.domyn import populate_delegate_tool_schemas

            await populate_delegate_tool_schemas(
                root=obj,
                api_key=api_key,
                space_id=target.space_id,
                channel_id=target.channel_id,
                base_url=target.base_url,
                configuration_id=target.configuration_id,
                attach_new_tools=attach_new_tools,
                catalog=platform_catalog(target, api_key),
            )
        return DomynAgentAdapter(
            root=obj, application_name=obj.name, max_concurrency=max_concurrency
        )

    # Anything with `ainvoke`: a LangGraph compiled graph, or another LangChain Runnable.
    if hasattr(obj, "ainvoke"):
        try:
            from domyn.agents.adapters import LangGraphAdapter
            from domyn.agents.integrations.langgraph import get_default_relay
            from domyn.agents.integrations.langgraph.utils import get_input_mapper
        except ImportError as exc:
            raise TargetSetupError(
                "LangGraph integration not available. Install with: pip install 'domyn[langgraph]'"
            ) from exc
        return LangGraphAdapter(
            runnable=obj,
            input_mapper=get_input_mapper(obj),
            platform_relay=get_default_relay(),
            max_concurrency=max_concurrency,
        )

    raise TargetSetupError(
        f"cannot auto-detect adapter for {type(obj).__name__!r}. The symbol must be an "
        "Agent instance, a LangGraph compiled graph (has .ainvoke), or a function "
        "returning one."
    )


def describe_adapter(adapter: Any) -> str:
    root = getattr(adapter, "_root", None)
    name = getattr(root, "name", None)
    return f"{type(adapter).__name__} (agent={name!r})" if name else type(adapter).__name__


async def build_targets(
    entrypoint: str,
    targets: list[RelayTarget],
    *,
    api_key: str,
    max_concurrency: int,
    attach_new_tools: bool,
    loaded: tuple[LoadedTarget, ...] = (),
    fresh: bool = False,
    prepare: Callable[[Any], Awaitable[None]] | None = None,
) -> list[ServedTarget]:
    """Load *entrypoint* for every target and build each one's adapter.

    *loaded* and *fresh* are as for ``load_targets``. *prepare*, when given, is awaited
    on each loaded agent before its adapter is built: what an agent needs that loading
    it does not give (a local model's server).
    """
    ensure_distinct(targets)
    served = []
    for new in await load_targets(entrypoint, targets, loaded=loaded, fresh=fresh):
        if prepare is not None:
            await prepare(new.obj)
        adapter = await build_adapter(
            new.obj,
            new.target,
            api_key=api_key,
            max_concurrency=max_concurrency,
            attach_new_tools=attach_new_tools,
        )
        served.append(ServedTarget(target=new.target, adapter=adapter, loaded=new))
    return served
