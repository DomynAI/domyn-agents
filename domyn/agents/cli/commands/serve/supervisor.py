"""Serving the spaces a ``--targets-file`` lists, and following its changes.

``TargetsSupervisor`` reads the file at startup and every ``POLL_SECONDS`` after:

* a space **added** is loaded, given its platform tools and connected, checked against
  the spaces already serving as the ones loaded at startup are checked against each
  other (``targets.py``). One that fails is reported and left out, the others carry on,
  and it is tried again when the file changes;
* a space **removed** stops taking turns: its new requests are refused, the turns it is
  running end as they would, and then the turns waiting for an approval are ended with
  an ``AGENT_END`` error, so the platform can tell their users. There is no time limit:
  a line every minute says how many turns are still running. Its connection is closed
  after that;
* a space whose fields **changed** is removed, and added again once its turns ended.

A file that cannot be read or is wrong after startup is reported and the spaces serving
go on as they are, until it is right again. At startup every mistake stops the process,
as a space that cannot be served does.

Loading a space sets the ``DOMYN_*`` variables to its values while its object is built
(``target_environment``), now while the other spaces serve: code of theirs that reads
the variables during a turn sees the new space's values for that moment.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as _e

from domyn.agents.cli.commands.serve.targets import (
    LoadedTarget,
    RelayTarget,
    ServedTarget,
    TargetSetupError,
    build_targets,
    describe_adapter,
)
from domyn.agents.cli.commands.serve.targets_file import (
    POLL_SECONDS,
    TargetDefaults,
    parse_targets,
    read_targets_file,
)
from domyn.agents.core import BaseEvent, ExecutionEventType
from domyn.agents.interfaces import EmitFn, EmitPriorityFn
from domyn.agents.logger import get_logger

logger = get_logger()

# How often a space being removed says how many turns it still waits for, in seconds.
REPORT_SECONDS = 60.0

# How long a space being removed waits for its connection to send its last events.
FLUSH_SECONDS = 10.0

REMOVED_CODE = "TargetRemoved"
_REFUSED = "this worker no longer serves this space"
_ENDED = "this worker stopped serving this space while the turn waited for an approval"


@dataclass(frozen=True, slots=True)
class _Parked:
    """A turn waiting for an approval: what its ending names, read when it started."""

    request_id: str
    author: str
    conversation_id: str
    interaction_id: str | None
    turn_id: str | None
    emit_priority: EmitPriorityFn


class RemovableAdapter:
    """An adapter that can be told its space is being removed.

    Until then it hands everything to the adapter it wraps, noting the turns that end on
    a question for the user (``TOOL_NEEDS_FEEDBACK``): they wait for an answer, which a
    removed space will not take. Once ``drain`` is called it refuses every turn,
    approvals included, waits for the running ones and ends those waiting.
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._removing = False
        self._parked: dict[str, _Parked] = {}

    @property
    def in_flight_count(self) -> int:
        return int(getattr(self.inner, "in_flight_count", 0))

    @property
    def waiting_count(self) -> int:
        """How many turns wait for an approval."""
        return len(self._parked)

    async def invoke(
        self, event: BaseEvent, emit: EmitFn, emit_priority: EmitPriorityFn, **kwargs: Any
    ) -> None:
        conversation_id = event.conversation_id or event.event_id or ""
        if self._removing:
            await emit_priority(self._refusal(event))
            return
        # The request's ids, read now: the ending names the request, and later only the
        # question going out is seen (the runner also fills in the ids it lacks on this event).
        parked = _Parked(
            request_id=event.event_id or "",
            author=self._author(event),
            conversation_id=conversation_id,
            interaction_id=event.interaction_id,
            turn_id=event.turn_id,
            emit_priority=emit_priority,
        )

        # The adapter refuses a turn (WorkerBusy) from inside invoke, before it returns;
        # the turn itself emits nothing until invoke has returned.
        refused = False
        invoking = True

        async def noting_questions(sent: BaseEvent) -> None:
            nonlocal refused
            if invoking and sent.event_type == ExecutionEventType.ERROR_OCCURRED:
                refused = True
            if sent.event_type == ExecutionEventType.TOOL_NEEDS_FEEDBACK:
                self._parked[conversation_id] = parked
            await emit_priority(sent)

        before = self.in_flight_count
        try:
            await self.inner.invoke(event, emit, noting_questions, **kwargs)
        finally:
            invoking = False
        # A turn the adapter started is no longer the one that waited. One it refused,
        # or skipped, started nothing: the turn waiting still waits.
        if not refused and self.in_flight_count > before:
            self._parked.pop(conversation_id, None)

    def on_tool_response(self, event: BaseEvent) -> None:
        self.inner.on_tool_response(event)

    def on_cancel(self, event: BaseEvent) -> None:
        if event.conversation_id:
            self._parked.pop(event.conversation_id, None)
        self.inner.on_cancel(event)

    async def close(self) -> None:
        await self.inner.close()

    async def drain(
        self,
        report: Callable[[int], None],
        *,
        every: float = REPORT_SECONDS,
        tick: float = 0.2,
        send_seconds: float = FLUSH_SECONDS,
    ) -> int:
        """Refuse new turns, wait for the running ones, then end those waiting.

        *report* is called with the number still running every *every* seconds.
        Returns how many turns waiting for an approval were ended. Each ending is given
        *send_seconds* to be queued: a connection that is down with its queue full
        would otherwise hold the removal forever.
        """
        self._removing = True
        loop = asyncio.get_running_loop()
        next_report = loop.time() + every
        while self.in_flight_count:
            await asyncio.sleep(tick)
            if loop.time() >= next_report and self.in_flight_count:
                report(self.in_flight_count)
                next_report = loop.time() + every
        for parked in list(self._parked.values()):
            try:
                await asyncio.wait_for(parked.emit_priority(self._ended(parked)), send_seconds)
            except Exception as exc:
                logger.warning(f"could not end a turn waiting for approval: {type(exc).__name__}")
                logger.debug(f"ending a waiting turn failed, detail: {exc}")
        ended = len(self._parked)
        self._parked.clear()
        return ended

    def _author(self, event: BaseEvent) -> str:
        root = getattr(self.inner, "_root", None)
        return str(getattr(root, "name", None) or event.author or "")

    def _refusal(self, event: BaseEvent) -> BaseEvent:
        # Shaped as the adapters' own refusal (WorkerBusy): a fresh event id, the
        # request named in parent_event_id and metadata.
        request_id = event.event_id or ""
        return BaseEvent(
            event_type=ExecutionEventType.ERROR_OCCURRED,
            author=self._author(event),
            timestamp=_now(),
            interaction_id=event.interaction_id,
            parent_event_id=request_id or None,
            error_code=REMOVED_CODE,
            error_message=_REFUSED,
            metadata={"request_id": request_id},
        )

    @staticmethod
    def _ended(parked: _Parked) -> BaseEvent:
        return BaseEvent(
            event_type=ExecutionEventType.AGENT_END,
            author=parked.author,
            timestamp=_now(),
            interaction_id=parked.interaction_id,
            conversation_id=parked.conversation_id,
            turn_id=parked.turn_id,
            parent_event_id=parked.request_id or None,
            error_code=REMOVED_CODE,
            error_message=_ENDED,
            metadata={"request_id": parked.request_id},
        )


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


@dataclass(slots=True)
class _Space:
    """A space being served: what it was built from, its connection and its task."""

    served: ServedTarget
    adapter: RemovableAdapter
    channel: Any
    task: "asyncio.Task[None]"

    @property
    def target(self) -> RelayTarget:
        return self.served.target


@dataclass(slots=True)
class FixedChannel:
    """A channel served for the whole run beside the spaces: a chat channel of
    ``--channel multi``, with its adapter and what that was loaded from."""

    channel: Any
    adapter: Any
    # Run beside it for the whole run: the platform tool refresh of its adapter.
    beside: list[Awaitable[None]] = field(default_factory=list)


@dataclass(slots=True)
class _FileState:
    text: str | None = None
    targets: dict[str, RelayTarget] = field(default_factory=dict)
    # Targets that failed to start with this text: tried again once it changes.
    failed: set[RelayTarget] = field(default_factory=set)


class TargetsSupervisor:
    """Serves the spaces a targets file lists, and follows the file while it runs.

    *open_channel* opens the relay connection of a target; *background* gives the
    coroutines that run beside a served space for as long as it is served (its platform
    tool refresh). *fixed* are channels served for the whole run, and *fixed_loaded*
    what their adapter was loaded from, which every space is checked against.
    """

    def __init__(
        self,
        entrypoint: str,
        path: Path,
        *,
        defaults: TargetDefaults,
        api_key: str,
        max_concurrency: int,
        attach_new_tools: bool,
        open_channel: Callable[[RelayTarget], Any],
        background: Callable[[ServedTarget], list[Awaitable[None]]] | None = None,
        fixed: list[FixedChannel] | None = None,
        fixed_loaded: tuple[LoadedTarget, ...] = (),
        poll_seconds: float = POLL_SECONDS,
        console: Console | None = None,
        prepare: Callable[[Any], Awaitable[None]] | None = None,
    ) -> None:
        self._entrypoint = entrypoint
        self._path = path
        self._defaults = defaults
        self._api_key = api_key
        self._max_concurrency = max_concurrency
        self._attach_new_tools = attach_new_tools
        self._open_channel = open_channel
        self._background = background or (lambda _served: [])
        self._fixed = fixed or []
        self._fixed_loaded = fixed_loaded
        self._poll_seconds = poll_seconds
        self._console = console or Console()
        self._file = _FileState()
        self._running: dict[str, _Space] = {}
        # The spaces being removed, with the task removing each.
        self._removing: dict[str, tuple[_Space, asyncio.Task[None]]] = {}
        self._fixed_tasks: list[asyncio.Task[None]] = []
        self._closing: set[asyncio.Task[None]] = set()
        # Spaces whose task stopped on its own, with the loop time from which they are
        # started again: one poll after the stop, then after each start that fails,
        # until one works, as nothing about them changed in the file. Never at once:
        # a space failing as soon as it starts would be rebuilt over and over.
        self._restarting: dict[str, float] = {}
        self._warned: str | None = None
        self._prepare = prepare

    @property
    def serving(self) -> list[RelayTarget]:
        return [space.target for space in self._running.values()]

    @property
    def removing(self) -> list[str]:
        """The channels of the spaces being removed."""
        return list(self._removing)

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    async def start(self) -> list[ServedTarget]:
        """Read the file and start every space it lists, all or none.

        Raises ``TargetSetupError`` (or the error that stopped a space) when the file is
        wrong or a space cannot start: at startup, nothing is served half.
        """
        text = read_targets_file(self._path)
        targets = parse_targets(text, self._defaults, source=str(self._path))
        self._file = _FileState(text=text, targets={t.channel_id: t for t in targets})
        served = await build_targets(
            self._entrypoint,
            targets,
            api_key=self._api_key,
            max_concurrency=self._max_concurrency,
            attach_new_tools=self._attach_new_tools,
            loaded=self._fixed_loaded,
            prepare=self._prepare,
        )
        for one in served:
            self._serve(one)
        for fixed in self._fixed:
            self._fixed_tasks.append(
                asyncio.create_task(_serve_channel(fixed.channel, fixed.adapter, *fixed.beside))
            )
        return served

    async def run(self) -> None:
        """Serve until cancelled, following the file. ``start`` must have been called."""
        while True:
            watched = {space.task for space in self._running.values()} | set(self._fixed_tasks)
            if watched:
                done, _ = await asyncio.wait(
                    watched, timeout=self._poll_seconds, return_when=asyncio.FIRST_COMPLETED
                )
            else:
                done = set()
                await asyncio.sleep(self._poll_seconds)
            for task in done:
                self._ended(task)
            try:
                await self.reload()
            except Exception as exc:
                # Following the file must never stop the spaces already serving.
                logger.debug(f"reading the targets file failed, detail: {exc}")
                self._warn_once(
                    f"following {_e(str(self._path))} failed ({type(exc).__name__}); "
                    "the spaces served are left as they are.",
                    key=f"reload:{type(exc).__name__}",
                )

    async def close(self) -> None:
        """Stop everything at once, without waiting for any turn: the process is stopping."""
        spaces = [*self._running.values(), *(space for space, _ in self._removing.values())]
        tasks = [space.task for space in spaces]
        tasks += [task for _, task in self._removing.values()]
        tasks += self._fixed_tasks
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, *self._closing, return_exceptions=True)
        for space in spaces:
            # The server closes its adapter when it stops, but not if it was cancelled
            # before it ever ran. Closing twice is harmless.
            await _close_adapter(space.adapter)
            await _close(space.channel)
        self._running.clear()
        self._removing.clear()

    def _ended(self, task: "asyncio.Task[None]") -> None:
        """A task that stopped on its own: a fixed channel's stops the run, a space's is
        reported and started again by the next reload."""
        if task in self._fixed_tasks:
            if not task.cancelled() and task.exception() is not None:
                raise task.exception()  # type: ignore[misc]
            raise TargetSetupError("a channel stopped serving")
        for channel_id, space in list(self._running.items()):
            if space.task is task:
                del self._running[channel_id]
                self._restarting[channel_id] = self._loop_time() + self._poll_seconds
                problem = (
                    type(task.exception()).__name__
                    if not task.cancelled() and task.exception() is not None
                    else "its connection ended"
                )
                self._say(
                    f"[yellow]space {_e(space.target.space_id)}[/yellow]: stopped ({problem}); "
                    "starting it again"
                )
                closing = asyncio.create_task(_close(space.channel))
                self._closing.add(closing)
                closing.add_done_callback(self._closing.discard)

    # ------------------------------------------------------------------
    # Following the file
    # ------------------------------------------------------------------

    async def reload(self) -> None:
        """Read the file and bring the spaces served in line with it."""
        self._read()
        wanted = self._file.targets
        for gone in self._restarting.keys() - wanted.keys():
            del self._restarting[gone]
        now = self._loop_time()
        for channel_id, space in list(self._running.items()):
            if wanted.get(channel_id) != space.target:
                self._remove(channel_id)
        for channel_id, target in wanted.items():
            if channel_id in self._running or channel_id in self._removing:
                continue
            if channel_id in self._restarting:
                if now < self._restarting[channel_id]:
                    continue
            elif target in self._file.failed:
                continue
            await self._add(target)

    def _read(self) -> None:
        try:
            text = read_targets_file(self._path)
        except TargetSetupError as exc:
            self._warn_once(_e(str(exc)), key=f"unreadable:{exc}")
            return
        if text == self._file.text:
            return
        try:
            targets = parse_targets(text, self._defaults, source=str(self._path))
        except TargetSetupError as exc:
            self._warn_once(f"{_e(str(exc))} The spaces served are left as they are.", key=text)
            return
        self._file = _FileState(text=text, targets={t.channel_id: t for t in targets})
        self._say(f"{_e(str(self._path))} changed: {len(targets)} space(s) listed")

    async def _add(self, target: RelayTarget) -> None:
        # The spaces being removed still run turns on their objects: a new space is
        # checked against them too.
        serving = [*self._running.values(), *(space for space, _ in self._removing.values())]
        loaded = (
            *self._fixed_loaded,
            *(s.served.loaded for s in serving if s.served.loaded is not None),
        )
        try:
            [served] = await build_targets(
                self._entrypoint,
                [target],
                api_key=self._api_key,
                max_concurrency=self._max_concurrency,
                attach_new_tools=self._attach_new_tools,
                loaded=loaded,
                fresh=True,
                prepare=self._prepare,
            )
        except Exception as exc:
            self._not_started(target, exc)
            return
        try:
            self._serve(served)
        except Exception as exc:
            # Built and never served: nothing else will close it.
            await _close_adapter(served.adapter)
            self._not_started(target, exc)
            return
        self._restarting.pop(target.channel_id, None)
        self._say(
            f"[green]space {_e(target.space_id)}[/green]: serving "
            f"({_e(describe_adapter(served.adapter))}, {_e(target.describe())})"
        )

    def _not_started(self, target: RelayTarget, exc: Exception) -> None:
        reason = str(exc) if isinstance(exc, TargetSetupError) else _named(exc)
        logger.debug(f"starting space {target.space_id} failed, detail: {exc}")
        if target.channel_id in self._restarting:
            self._restarting[target.channel_id] = self._loop_time() + self._poll_seconds
            self._warn_once(
                f"space {_e(target.space_id)} ({_e(target.channel_id)}): not started again: "
                f"{_e(reason)}. It is tried again every {self._poll_seconds:g}s.",
                key=f"restart:{target.channel_id}:{reason}",
            )
            return
        self._file.failed.add(target)
        self._say(
            f"[red]space {_e(target.space_id)}[/red] ({_e(target.channel_id)}): not started: "
            f"{_e(reason)}. It is tried again when the file changes."
        )

    def _serve(self, served: ServedTarget) -> None:
        channel = self._open_channel(served.target)
        adapter = RemovableAdapter(served.adapter)
        task = asyncio.create_task(
            _serve_channel(channel, adapter, *self._background(served)),
            name=f"serve:{served.target.channel_id}",
        )
        self._running[served.target.channel_id] = _Space(
            served=served, adapter=adapter, channel=channel, task=task
        )

    def _remove(self, channel_id: str) -> None:
        space = self._running.pop(channel_id)
        target = space.target
        running = space.adapter.in_flight_count
        self._say(
            f"[yellow]space {_e(target.space_id)}[/yellow]: removed; "
            + (f"waiting for {running} running turn(s) to end" if running else "stopping")
        )

        def report(count: int) -> None:
            self._say(
                f"[yellow]space {_e(target.space_id)}[/yellow]: removed, still waiting for "
                f"{count} turn(s)"
            )

        async def retire() -> None:
            waiting = 0
            try:
                waiting = await space.adapter.drain(report)
                # What drain sent is only queued: the connection sends it, and closing
                # it drops what is still queued.
                await _flush(space.channel)
            except Exception as exc:
                logger.warning(f"removing space {target.space_id} failed: {type(exc).__name__}")
                logger.debug(f"removing space {target.space_id} failed, detail: {exc}")
            finally:
                # Whatever happened above: a server left running would keep the
                # channel's connection open beside the one a channel added back opens.
                space.task.cancel()
                await asyncio.gather(space.task, return_exceptions=True)
                await _close_adapter(space.adapter)
                await _close(space.channel)
                self._removing.pop(channel_id, None)
            ended = f", {waiting} turn(s) waiting for approval ended" if waiting else ""
            self._say(f"space {_e(target.space_id)}: stopped{ended}")

        self._removing[channel_id] = (
            space,
            asyncio.create_task(retire(), name=f"remove:{channel_id}"),
        )

    # ------------------------------------------------------------------

    @staticmethod
    def _loop_time() -> float:
        return asyncio.get_running_loop().time()

    def _warn_once(self, message: str, *, key: str) -> None:
        if self._warned == key:
            return
        self._warned = key
        self._say(f"[yellow]WARNING:[/yellow] {message}")

    def _say(self, message: str) -> None:
        self._console.print(message, soft_wrap=True)


async def _serve_channel(channel: Any, adapter: Any, *beside: Awaitable[None]) -> None:
    """Serve *channel* with *adapter*, running *beside* (the platform tool refresh) for
    exactly as long as the server runs, however it stops."""
    from domyn.agents.server import AgentServer

    tasks = [asyncio.ensure_future(work) for work in beside]
    try:
        await AgentServer(channel=channel, adapter=adapter).serve()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _close_adapter(adapter: Any) -> None:
    try:
        await adapter.close()
    except Exception as exc:
        logger.warning(f"closing an adapter failed: {type(exc).__name__}")
        logger.debug(f"closing an adapter failed, detail: {exc}")


async def _flush(channel: Any) -> None:
    """Wait, at most ``FLUSH_SECONDS``, for *channel* to send what it has queued."""
    flush = getattr(channel, "flush", None)
    if flush is None:
        return
    try:
        sent = await flush(FLUSH_SECONDS)
    except Exception as exc:
        logger.warning(f"flushing a relay connection failed: {type(exc).__name__}")
        logger.debug(f"flushing a relay connection failed, detail: {exc}")
        return
    if sent is False:
        logger.warning(
            f"a relay connection still had events to send after {FLUSH_SECONDS:g}s: dropped"
        )


async def _close(channel: Any) -> None:
    close = getattr(channel, "close", None)
    if close is None:
        return
    try:
        await close()
    except Exception as exc:
        logger.warning(f"closing a relay connection failed: {type(exc).__name__}")
        logger.debug(f"closing a relay connection failed, detail: {exc}")


def _named(exc: BaseException) -> str:
    from domyn.agents.integrations.domyn_platform_sdk import PlatformSDKNotInstalledError
    from domyn.agents.llm.engines.errors import LocalEngineError

    # Written for the person running the command, with no customer data: a local model
    # that cannot be prepared says what to do (`domyn engine stop`, a download to allow).
    if isinstance(exc, PlatformSDKNotInstalledError | LocalEngineError):
        return str(exc)
    return type(exc).__name__
