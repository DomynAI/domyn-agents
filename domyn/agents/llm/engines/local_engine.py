"""Run Domyn Edge on this machine: find or install llama.cpp, fetch the model, start a server.

``LocalEngine`` is the one entry point; the modules beside it do the parts (``fit``
chooses what fits, ``transfer`` downloads, ``server`` runs the process). It is blocking,
for a caller to run in a thread, and it never asks anything itself: whoever calls it
asks the person first if it wants to, and passes ``allow_download``, so the REPL, a
headless run and a test each decide in their own way.

What it keeps, all under the machine's ``~/.domyn`` and never a project's folder:

* ``engines/llama.cpp/<build>-<variant>/`` the llama.cpp build it downloaded;
* ``engines/domyn-edge.json`` and ``.log`` the running server, and what it wrote;
* ``models/`` the GGUF files, one per quant, each with a ``.sha256`` marker beside it.

What to run is the caller's: a quant and a context, which ``domyn setup`` chose and the
configuration names, so a configuration runs the same on every machine. Nothing here
fits at start: ``recommend`` is what setup suggests, and a start
whose estimate exceeds the memory only warns, since llama.cpp is the one that knows.

One server per machine, shared and left running (see ``server``). A session that finds
it uses it when it runs the same quant with at least the context asked for (a larger
one with a warning, as it holds more memory than asked), and refuses any other. Started
or found, it has to answer one real request first (``server.check_answers``); one that
fails is stopped.
"""

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path

from domyn.agents.llm.engines import server as srv
from domyn.agents.llm.engines.errors import LocalEngineError
from domyn.agents.llm.engines.fit import (
    FitPlan,
    fit,
    headroom,
    need_bytes,
    smallest_requirement,
)
from domyn.agents.llm.engines.hardware import (
    Hardware,
    UnsupportedPlatformError,
    budget_from_devices,
    detect,
    parse_devices,
)
from domyn.agents.llm.engines.manifest import (
    GIB,
    EngineAsset,
    LlamaCpp,
    Model,
    ModelFile,
    load_llama_cpp,
    load_model,
)
from domyn.agents.llm.engines.transfer import (
    TransferError,
    download,
    extract_archive,
    find_binary,
)
from domyn.agents.logger import get_logger

ENGINE_NAME = "domyn-edge"
SERVER_BINARY = "llama-server"
_BUILD = re.compile(r"build (\d+)")

SETUP_HINT = "Run `domyn setup` to choose a smaller quant or context window."
"""What to do when the quant and context a configuration names do not run here."""

Notice = Callable[[str], None]
Progress = Callable[[str, int, int], None]
"""``(what, bytes_done, bytes_total)``."""


class DoesNotFitError(LocalEngineError):
    def __init__(self, message: str, *, needed: int | None = None, available: int | None = None):
        super().__init__(message)
        self.needed = needed
        self.available = available


class DownloadNotAllowedError(LocalEngineError):
    """Something has to be downloaded and nobody said it may be."""


class ServerMismatchError(LocalEngineError):
    """A server runs with another quant, or a smaller context, than the one asked for. It
    is left running: it may be serving another session."""


@dataclass(frozen=True)
class Download:
    what: str
    size: int


@dataclass(frozen=True)
class RunningServer:
    url: str
    port: int
    alias: str
    context: int
    quant: str
    started_here: bool
    """Whether this call started the server, as opposed to finding it running."""
    pid: int
    """The server's process: what a session that started it may stop (``stop(only=...)``)."""


@dataclass
class EngineStatus:
    running: bool
    state: srv.ServerState | None = None
    sleeping: bool = False
    engines: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    engines_dir: Path | None = None
    models_dir: Path | None = None
    log: Path | None = None


def human(size: int) -> str:
    if size >= GIB:
        return f"{size / GIB:.1f} GiB"
    return f"{max(size // (1024 * 1024), 1)} MiB"


def on_path() -> str | None:
    """The ``llama-server`` on ``PATH``, if any. A function of its own so a test can say
    there is none without hiding programs from everything else in the process."""
    return shutil.which(SERVER_BINARY)


def build_of(binary: str | Path) -> int | None:
    """The llama.cpp build number of a ``llama-server``, or ``None`` when it will not say."""
    try:
        out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    found = _BUILD.search(out.stdout + out.stderr)
    return int(found.group(1)) if found else None


def default_models_dir() -> Path:
    # Looked up when asked, not bound at import, so tests can point it elsewhere. The real
    # `~/.domyn`, never the active project's folder (see `server.default_engines_dir`).
    return Path.home() / ".domyn" / "models"


class LocalEngine:
    STOP_PROBE_SECONDS = 10.0
    """How long ``stop`` waits for the recorded server to answer before it is not taken for
    ours: longer than a session's probe, as a server busy with a long answer is slow to."""

    def __init__(
        self,
        *,
        engines_dir: Path | None = None,
        models_dir: Path | None = None,
        model: Model | None = None,
        llama_cpp: LlamaCpp | None = None,
        hardware: Hardware | None = None,
        ports: range = srv.PORT_RANGE,
    ) -> None:
        self.engines_dir = (engines_dir or srv.default_engines_dir()).expanduser()
        self.models_dir = (models_dir or default_models_dir()).expanduser()
        self.ports = ports
        self.model = model or load_model()
        self.llama_cpp = llama_cpp or load_llama_cpp()
        self._hardware = hardware

    # -- what is on disk ------------------------------------------------------------------

    @property
    def state_file(self) -> Path:
        return srv.state_path(self.engines_dir, ENGINE_NAME)

    @property
    def log_file(self) -> Path:
        return srv.log_path(self.engines_dir, ENGINE_NAME)

    @property
    def lock_file(self) -> Path:
        return self.engines_dir / f"{ENGINE_NAME}.lock"

    def hardware(self) -> Hardware:
        if self._hardware is None:
            try:
                self._hardware = detect()
            except UnsupportedPlatformError as exc:
                raise LocalEngineError(f"Domyn Edge cannot run here: {exc}.") from exc
        return self._hardware

    def model_dir(self, file: ModelFile) -> Path:
        return self.models_dir / f"{self.model.id}-{file.quant}"

    def model_path(self, file: ModelFile) -> Path:
        return self.model_dir(file) / file.name

    def model_marker(self, file: ModelFile) -> Path:
        """Beside the model, the sha256 it was found to have: written once the file is known
        to be the one ``model.json`` pins, so a start never hashes gigabytes again."""
        path = self.model_path(file)
        return path.with_name(path.name + ".sha256")

    def _model_present(self, file: ModelFile) -> bool:
        """Whether the file ``model.json`` pins is on disk: the right size, and the checksum
        its marker records. A marker with another checksum, or none, is not the file this
        release pins (a new revision may keep the size), so it is downloaded again."""
        path = self.model_path(file)
        if not path.is_file() or path.stat().st_size != file.size:
            return False
        marker = self.model_marker(file)
        return marker.is_file() and marker.read_text(encoding="utf-8").strip() == file.sha256

    def installed_engine(self) -> Path | None:
        """The ``llama-server`` to use, or ``None`` when one has to be installed.

        The one on ``PATH`` when it is new enough for the model; else the build this
        package pins, under the engines folder."""
        found = on_path()
        if found:
            build = build_of(found)
            if build is not None and build >= max(
                self.model.min_llama_build, self.llama_cpp.min_build
            ):
                return Path(found)
        return self._downloaded_engine()

    def _engine_root(self, asset: EngineAsset) -> Path:
        return self.engines_dir / "llama.cpp" / f"b{self.llama_cpp.build}-{asset.key}"

    def _asset(self) -> EngineAsset:
        key = self.hardware().asset_key
        asset = self.llama_cpp.assets.get(key)
        if asset is None:
            raise LocalEngineError(f"no llama.cpp build is pinned for {key}.")
        return asset

    def _downloaded_engine(self) -> Path | None:
        root = self._engine_root(self._asset())
        return find_binary(root, SERVER_BINARY) if root.is_dir() else None

    # -- what to run: suggested here, chosen in `domyn setup` ---------------------------------

    def recommend(self, quant: str | None = None) -> FitPlan | None:
        """The best quant and context for this machine (the best context for ``quant`` when
        given), from the operating system alone, or ``None`` when nothing fits or the
        memory cannot be read. What setup suggests."""
        budget = self.hardware().coarse_budget
        if budget <= 0:
            return None
        return fit(self.model, budget, quant=quant)

    def plan(self, quant: str, context: int, budget: int = 0) -> FitPlan:
        """How ``quant`` at ``context`` runs, and what it is estimated to need."""
        file = self.model.file_for(quant)
        if file is None:
            known = ", ".join(f.quant for f in self.model.files)
            raise LocalEngineError(f"Domyn Edge has no {quant!r} quant (it has: {known}).")
        if not self.model.min_context <= context <= self.model.max_context:
            raise LocalEngineError(
                f"Domyn Edge takes a context window from {self.model.min_context} to "
                f"{self.model.max_context} tokens, not {context}."
            )
        return FitPlan(file, context, need_bytes(self.model, file, context), budget)

    def check_fits(self, quant: str | None = None) -> FitPlan:
        """``recommend``, raising ``DoesNotFitError`` with what is needed and what there is.

        For a caller with no quant and context of its own (``domyn engine``)."""
        hardware = self.hardware()
        self._require_memory(hardware)
        if quant is not None:
            self.plan(quant, self.model.min_context)  # an unknown quant is said as such
        plan = self.recommend(quant)
        if plan is None:
            needed = smallest_requirement(self.model, quant)
            raise DoesNotFitError(
                f"Domyn Edge needs about {human(needed)} of memory and this machine has "
                f"about {human(hardware.coarse_budget)} to give it.",
                needed=needed,
                available=hardware.coarse_budget,
            )
        return plan

    @staticmethod
    def _require_memory(hardware: Hardware) -> None:
        if hardware.total_bytes <= 0:
            raise LocalEngineError(
                "Could not read how much memory this machine has, so whether Domyn Edge "
                "fits cannot be told."
            )

    def pending_downloads(self, file: ModelFile) -> list[Download]:
        """What a start of ``file`` would download: the engine and the model."""
        pending = []
        if self.installed_engine() is None:
            pending.append(Download(f"llama.cpp b{self.llama_cpp.build}", self._asset().size))
        if not self._model_present(file):
            pending.append(Download(f"Domyn Edge ({file.quant})", file.size))
        return pending

    def pending(self, quant: str) -> list[Download]:
        """What a start of ``quant`` would download right now: nothing when a server is
        running, which is used or refused as it is (``ensure_running``)."""
        if self.current() is not None:
            return []
        return self.pending_downloads(self.plan(quant, self.model.min_context).file)

    # -- starting ---------------------------------------------------------------------------

    def current(self) -> srv.ServerState | None:
        """The server this machine runs, or ``None``.

        Only the one the state file records, whose process is still alive, this user's and
        started when the record says, and answers to the alias. A server found by scanning
        ports is never adopted: on a shared machine anyone can bind a port of the range and
        answer as ``domyn-edge``, and a session would send its conversation to it. The pid
        has to be the recorded process for the same reason: the record outlives a reboot,
        its pid can then name another process, another user's or one of this user's that is
        not the server, and the freed port anyone's server. The recorded process, still
        running, is the one holding the port."""
        state = srv.read_state(self.state_file)
        if state is not None:
            alive = srv.pid_alive(
                state.pid, started=state.process_started, identity=state.process_identity
            )
            found = srv.probe(state.port) if alive else None
            if found is not None and found.alias == state.alias:
                return state
            srv.remove_state(self.state_file)
        return None

    def ensure_running(
        self,
        *,
        quant: str,
        context: int,
        allow_download: bool = False,
        on_notice: Notice | None = None,
        on_warning: Notice | None = None,
        on_progress: Progress | None = None,
    ) -> RunningServer:
        """The Domyn Edge server running ``quant`` with at least ``context``, started if no
        server is running.

        A running one is used when it runs ``quant`` with ``context`` or more (more is said
        through ``on_warning``); any other raises ``ServerMismatchError``. Otherwise: the
        engine, the model, the process, with a warning when the estimate exceeds the
        memory. ``allow_download`` lets it download; without it, it raises
        ``DownloadNotAllowedError`` naming what is missing."""
        plan = self.plan(quant, context)
        notice = on_notice or (lambda _message: None)
        warn = on_warning or (lambda _message: None)
        with srv.file_lock(self.lock_file):
            state = self.current()
            if state is not None:
                # Used when it runs the same quant with at least the asked context. A larger
                # context is used, and said, as it holds more memory than asked.
                asked = f"{plan.file.quant}, {plan.context // 1024}k context"
                running = f"{state.quant}, {state.context // 1024}k context"
                if state.quant != plan.file.quant or state.context < plan.context:
                    raise ServerMismatchError(
                        f"Domyn Edge is already running with {running}, and this "
                        f"configuration asks for {asked}. Stop it with `domyn engine stop` "
                        "(ending any session using it), then run again."
                    )
                if state.context > plan.context:
                    held = need_bytes(self.model, plan.file, state.context)
                    warn(
                        f"Domyn Edge is already running with {state.context // 1024}k "
                        f"context; this configuration asks for {plan.context // 1024}k. Using "
                        f"it, but it holds about {human(held)} of memory instead of "
                        f"{human(plan.need_bytes)}. To run it at {plan.context // 1024}k: "
                        "`domyn engine stop`, then run again."
                    )
                # Answering /health is not answering requests: a server whose GPU ran out
                # of memory while loading (at its start, or reloading after it slept)
                # fails every one. It is stopped, so the next session starts a new one.
                try:
                    srv.check_answers(state.port, state.alias, self.log_file)
                except srv.ServerBusyError:
                    get_logger().warning(
                        "engine: the running server did not answer the check in time; "
                        "using it, as it may be busy with another session"
                    )
                except srv.ServerError as exc:
                    srv.terminate(state.pid)
                    srv.remove_state(self.state_file)
                    raise srv.ServerError(
                        f"The running Domyn Edge server was stopped: {exc} "
                        "Run again to start a new one."
                    ) from exc
                return RunningServer(
                    url=state.url,
                    port=state.port,
                    alias=state.alias,
                    context=state.context,
                    quant=state.quant,
                    started_here=False,
                    pid=state.pid,
                )
            # No server running: the engine, the model, the process.
            pending = self.pending_downloads(plan.file)
            if pending and not allow_download:
                names = ", ".join(f"{item.what} ({human(item.size)})" for item in pending)
                raise DownloadNotAllowedError(
                    f"Domyn Edge is not installed (missing: {names}). Run "
                    "`domyn engine install`, or pass --allow-local-download."
                )
            binary = self._ensure_binary(notice, on_progress)
            budget = self._budget(binary)
            if budget > 0 and plan.need_bytes + headroom(budget) > budget:
                warn(
                    f"Domyn Edge ({plan.file.quant}, {plan.context // 1024}k context) needs "
                    f"about {human(plan.need_bytes)} of memory and this machine has about "
                    f"{human(budget)} to give it. Starting anyway; if it is slow or fails, run "
                    "`domyn setup` to choose a smaller quant or context window."
                )
            path = self._ensure_model(plan.file, notice, on_progress)
            return self._launch(binary, plan, path, self.hardware(), notice)

    def _ensure_binary(self, notice: Notice, progress: Progress | None) -> Path:
        existing = self.installed_engine()
        if existing is not None:
            return existing
        asset = self._asset()
        root = self._engine_root(asset)
        notice(
            f"Downloading llama.cpp b{self.llama_cpp.build} ({human(asset.size)}) to "
            f"{root.parent}: only this once."
        )
        archive = self.engines_dir / "downloads" / asset.name
        try:
            download(
                asset.url,
                archive,
                size=asset.size,
                sha256=asset.sha256,
                on_progress=(lambda done, total: progress("llama.cpp", done, total))
                if progress
                else None,
            )
            extract_archive(archive, root)
        except TransferError as exc:
            raise LocalEngineError(str(exc)) from exc
        finally:
            archive.unlink(missing_ok=True)
        binary = find_binary(root, SERVER_BINARY)
        if binary is None:
            shutil.rmtree(root, ignore_errors=True)
            raise LocalEngineError("the llama.cpp download holds no llama-server.")
        if sys.platform != "win32":
            binary.chmod(binary.stat().st_mode | 0o111)
        self._check_runs(binary, root)
        return binary

    @staticmethod
    def _check_runs(binary: Path, root: Path) -> None:
        """A downloaded server that cannot even print its version (a shared library the
        system lacks) is said so now, with the library, not after a start that dies."""
        try:
            out = subprocess.run(
                [str(binary), "--version"], capture_output=True, text=True, timeout=60
            )
        except (OSError, subprocess.SubprocessError) as exc:
            shutil.rmtree(root, ignore_errors=True)
            raise LocalEngineError(
                f"the downloaded llama-server cannot be run here ({type(exc).__name__})."
            ) from exc
        if out.returncode != 0:
            detail = " | ".join((out.stderr or out.stdout).strip().splitlines()[-3:])
            said = detail[:300] or f"it exited with code {out.returncode}"
            raise LocalEngineError(
                f"the downloaded llama-server cannot run on this machine: {said}."
                f"{srv.explain_start_failure(detail, out.returncode)}"
            )

    def _budget(self, binary: Path) -> int:
        """The memory llama.cpp itself reports it can use, else the coarse budget; ``0`` when
        neither can be read. Only ever a warning: nothing is refused on it."""
        budget = None
        try:
            out = subprocess.run(
                [str(binary), "--list-devices"], capture_output=True, text=True, timeout=60
            )
            budget = budget_from_devices(parse_devices(out.stdout + out.stderr))
        except (OSError, subprocess.SubprocessError):
            get_logger().debug("engine: --list-devices failed; using the coarse budget")
        if budget is None:
            budget = self.hardware().coarse_budget
        return max(budget, 0)

    def _ensure_model(self, file: ModelFile, notice: Notice, progress: Progress | None) -> Path:
        path = self.model_path(file)
        if self._model_present(file):
            return path
        notice(
            f"Downloading Domyn Edge {file.quant} ({human(file.size)}) to "
            f"{self.model_dir(file)}: only this once."
        )
        try:
            download(
                self.model.file_url(file),
                path,
                size=file.size,
                sha256=file.sha256,
                on_progress=(lambda done, total: progress("Domyn Edge", done, total))
                if progress
                else None,
            )
        except TransferError as exc:
            raise LocalEngineError(str(exc)) from exc
        # download() checked the checksum: the marker says so to every later start.
        self.model_marker(file).write_text(file.sha256, encoding="utf-8")
        return path

    def command(
        self, binary: Path, plan: FitPlan, path: Path, port: int, hardware: Hardware
    ) -> list[str]:
        sampling = self.model.sampling
        flags = [
            str(binary),
            "-m", str(path),
            "--alias", ENGINE_NAME,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(plan.context),
            "-np", "1",
            "-fa", "on",
            "--jinja",
            "--temp", f"{sampling['temp']:g}",
            "--top-p", f"{sampling['top_p']:g}",
            "--top-k", f"{int(sampling['top_k'])}",
            "--min-p", f"{sampling['min_p']:g}",
            "--sleep-idle-seconds", str(srv.IDLE_SECONDS),
            "--no-webui",
            "--no-slots",
            # On by default: it changes what was not given to fit the memory free now.
            # What runs is what the configuration names, or the start fails and says so.
            "--fit", "off",
            *plan.cache_flags,
        ]  # fmt: skip
        if hardware.uses_gpu:
            flags += ["-ngl", "99"]
        return flags

    def _launch(
        self, binary: Path, plan: FitPlan, path: Path, hardware: Hardware, notice: Notice
    ) -> RunningServer:
        port = srv.pick_port(self.ports)
        command = self.command(binary, plan, path, port, hardware)
        env = os.environ.copy()
        if sys.platform.startswith("linux"):
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, [str(binary.parent), env.get("LD_LIBRARY_PATH")])
            )
        notice(
            f"Starting Domyn Edge ({plan.file.quant}, {plan.context // 1024}k context): "
            "it stays running after this session; `domyn engine stop` ends it."
        )
        pid = srv.spawn(command, self.log_file, env)
        try:
            srv.wait_until_healthy(port, pid, self.log_file)
            # Nobody else knows of this server yet (its state is written below), so a
            # timeout here is not another session's request: it fails the start too.
            srv.check_answers(port, ENGINE_NAME, self.log_file)
            started = srv.process_started(pid)
            identity = srv.process_identity(pid)
            if started is None:
                raise srv.ServerError(
                    f"the server stopped right after starting; its log is {self.log_file}"
                )
        except srv.ServerError as exc:
            srv.terminate(pid, grace=2.0)
            raise srv.ServerError(f"{exc} {SETUP_HINT}") from exc
        state = srv.ServerState(
            pid=pid,
            port=port,
            alias=ENGINE_NAME,
            build=build_of(binary) or self.llama_cpp.build,
            quant=plan.file.quant,
            context=plan.context,
            variant=hardware.variant,
            model_path=str(path),
            idle_seconds=srv.IDLE_SECONDS,
            started_at=time.time(),
            process_started=started,
            process_start_ticks=identity[0] if identity else None,
            boot_id=identity[1] if identity else None,
        )
        srv.write_state(self.state_file, state)
        return RunningServer(
            url=state.url,
            port=port,
            alias=ENGINE_NAME,
            context=plan.context,
            quant=plan.file.quant,
            started_here=True,
            pid=pid,
        )

    # -- installing without starting ---------------------------------------------------------

    def install(
        self,
        *,
        quant: str,
        on_notice: Notice | None = None,
        on_progress: Progress | None = None,
    ) -> ModelFile:
        """Download the engine and the ``quant`` file, start nothing. Explicit: no prompt."""
        file = self.plan(quant, self.model.min_context).file
        notice = on_notice or (lambda _message: None)
        with srv.file_lock(self.lock_file):
            self._ensure_binary(notice, on_progress)
            self._ensure_model(file, notice, on_progress)
            return file

    # -- status, stop, remove -----------------------------------------------------------------

    def status(self) -> EngineStatus:
        state = self.current()
        sleeping = False
        if state is not None:
            found = srv.probe(state.port)
            sleeping = bool(found and found.sleeping)
        engines_root = self.engines_dir / "llama.cpp"
        engines = sorted(p.name for p in engines_root.iterdir()) if engines_root.is_dir() else []
        models = (
            sorted(p.name for p in self.models_dir.glob(f"{self.model.id}-*") if p.is_dir())
            if self.models_dir.is_dir()
            else []
        )
        return EngineStatus(
            running=state is not None,
            state=state,
            sleeping=sleeping,
            engines=engines,
            models=models,
            engines_dir=self.engines_dir,
            models_dir=self.models_dir,
            log=self.log_file,
        )

    def stop(self, *, only: Collection[int] | None = None) -> bool:
        """Stop the recorded server. Whether one was stopped.

        Only a process shown to be the server is signalled: the recorded pid, alive, this
        user's and started when the record says, with the recorded port answering to the
        alias, as ``current()`` asks. The record outlives the server (a reboot, a crash) and
        its pid can be reused, so a record whose pid is gone, another user's or another
        process, or whose port is free is cleared and nothing is stopped. A port that is taken but does not answer as the server raises
        and keeps the record: it may be the server, hung, or something else.

        ``only``: the pids that may be stopped (a session stops the server it started and
        no other); a recorded server not among them is left running, record included."""
        with srv.file_lock(self.lock_file):
            state = srv.read_state(self.state_file)
            if state is None:
                port = srv.find_running(ENGINE_NAME, self.ports)
                if port is not None:
                    raise LocalEngineError(
                        f"a Domyn Edge server answers on port {port} but its process is not "
                        "recorded, so it cannot be stopped from here."
                    )
                return False
            if only is not None and state.pid not in only:
                return False
            if not state.pid or not srv.pid_alive(
                state.pid, started=state.process_started, identity=state.process_identity
            ):
                srv.remove_state(self.state_file)
                return False
            found = srv.probe(state.port, timeout=self.STOP_PROBE_SECONDS)
            if found is None or found.alias != state.alias:
                if srv.port_is_free(state.port):
                    # The server would be listening there: its pid now names another process.
                    srv.remove_state(self.state_file)
                    return False
                raise LocalEngineError(
                    f"the recorded Domyn Edge server (pid {state.pid}) does not answer on port "
                    f"{state.port}, so it was left alone. If that process is llama-server, stop "
                    f"it yourself. Its log is {self.log_file}"
                )
            stopped = srv.terminate(state.pid)
            srv.remove_state(self.state_file)
            return stopped

    def remove(self, *, keep_model: bool = False) -> list[Path]:
        """Stop the server and delete what this engine installed. The paths removed."""
        self.stop()
        removed = []
        targets = [self.engines_dir / "llama.cpp", self.engines_dir / "downloads"]
        if not keep_model:
            targets += (
                [p for p in self.models_dir.glob(f"{self.model.id}-*") if p.is_dir()]
                if self.models_dir.is_dir()
                else []
            )
        for target in targets:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
                removed.append(target)
        for leftover in (self.log_file, self.lock_file):
            leftover.unlink(missing_ok=True)
        return removed
