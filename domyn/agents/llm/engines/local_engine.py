"""Run Domyn Edge on this machine: find or install llama.cpp, fetch the model, start a server.

``LocalEngine`` is the one entry point; the modules beside it do the parts (``fit``
chooses what fits, ``transfer`` downloads, ``server`` runs the process). It is blocking,
for a caller to run in a thread, and it never asks anything itself: whoever calls it
passes ``allow_download`` and a ``confirm`` callback, so the REPL, a headless run and a
test each decide in their own way.

What it keeps, all under the machine's ``~/.domyn`` and never a project's folder:

* ``engines/llama.cpp/<build>-<variant>/`` the llama.cpp build it downloaded;
* ``engines/domyn-edge.json`` and ``.log`` the running server, and what it wrote;
* ``models/`` the GGUF files, one per quant.

One server per machine, shared and left running (see ``server``). A session that finds
it uses it as it is: no fit, no download. Started or found, it has to answer one real
request first (``server.check_answers``); one that fails is stopped.
"""

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from domyn.agents.llm.engines import server as srv
from domyn.agents.llm.engines.errors import LocalEngineError
from domyn.agents.llm.engines.fit import FitPlan, fit, smallest_requirement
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
    pid: int = 0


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

    def _model_present(self, file: ModelFile) -> bool:
        path = self.model_path(file)
        return path.is_file() and path.stat().st_size == file.size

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

    # -- the plan: what a start would download -----------------------------------------------

    def check_fits(self) -> FitPlan:
        """Whether the smallest setup fits this machine, from the operating system alone.

        The coarse check ``domyn setup`` and the start of ``domyn run`` make before any
        download. Raises ``DoesNotFitError`` saying what is needed and what there is."""
        hardware = self.hardware()
        self._require_memory(hardware)
        plan = fit(self.model, hardware.coarse_budget)
        if plan is None:
            needed = smallest_requirement(self.model)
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

    def pending_downloads(self, plan: FitPlan | None = None) -> list[Download]:
        """What a start would download, given the coarse fit: the engine and the model."""
        plan = plan or self.check_fits()
        pending = []
        if self.installed_engine() is None:
            pending.append(Download(f"llama.cpp b{self.llama_cpp.build}", self._asset().size))
        if not self._model_present(plan.file):
            pending.append(Download(f"Domyn Edge ({plan.file.quant})", plan.file.size))
        return pending

    def pending(self) -> list[Download]:
        """What a start would download right now: nothing when a server is running."""
        if self.current() is not None:
            return []
        return self.pending_downloads(self.check_fits())

    # -- starting ---------------------------------------------------------------------------

    def current(self) -> srv.ServerState | None:
        """The server this machine runs, or ``None``.

        Only the one the state file records, whose process is still alive and answers to
        the alias. A server found by scanning ports is never adopted: on a shared machine
        anyone can bind a port of the range and answer as ``domyn-edge``, and a session
        would send its conversation to it."""
        state = srv.read_state(self.state_file)
        if state is not None:
            found = srv.probe(state.port) if srv.pid_alive(state.pid) else None
            if found is not None and found.alias == state.alias:
                return state
            srv.remove_state(self.state_file)
        return None

    def ensure_running(
        self,
        *,
        allow_download: bool = False,
        confirm: Callable[[list[Download]], bool] | None = None,
        on_notice: Notice | None = None,
        on_progress: Progress | None = None,
        quant: str | None = None,
        max_context: int | None = None,
    ) -> RunningServer:
        """The Domyn Edge server, started if it is not running.

        Finds a running one first and uses it as it is. Otherwise: the coarse fit (before
        anything is downloaded), the engine, the precise fit, the model, the process.
        ``allow_download`` or a ``confirm`` that says yes lets it download; with neither,
        it raises ``DownloadNotAllowedError`` naming what is missing."""
        notice = on_notice or (lambda _message: None)
        with srv.file_lock(self.lock_file):
            state = self.current()
            if state is not None:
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
            return self._start(
                allow_download=allow_download,
                confirm=confirm,
                notice=notice,
                progress=on_progress,
                quant=quant,
                max_context=max_context,
            )

    def _start(
        self,
        *,
        allow_download: bool,
        confirm: Callable[[list[Download]], bool] | None,
        notice: Notice,
        progress: Progress | None,
        quant: str | None,
        max_context: int | None,
    ) -> RunningServer:
        hardware = self.hardware()
        self._require_memory(hardware)
        coarse = fit(self.model, hardware.coarse_budget, quant=quant, max_context=max_context)
        if coarse is None:
            needed = smallest_requirement(self.model, quant)
            raise DoesNotFitError(
                f"Domyn Edge needs about {human(needed)} of memory and this machine has "
                f"about {human(hardware.coarse_budget)} to give it. Run `domyn setup` to "
                "choose another model provider.",
                needed=needed,
                available=hardware.coarse_budget,
            )

        pending = self.pending_downloads(coarse)
        if pending:
            self._permit(pending, allow_download, confirm)

        binary = self._ensure_binary(notice, progress)
        plan = self._precise_fit(binary, quant, max_context)
        if plan is None:
            raise DoesNotFitError(
                "Domyn Edge does not fit in the memory free for it right now. "
                "Close other programs, or run `domyn setup` to choose another model provider."
            )
        path = self._ensure_model(plan.file, notice, progress)
        return self._launch(binary, plan, path, hardware, notice)

    @staticmethod
    def _permit(
        pending: list[Download],
        allow_download: bool,
        confirm: Callable[[list[Download]], bool] | None,
    ) -> None:
        if allow_download:
            return
        if confirm is not None:
            if confirm(pending):
                return
            raise DownloadNotAllowedError("Domyn Edge was not downloaded.")
        names = ", ".join(f"{item.what} ({human(item.size)})" for item in pending)
        raise DownloadNotAllowedError(
            f"Domyn Edge is not installed (missing: {names}). Run `domyn engine install`, "
            "or pass --allow-local-download."
        )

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
            raise LocalEngineError(
                f"the downloaded llama-server cannot run on this machine: {detail[:300]}."
                f"{srv.explain_start_failure(detail)}"
            )

    def _precise_fit(
        self, binary: Path, quant: str | None, max_context: int | None
    ) -> FitPlan | None:
        """The fit from what llama.cpp itself reports it can use, falling back to the coarse one."""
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
        return fit(self.model, budget, quant=quant, max_context=max_context)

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
        except srv.ServerError:
            srv.terminate(pid, grace=2.0)
            raise
        state = srv.ServerState(
            pid=pid,
            port=port,
            alias=ENGINE_NAME,
            build=build_of(binary) or self.llama_cpp.build,
            quant=plan.file.quant,
            context=plan.context,
            kv_type=plan.kv_type,
            variant=hardware.variant,
            model_path=str(path),
            idle_seconds=srv.IDLE_SECONDS,
            started_at=time.time(),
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
        on_notice: Notice | None = None,
        on_progress: Progress | None = None,
        quant: str | None = None,
    ) -> ModelFile:
        """Download the engine and the model that fit, start nothing. Explicit: no prompt."""
        notice = on_notice or (lambda _message: None)
        with srv.file_lock(self.lock_file):
            hardware = self.hardware()
            self._require_memory(hardware)
            plan = fit(self.model, hardware.coarse_budget, quant=quant)
            if plan is None:
                needed = smallest_requirement(self.model, quant)
                raise DoesNotFitError(
                    f"Domyn Edge needs about {human(needed)} of memory and this machine has "
                    f"about {human(hardware.coarse_budget)} to give it.",
                    needed=needed,
                    available=hardware.coarse_budget,
                )
            binary = self._ensure_binary(notice, on_progress)
            precise = self._precise_fit(binary, quant, None) or plan
            self._ensure_model(precise.file, notice, on_progress)
            return precise.file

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

    def stop(self) -> bool:
        """Stop the server. Whether one was running."""
        with srv.file_lock(self.lock_file):
            state = srv.read_state(self.state_file)
            port = state.port if state is not None else srv.find_running(ENGINE_NAME)
            stopped = False
            if state is not None and state.pid:
                stopped = srv.terminate(state.pid)
            elif port is not None:
                raise LocalEngineError(
                    f"a Domyn Edge server answers on port {port} but its process is not "
                    "recorded, so it cannot be stopped from here."
                )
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
