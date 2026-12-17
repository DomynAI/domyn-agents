"""The engine against a real llama.cpp and a real, tiny model, on whatever system this runs.

Everything else in ``tests/llm/engines`` drives a fake ``llama-server`` script, which cannot
be one on Windows and proves nothing about the release archives, the binary or the OS: this
is the one test that downloads the pinned llama.cpp build for the machine, a 1.2 MB model
(`stories260K`, the one llama.cpp's own CI uses), and runs the whole lifecycle with them.

Skipped unless ``DOMYN_REAL_ENGINE_TEST=1``: it needs the network, so the suite never does it
on its own. ``.github/workflows/local-engine-smoke.yml`` sets it on Linux, macOS and Windows,
nightly and on a pull request that touches the engine. By hand::

    DOMYN_REAL_ENGINE_TEST=1 uv run pytest tests/llm/engines/test_real_engine.py -n0 -s
"""

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from domyn.agents.llm import VLLMProvider
from domyn.agents.llm.base import LLMMessage
from domyn.agents.llm.engines import LocalEngine, LocalEngineError
from domyn.agents.llm.engines import local_engine as engine_module
from domyn.agents.llm.engines import server as srv
from domyn.agents.llm.engines.fit import FitPlan
from domyn.agents.llm.engines.hardware import detect
from domyn.agents.llm.engines.manifest import load_llama_cpp

from .fake_llama import free_port_range
from .tiny_model import TINY_CACHE_FLAGS, TINY_CONTEXT, TINY_FILE, guarded, real_only, tiny_model

pytestmark = real_only


def _chat(url: str) -> httpx.Response:
    return httpx.post(
        url,
        json={
            "model": "domyn-edge",
            "messages": [{"role": "user", "content": "Once upon a time"}],
            "max_tokens": 8,
            "temperature": 0,
        },
        timeout=120,
        trust_env=False,
    )


def test_the_pinned_build_for_this_machine_exists_upstream() -> None:
    """The asset the engine would download is still there: a release can be deleted."""
    hardware = detect()
    asset = load_llama_cpp().assets[hardware.asset_key]

    answer = httpx.head(asset.url, follow_redirects=True, timeout=60)

    assert answer.status_code == 200, f"{asset.name} for {hardware.asset_key}: {answer.status_code}"
    assert int(answer.headers["content-length"]) == asset.size


def test_a_real_server_is_installed_started_used_shared_and_stopped(tmp_path: Path) -> None:
    hardware = detect()
    print(f"\nthis machine: {hardware.asset_key} ({hardware.total_bytes // 2**20} MiB)")
    notices: list[str] = []
    engine = LocalEngine(
        engines_dir=tmp_path / "engines",
        models_dir=tmp_path / "models",
        model=tiny_model(),
        hardware=hardware,
        ports=free_port_range(),
    )

    def server_log() -> str:
        try:
            return engine.log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            return "(no log)"

    try:
        # 1. Download and unpack the real build and the model, check both, run the binary once.
        engine.install(quant="tiny", on_notice=notices.append)
        binary = engine.installed_engine()
        assert binary is not None and binary.is_file(), notices
        assert engine._model_present(TINY_FILE)

        # 2. Start it: detached, healthy, the context asked for, and a request answered.
        running = engine.ensure_running(
            quant="tiny", context=TINY_CONTEXT, allow_download=False, on_notice=notices.append
        )
        assert running.started_here and running.pid > 0, (notices, server_log())
        assert srv.healthy(running.port), server_log()
        props = httpx.get(f"http://127.0.0.1:{running.port}/props", timeout=30, trust_env=False)
        assert props.json()["default_generation_settings"]["n_ctx"] == TINY_CONTEXT
        reply = _chat(running.url)
        assert reply.status_code == 200, (reply.text, server_log())
        assert reply.json()["choices"][0]["message"]["content"] is not None

        # 3. The provider the sessions use reads it the same way.
        import asyncio

        provider = VLLMProvider(model_name="domyn-edge", url=running.url)
        answer = asyncio.run(provider.generate([LLMMessage(role="user", content="Hello")]))
        assert answer.content is not None

        # 4. Another engine (another session) finds it and uses it, starting nothing.
        again = LocalEngine(
            engines_dir=engine.engines_dir,
            models_dir=engine.models_dir,
            model=tiny_model(),
            hardware=hardware,
            ports=engine.ports,
        )
        shared = again.ensure_running(quant="tiny", context=TINY_CONTEXT)
        assert not shared.started_here
        assert (shared.pid, shared.port) == (running.pid, running.port)
        status = again.status()
        assert status.running and status.models == ["domyn-edge-tiny"]

        # 5. Stop it: the process ends, the port is free again, the state is forgotten.
        assert engine.stop() is True
        assert not srv.pid_alive(running.pid)
        assert not srv.healthy(running.port)
        assert engine.current() is None
        assert engine.stop() is False

        # 6. It starts again from what is installed, as a new process.
        restarted = engine.ensure_running(quant="tiny", context=TINY_CONTEXT)
        assert restarted.started_here and restarted.pid != running.pid, server_log()
        assert _chat(restarted.url).status_code == 200

        # 7. Remove stops it and deletes what was installed.
        removed = engine.remove()
        assert removed
        assert not srv.pid_alive(restarted.pid)
        assert not (engine.engines_dir / "llama.cpp").exists()
        assert not any(engine.models_dir.glob("domyn-edge-*"))
    except BaseException:
        print("--- notices:", notices)
        print("--- server log:", server_log())
        raise
    finally:
        engine.stop()


def test_the_provider_and_the_session_layer_run_on_a_real_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What `domyn run` does for a `type: local` provider, with a real server: the provider a
    configuration builds, the session's preparation (download, start), a request through the
    provider, a second session sharing the server, and `--stop-local-engine` stopping only a
    server the command started."""
    import asyncio
    import io
    from types import SimpleNamespace

    from rich.console import Console

    from domyn.agents.interfaces.cli import Theme
    from domyn.agents.interfaces.cli import local_engine as session_module
    from domyn.agents.interfaces.cli.local_engine import (
        LocalEnginePolicy,
        prepare_local_providers,
        stopped_or_hint,
    )
    from domyn.agents.llm import LocalProvider
    from domyn.agents.llm import local as local_module
    from domyn.agents.llm.engines import local_engine as engine_module

    # The provider checks its quant and window against the manifest, and the session builds
    # its own engine from it: the tiny one stands in for both. The folders are the suite's
    # temporary ones (tests/conftest.py), so no developer's install or server is touched.
    monkeypatch.setattr(local_module, "load_model", tiny_model)
    monkeypatch.setattr(engine_module, "load_model", tiny_model)
    # And on ports of its own: a developer's real server is on 19000-19099, and the session
    # helpers build their engine with the default range.
    monkeypatch.setattr(session_module, "LocalEngine", lambda: LocalEngine(ports=free_port_range()))
    engine = LocalEngine(ports=free_port_range())
    shown = io.StringIO()
    console = Console(file=shown, width=200)
    theme = Theme.build(allow_animation=False)

    def session(provider: LocalProvider) -> SimpleNamespace:
        return SimpleNamespace(llm_provider=provider, sub_agents=[])

    def server_log() -> str:
        try:
            return engine.log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            return "(no log)"

    try:
        # 1. The first session: nothing is installed, so it downloads and starts.
        first = LocalProvider(quant="tiny", context_window=TINY_CONTEXT)
        started = asyncio.run(
            prepare_local_providers(
                session(first), console, theme, LocalEnginePolicy(allow_download=True)
            )
        )
        assert [s.started_here for s in started] == [True], (shown.getvalue(), server_log())
        assert first.url == started[0].url and first.context_window == TINY_CONTEXT
        assert "Downloading" in shown.getvalue() and "Starting" in shown.getvalue()

        # 2. A request through the provider. A system message in the middle goes to the top.
        reply = asyncio.run(
            first.generate(
                [
                    LLMMessage(role="system", content="Be brief."),
                    LLMMessage(role="user", content="Once upon a time"),
                    LLMMessage(role="system", content="A late notice."),
                ]
            )
        )
        assert reply.content is not None, server_log()

        # 3. A second session finds the server and starts nothing.
        second = LocalProvider(quant="tiny", context_window=TINY_CONTEXT)
        shared = asyncio.run(
            prepare_local_providers(session(second), console, theme, LocalEnginePolicy())
        )
        assert [s.started_here for s in shared] == [False]
        assert shared[0].pid == started[0].pid and second.url == first.url

        # 4. `--stop-local-engine`: the session that found it leaves it running, and the one
        # that started it stops it.
        stop = LocalEnginePolicy(stop_on_exit=True)
        stopped_or_hint(console, theme, shared, stop)
        assert srv.healthy(started[0].port), "a server this session did not start was stopped"
        stopped_or_hint(console, theme, started, stop)
        assert not srv.pid_alive(started[0].pid) and not srv.healthy(started[0].port)
        assert "Domyn Edge stopped." in shown.getvalue()
    finally:
        engine.stop()


REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _only_small_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing here may download the real model: see `tiny_model.guarded`."""
    monkeypatch.setattr(engine_module, "download", guarded(engine_module.download))


@pytest.fixture(autouse=True)
def _tiny_model_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tiny model cannot hold a q8_0 cache: see `tiny_model.TINY_CACHE_FLAGS`."""
    monkeypatch.setattr(FitPlan, "cache_flags", TINY_CACHE_FLAGS)


@pytest.fixture(scope="module")
def real(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SimpleNamespace]:
    """A real llama.cpp and the tiny model, installed once into folders of their own, for the
    tests below, which start servers from them."""
    engines = tmp_path_factory.mktemp("real-engines")
    models = tmp_path_factory.mktemp("real-models")
    hardware = detect()

    def make(ports: range | None = None) -> LocalEngine:
        return LocalEngine(
            engines_dir=engines,
            models_dir=models,
            model=tiny_model(),
            hardware=hardware,
            ports=ports or free_port_range(),
        )

    with pytest.MonkeyPatch.context() as patch:
        # A llama-server of the machine's own must not stand in for the downloaded one.
        patch.setattr(engine_module, "on_path", lambda: None)
        patch.setattr(engine_module, "download", guarded(engine_module.download))
        make().install(quant="tiny")
        yield SimpleNamespace(engines=engines, models=models, make=make)
        with contextlib.suppress(LocalEngineError):
            make().stop()


def _kill(pid: int) -> None:
    """End a process the hard way, as a crash or an OOM kill does."""
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


class TestTwoProcessesAtOnce:
    def test_only_one_of_them_starts_the_server(
        self, real: SimpleNamespace, tmp_path: Path
    ) -> None:
        """The lock between processes (`fcntl` on POSIX, `msvcrt` on Windows), not only
        between threads of one: three sessions that start at the same moment load the model
        once, and all of them end up using the same server."""
        engine = real.make()
        ports = free_port_range()
        env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8"}
        workers = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tests.llm.engines.engine_worker",
                    str(real.engines),
                    str(real.models),
                    str(ports.start),
                    str(tmp_path),
                    str(number),
                ],
                cwd=tmp_path,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            for number in range(3)
        ]
        try:
            # Importing takes a few seconds: let them all get there, then start together.
            deadline = time.monotonic() + 180
            while len(list(tmp_path.glob("ready-*"))) < len(workers):
                died = [w for w in workers if w.poll() is not None]
                assert not died, died[0].communicate()[1]
                assert time.monotonic() < deadline, "the workers never got ready"
                time.sleep(0.05)
            (tmp_path / "go").write_text("1", encoding="utf-8")

            results = []
            for worker in workers:
                out, err = worker.communicate(timeout=300)
                assert worker.returncode == 0, err
                results.append(json.loads(out.strip().splitlines()[-1]))

            assert sorted(r["started_here"] for r in results) == [False, False, True], results
            assert len({r["pid"] for r in results}) == 1 and len({r["port"] for r in results}) == 1
            assert srv.healthy(results[0]["port"])
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
            engine.stop()


class TestWhatGoesWrongWithARealServer:
    def test_a_model_that_cannot_be_loaded_says_what_the_server_said(
        self, real: SimpleNamespace
    ) -> None:
        """Right size, wrong content: the file the engine takes for installed, the server
        refuses. The error carries the end of its log, not only where the log is."""
        engine = real.make()
        path = engine.model_path(TINY_FILE)
        original = path.read_bytes()
        path.write_bytes(bytes(len(original)))
        try:
            with pytest.raises(LocalEngineError) as raised:
                engine.ensure_running(quant="tiny", context=TINY_CONTEXT)

            message = str(raised.value)
            assert "exited while starting: " in message and "Its log is" in message, message
            assert engine.current() is None
        finally:
            path.write_bytes(original)
            engine.stop()

    def test_a_server_that_was_killed_is_started_again(self, real: SimpleNamespace) -> None:
        """A crash or an OOM kill leaves the state file behind, pointing at a dead process."""
        engine = real.make()
        try:
            first = engine.ensure_running(quant="tiny", context=TINY_CONTEXT)
            _kill(first.pid)
            deadline = time.monotonic() + 30
            while srv.pid_alive(first.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not srv.pid_alive(first.pid)

            second = engine.ensure_running(quant="tiny", context=TINY_CONTEXT)

            assert second.started_here and second.pid != first.pid
            assert _chat(second.url).status_code == 200
        finally:
            engine.stop()

    def test_a_port_someone_holds_is_not_taken(self, real: SimpleNamespace) -> None:
        ports = free_port_range()
        engine = real.make(ports)
        holder = socket.socket()
        if sys.platform != "win32":
            holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(("127.0.0.1", ports.start))
        holder.listen()
        try:
            running = engine.ensure_running(quant="tiny", context=TINY_CONTEXT)

            assert running.port != ports.start
            assert _chat(running.url).status_code == 200
        finally:
            holder.close()
            engine.stop()
