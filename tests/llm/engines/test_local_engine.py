"""``LocalEngine``: finding or installing the server, starting it with the quant and
context it is given, sharing it.

Driven with a fake ``llama-server`` (``fake_llama.py``) and a one-line model file, so the
real lifecycle runs — a process is started, outlives the call, is found by the next
engine, stopped — without a download or a model. A real model and server are checked by
hand (``plans/edge``), never by the suite.
"""

import contextlib
import dataclasses
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from domyn.agents.llm.engines import (
    DownloadNotAllowedError,
    LocalEngine,
    LocalEngineError,
    ServerMismatchError,
)
from domyn.agents.llm.engines import local_engine as le
from domyn.agents.llm.engines import server as srv
from domyn.agents.llm.engines.fit import fit
from domyn.agents.llm.engines.hardware import Hardware
from domyn.agents.llm.engines.manifest import GIB, MIB, ModelFile, load_model

from .fake_llama import free_port_range, write_fake_llama

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the fake server is a script")

MODEL_BYTES = b"gguf"
MAC = Hardware("macos", "arm64", False, 64 * GIB, "metal")
SMALL = 16384
"""The model's smallest context, what most tests run."""
RUN = {"quant": "q8_0", "context": SMALL}


def _tiny_model():
    q8 = ModelFile(
        name="domyn-edge-q8_0.gguf",
        quant="q8_0",
        size=len(MODEL_BYTES),
        sha256=hashlib.sha256(MODEL_BYTES).hexdigest(),
    )
    # Never on disk in these tests: a quant other than the running one.
    bf16 = dataclasses.replace(q8, name="domyn-edge-bf16.gguf", quant="bf16")
    return dataclasses.replace(load_model(), files=(q8, bf16))


@pytest.fixture
def engine(tmp_path: Path) -> LocalEngine:
    """An engine with the fake server installed where a download would put it and the
    model file in place: nothing to download."""
    built = LocalEngine(
        engines_dir=tmp_path / "engines",
        models_dir=tmp_path / "models",
        model=_tiny_model(),
        hardware=MAC,
        ports=free_port_range(),
    )
    write_fake_llama(built._engine_root(built._asset()) / "llama-b13304" / "llama-server")
    model = built.model_path(built.model.files[0])
    model.parent.mkdir(parents=True)
    model.write_bytes(MODEL_BYTES)
    built.model_marker(built.model.files[0]).write_text(built.model.files[0].sha256)
    return built


@pytest.fixture(autouse=True)
def _stop_servers(engine: LocalEngine):
    yield
    with contextlib.suppress(LocalEngineError):
        engine.stop()


def _record(*, pid: int, port: int, started: float | None = None) -> srv.ServerState:
    """A state file's record of a q8_0 server at ``pid`` and ``port``, started when ``pid``
    did unless ``started`` says otherwise."""
    if started is None:
        started = srv.process_started(pid) or 0.0
    return srv.ServerState(
        pid=pid, port=port, alias="domyn-edge", build=13304, quant="q8_0", context=SMALL,
        variant="metal", model_path="/m.gguf", idle_seconds=900, started_at=time.time(),
        process_started=started,
    )  # fmt: skip


def _wait_healthy(port: int) -> None:
    deadline = time.monotonic() + 10
    while not srv.healthy(port) and time.monotonic() < deadline:
        time.sleep(0.05)


class TestStartingTheServer:
    def test_it_is_started_detached_recorded_and_answers(self, engine: LocalEngine) -> None:
        notices: list[str] = []

        running = engine.ensure_running(**RUN, on_notice=notices.append)

        assert running.started_here and running.alias == "domyn-edge"
        assert running.port in free_port_range()
        assert running.url == f"http://127.0.0.1:{running.port}/v1/chat/completions"
        state = srv.read_state(engine.state_file)
        assert state is not None and state.pid == running.pid and state.port == running.port
        assert srv.healthy(running.port)
        assert any("stays running" in note for note in notices)

    def test_it_runs_exactly_the_quant_and_context_it_is_given(self, engine: LocalEngine) -> None:
        # The fake machine has room for far more: nothing is fitted at start.
        running = engine.ensure_running(quant="q8_0", context=65536)

        assert (running.quant, running.context) == ("q8_0", 65536)
        state = srv.read_state(engine.state_file)
        assert state is not None and state.context == 65536
        assert (state.build, state.variant, state.quant) == (13304, "metal", "q8_0")
        with urllib.request.urlopen(f"http://127.0.0.1:{running.port}/props") as response:
            props = json.load(response)
        assert props["default_generation_settings"]["n_ctx"] == 65536  # what the server says

    def test_the_command_has_the_flags_the_plan_says(self, engine: LocalEngine) -> None:
        plan = fit(engine.model, 20000 * MIB)
        assert plan is not None
        command = engine.command(Path("/x/llama-server"), plan, Path("/m.gguf"), 19050, MAC)

        joined = " ".join(command)
        for flag in (
            "--alias domyn-edge", "--host 127.0.0.1", "--port 19050", f"-c {plan.context}",
            "-np 1", "-fa on", "--jinja", "--sleep-idle-seconds 900", "--no-webui",
            "--no-slots", "--temp 1", "--top-p 0.95", "--top-k 20", "--min-p 0", "-ngl 99",
            "--fit off",
        ):  # fmt: skip
            assert flag in joined
        assert "--api-key" not in joined
        cpu = Hardware("linux", "x64", False, 64 * GIB, "cpu")
        assert "-ngl" not in engine.command(Path("/x"), plan, Path("/m"), 1, cpu)

    def test_a_second_engine_finds_the_server_the_first_left_running(
        self, engine: LocalEngine, tmp_path: Path
    ) -> None:
        first = engine.ensure_running(**RUN)
        again = LocalEngine(
            engines_dir=engine.engines_dir,
            models_dir=engine.models_dir,
            model=engine.model,
            hardware=MAC,
            ports=free_port_range(),
        )

        second = again.ensure_running(**RUN)

        assert not second.started_here
        assert (second.pid, second.port, second.context) == (first.pid, first.port, first.context)

    def test_reuse_needs_no_download_fit_or_engine(self, engine: LocalEngine) -> None:
        engine.ensure_running(**RUN)
        # Everything a start would need is gone, and a running server is still found.
        for path in (engine.engines_dir / "llama.cpp", engine.models_dir):
            import shutil

            shutil.rmtree(path)
        assert engine.pending("q8_0") == []
        assert engine.ensure_running(**RUN).started_here is False

    def test_two_starts_at_once_load_the_model_once(self, engine: LocalEngine) -> None:
        results: list[le.RunningServer] = []

        def start() -> None:
            results.append(engine.ensure_running(**RUN))

        threads = [threading.Thread(target=start) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sorted(r.started_here for r in results) == [False, False, True]
        assert len({r.pid for r in results}) == 1

    def test_a_server_that_died_is_started_again(self, engine: LocalEngine) -> None:
        first = engine.ensure_running(**RUN)
        srv.terminate(first.pid, grace=5)

        second = engine.ensure_running(**RUN)

        assert second.started_here and second.pid != first.pid

    def test_a_port_someone_else_holds_is_not_ours_and_not_adopted(
        self, engine: LocalEngine
    ) -> None:
        # No state file, and a server that answers as `domyn-edge` on a port of the range:
        # it may be anyone's, so nothing is sent to it. A new one starts on a free port.
        impostor = write_fake_llama(engine.engines_dir / "impostor" / "llama-server")
        port = engine.ports.start
        pid = srv.spawn(
            [str(impostor), "--port", str(port), "--alias", "domyn-edge", "-c", "1024"],
            engine.engines_dir / "impostor.log",
        )
        try:
            deadline = time.monotonic() + 10
            while not srv.healthy(port) and time.monotonic() < deadline:
                time.sleep(0.05)

            running = engine.ensure_running(**RUN)

            assert running.started_here and running.port != port
        finally:
            srv.terminate(pid, grace=5)

    def test_a_server_that_dies_while_starting_is_reported_with_its_log(
        self, engine: LocalEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = engine.command

        def crashing(*args, **kwargs):
            return [*real(*args, **kwargs), "--crash"]

        monkeypatch.setattr(engine, "command", crashing)

        with pytest.raises(LocalEngineError, match=r"exited while starting.*\.log.*domyn setup"):
            engine.ensure_running(**RUN)

        assert srv.read_state(engine.state_file) is None


class TestTheServerHasToAnswer:
    """A llama-server whose GPU ran out of memory while loading still answers /health and
    says "model loaded", then fails every request with "Compute error.". It is never used."""

    @pytest.fixture
    def answers(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """The file the fake server reads its answer from: ``error``, ``hang`` or absent."""
        path = tmp_path / "answer"
        monkeypatch.setenv("FAKE_LLAMA_ANSWER_FILE", str(path))
        return path

    def test_a_new_server_that_cannot_answer_is_stopped_and_not_recorded(
        self, engine: LocalEngine, answers: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answers.write_text("error", encoding="utf-8")
        started: list[int] = []
        real_spawn = srv.spawn

        def spawn(*args, **kwargs) -> int:
            started.append(real_spawn(*args, **kwargs))
            return started[-1]

        monkeypatch.setattr(srv, "spawn", spawn)

        with pytest.raises(srv.ServerError) as raised:
            engine.ensure_running(**RUN)

        message = str(raised.value)
        assert "Compute error." in message and "ran out of memory" in message
        assert str(engine.log_file) in message
        assert message.endswith(le.SETUP_HINT)
        assert srv.read_state(engine.state_file) is None
        assert started and not srv.pid_alive(started[0])

    def test_a_running_server_that_stopped_answering_is_stopped(
        self, engine: LocalEngine, answers: Path
    ) -> None:
        first = engine.ensure_running(**RUN)
        answers.write_text("error", encoding="utf-8")

        with pytest.raises(
            srv.ServerError, match=r"running Domyn Edge server was stopped.*Compute error"
        ):
            engine.ensure_running(**RUN)

        assert not srv.pid_alive(first.pid)
        assert srv.read_state(engine.state_file) is None
        answers.unlink()
        second = engine.ensure_running(**RUN)
        assert second.started_here and second.pid != first.pid

    def test_a_running_server_too_busy_to_answer_in_time_is_still_used(
        self, engine: LocalEngine, answers: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # One slot: another session's long answer keeps a healthy server from answering.
        first = engine.ensure_running(**RUN)
        answers.write_text("hang", encoding="utf-8")
        real_check = srv.check_answers
        monkeypatch.setattr(
            srv, "check_answers", lambda port, alias, log: real_check(port, alias, log, 0.3)
        )

        again = engine.ensure_running(**RUN)

        assert not again.started_here and again.pid == first.pid
        assert srv.pid_alive(first.pid)


class TestSharingTheServer:
    """A running server is used when it runs the quant asked for with at least the context
    asked for; a larger context is said, as it holds more memory than this configuration
    needs. Anything else is refused and left running: another session may be using it."""

    def test_the_same_quant_and_context_is_used_quietly(self, engine: LocalEngine) -> None:
        first = engine.ensure_running(**RUN)
        warnings: list[str] = []

        again = engine.ensure_running(**RUN, on_warning=warnings.append)

        assert not again.started_here and again.pid == first.pid
        assert warnings == []

    def test_a_larger_context_is_used_and_said(self, engine: LocalEngine) -> None:
        first = engine.ensure_running(quant="q8_0", context=32768)
        warnings: list[str] = []

        again = engine.ensure_running(**RUN, on_warning=warnings.append)

        assert not again.started_here and again.pid == first.pid
        assert again.context == 32768
        assert len(warnings) == 1
        assert "running with 32k context" in warnings[0] and "asks for 16k" in warnings[0]
        assert "GiB of memory instead of" in warnings[0]
        assert "domyn engine stop" in warnings[0]

    @pytest.mark.parametrize(
        ("quant", "context"), [("q8_0", 32768), ("bf16", SMALL)], ids=["smaller", "quant"]
    )
    def test_anything_else_is_refused_and_left_running(
        self, engine: LocalEngine, quant: str, context: int
    ) -> None:
        first = engine.ensure_running(**RUN)

        with pytest.raises(ServerMismatchError) as raised:
            engine.ensure_running(quant=quant, context=context)

        message = str(raised.value)
        assert "already running with q8_0, 16k context" in message
        assert f"asks for {quant}, {context // 1024}k context" in message
        assert "domyn engine stop" in message
        assert srv.pid_alive(first.pid) and engine.current() is not None

    @pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root owns every pid")
    def test_a_record_whose_pid_is_another_users_is_not_adopted(self, engine: LocalEngine) -> None:
        # After a reboot the recorded pid can name another user's process (pid 1, root's,
        # stands in for it), and anyone can serve the recorded port as `domyn-edge`.
        impostor = write_fake_llama(engine.engines_dir / "impostor" / "llama-server")
        port = engine.ports.start
        pid = srv.spawn(
            [str(impostor), "--port", str(port), "--alias", "domyn-edge"],
            engine.engines_dir / "i.log",
        )
        try:
            _wait_healthy(port)
            srv.write_state(engine.state_file, _record(pid=1, port=port))

            assert engine.current() is None
            assert not engine.state_file.exists()

            running = engine.ensure_running(**RUN)

            assert running.started_here and running.port != port
        finally:
            srv.terminate(pid, grace=5)

    def test_a_record_whose_pid_started_at_another_time_is_not_adopted_or_stopped(
        self, engine: LocalEngine
    ) -> None:
        # After a reboot the recorded pid can name a process of this user's that is not the
        # server (Windows reuses pids quickly), while anyone serves the recorded port.
        impostor = write_fake_llama(engine.engines_dir / "impostor" / "llama-server")
        port = engine.ports.start
        pid = srv.spawn(
            [str(impostor), "--port", str(port), "--alias", "domyn-edge"],
            engine.engines_dir / "i.log",
        )
        try:
            _wait_healthy(port)
            started = srv.process_started(pid)
            assert started is not None
            stale = _record(pid=pid, port=port, started=started - 3600)
            srv.write_state(engine.state_file, stale)

            assert engine.current() is None
            assert not engine.state_file.exists()

            srv.write_state(engine.state_file, stale)

            assert engine.stop() is False
            assert srv.pid_alive(pid)
            assert not engine.state_file.exists()

            running = engine.ensure_running(**RUN)

            assert running.started_here and running.port != port
        finally:
            srv.terminate(pid, grace=5)

    def test_a_record_written_before_start_times_were_recorded_is_not_adopted(
        self, engine: LocalEngine
    ) -> None:
        fake = write_fake_llama(engine.engines_dir / "old" / "llama-server")
        port = engine.ports.start
        pid = srv.spawn(
            [str(fake), "--port", str(port), "--alias", "domyn-edge"],
            engine.engines_dir / "o.log",
        )
        try:
            _wait_healthy(port)
            old = dataclasses.asdict(_record(pid=pid, port=port))
            del old["process_started"]
            engine.state_file.parent.mkdir(parents=True, exist_ok=True)
            engine.state_file.write_text(json.dumps(old), encoding="utf-8")

            assert engine.current() is None

            running = engine.ensure_running(**RUN)

            assert running.started_here and running.port != port
            assert srv.pid_alive(pid)
        finally:
            srv.terminate(pid, grace=5)


class TestWhatMayNotFit:
    def test_too_little_memory_warns_and_starts_anyway(self, engine: LocalEngine) -> None:
        # The OS says plenty; llama.cpp says almost nothing is free. Only llama.cpp decides.
        write_fake_llama(
            engine._engine_root(engine._asset()) / "llama-b13304" / "llama-server",
            memory_mib=300,
        )
        warnings: list[str] = []

        running = engine.ensure_running(**RUN, on_warning=warnings.append)

        assert running.started_here and running.context == SMALL
        assert len(warnings) == 1
        assert "needs about" in warnings[0] and "Starting anyway" in warnings[0]
        assert "domyn setup" in warnings[0]

    def test_enough_memory_warns_nothing(self, engine: LocalEngine) -> None:
        warnings: list[str] = []
        engine.ensure_running(**RUN, on_warning=warnings.append)
        assert warnings == []

    def test_an_unknown_quant_or_a_context_out_of_range_is_refused_before_anything(
        self, engine: LocalEngine
    ) -> None:
        with pytest.raises(LocalEngineError, match=r"no 'q2' quant \(it has: q8_0, bf16\)"):
            engine.ensure_running(quant="q2", context=SMALL)
        with pytest.raises(LocalEngineError, match="from 16384 to 262144 tokens, not 1024"):
            engine.ensure_running(quant="q8_0", context=1024)
        assert engine.current() is None

    def test_memory_that_cannot_be_read_is_said_not_guessed(self, engine: LocalEngine) -> None:
        engine._hardware = Hardware("macos", "arm64", False, 0, "metal")
        with pytest.raises(LocalEngineError, match="Could not read how much memory"):
            engine.check_fits()
        assert engine.recommend() is None

    def test_an_unsupported_machine_is_a_clear_error(self, tmp_path: Path, monkeypatch) -> None:
        from domyn.agents.llm.engines import hardware

        monkeypatch.setattr(hardware, "PLATFORM", "darwin")
        monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
        bare = LocalEngine(engines_dir=tmp_path / "e", models_dir=tmp_path / "m")
        with pytest.raises(LocalEngineError, match="Intel Macs"):
            bare.check_fits()


class TestWhatSetupSuggests:
    def test_the_recommendation_is_the_fit_for_the_memory(self, engine: LocalEngine) -> None:
        expected = fit(engine.model, MAC.coarse_budget)
        plan = engine.recommend()
        assert plan is not None and expected is not None
        assert (plan.file, plan.context) == (expected.file, expected.context)

    def test_a_quant_can_be_given_and_gets_the_best_context_for_it(
        self, engine: LocalEngine
    ) -> None:
        plan = engine.recommend("bf16")
        assert plan is not None and plan.file.quant == "bf16"

    def test_a_small_machine_has_no_recommendation_and_is_told_what_it_needs(
        self, engine: LocalEngine
    ) -> None:
        engine._hardware = Hardware("macos", "arm64", False, 4 * GIB, "metal")
        engine.model = load_model()

        assert engine.recommend() is None
        with pytest.raises(le.DoesNotFitError, match=r"needs about .* GiB") as raised:
            engine.check_fits()
        assert raised.value.needed and raised.value.available
        assert raised.value.needed > raised.value.available


class TestDownloads:
    @pytest.fixture
    def bare(self, tmp_path: Path) -> LocalEngine:
        """Nothing installed, nothing downloaded."""
        return LocalEngine(
            engines_dir=tmp_path / "e",
            models_dir=tmp_path / "m",
            model=_tiny_model(),
            hardware=MAC,
            ports=free_port_range(),
        )

    def test_what_a_start_would_download_is_named_with_sizes(self, bare: LocalEngine) -> None:
        pending = bare.pending("q8_0")
        assert [item.what.split()[0] for item in pending] == ["llama.cpp", "Domyn"]
        assert pending[0].size == bare._asset().size

    def test_nothing_is_downloaded_unless_someone_said_so(self, bare: LocalEngine) -> None:
        with pytest.raises(DownloadNotAllowedError) as raised:
            bare.ensure_running(**RUN)

        message = str(raised.value)
        assert "domyn engine install" in message and "--allow-local-download" in message
        assert "llama.cpp b13304" in message
        assert not (bare.engines_dir / "llama.cpp").exists()

    def test_allowed_it_goes_on_to_download(
        self, bare: LocalEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        downloaded: list[str] = []

        def fake_download(url: str, destination: Path, **_: object) -> Path:
            downloaded.append(url)
            raise le.TransferError("stopped for the test")

        monkeypatch.setattr(le, "download", fake_download)

        with pytest.raises(LocalEngineError, match="stopped for the test"):
            bare.ensure_running(**RUN, allow_download=True)

        assert downloaded and "ggml-org/llama.cpp" in downloaded[0]

    def test_a_missing_model_alone_is_what_is_asked_for(self, engine: LocalEngine) -> None:
        engine.model_path(engine.model.files[0]).unlink()
        assert [item.what for item in engine.pending("q8_0")] == ["Domyn Edge (q8_0)"]

    def test_install_fetches_and_starts_nothing(
        self, bare: LocalEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_download(url: str, destination: Path, **_: object) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.name.endswith(".gguf"):
                destination.write_bytes(MODEL_BYTES)
            return destination

        def fake_extract(archive: Path, destination: Path) -> None:
            write_fake_llama(destination / "llama-b13304" / "llama-server")

        monkeypatch.setattr(le, "download", fake_download)
        monkeypatch.setattr(le, "extract_archive", fake_extract)

        file = bare.install(quant="q8_0")

        assert file.quant == "q8_0" and bare._model_present(file)
        assert bare.installed_engine() is not None
        assert bare.current() is None
        assert not (bare.engines_dir / "downloads" / bare._asset().name).exists()
        assert bare.model_marker(file).read_text() == file.sha256


class TestTheModelIsKnownByItsChecksum:
    """The size says nothing of a new revision that keeps it: the checksum does, recorded
    in a marker beside the file once a download has checked it, so a start hashes nothing."""

    NEW_BYTES = b"GGUF"
    """Another model of the same size: what a new revision of the same quant may be."""

    def _new_revision(self, engine: LocalEngine) -> ModelFile:
        """``model.json`` of a later release: the same file name and size, another sha256."""
        old = engine.model.files[0]
        new = dataclasses.replace(old, sha256=hashlib.sha256(self.NEW_BYTES).hexdigest())
        engine.model = dataclasses.replace(engine.model, files=(new, *engine.model.files[1:]))
        return new

    def test_a_marker_with_the_pinned_checksum_is_the_model(self, engine: LocalEngine) -> None:
        assert engine._model_present(engine.model.files[0])

    def test_a_model_without_a_marker_is_downloaded_again(self, engine: LocalEngine) -> None:
        engine.model_marker(engine.model.files[0]).unlink()

        assert not engine._model_present(engine.model.files[0])
        assert [item.what for item in engine.pending("q8_0")] == ["Domyn Edge (q8_0)"]
        with pytest.raises(DownloadNotAllowedError):
            engine.ensure_running(**RUN)

    def test_a_new_revision_of_the_same_size_is_downloaded_once_allowed(
        self, engine: LocalEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        new = self._new_revision(engine)

        assert not engine._model_present(new)
        assert [item.what for item in engine.pending("q8_0")] == ["Domyn Edge (q8_0)"]
        with pytest.raises(DownloadNotAllowedError):
            engine.ensure_running(**RUN)

        downloaded: list[Path] = []

        def fake_download(url: str, destination: Path, **_: object) -> Path:
            downloaded.append(destination)
            destination.write_bytes(self.NEW_BYTES)
            return destination

        monkeypatch.setattr(le, "download", fake_download)
        engine.ensure_running(**RUN, allow_download=True)

        assert downloaded == [engine.model_path(new)]
        assert engine.model_marker(new).read_text() == new.sha256

    @pytest.mark.parametrize("marker", ["0" * 64, None], ids=["stale", "missing"])
    def test_a_right_file_without_its_marker_is_marked_again_without_fetching(
        self, engine: LocalEngine, marker: str | None
    ) -> None:
        """The process died between the download and the marker, or the model came from a
        version without markers: the real ``download()`` finds the file already right and
        returns without asking the network."""
        file = engine.model.files[0]
        if marker is None:
            engine.model_marker(file).unlink()
        else:
            engine.model_marker(file).write_text(marker)

        engine.ensure_running(**RUN, allow_download=True)

        assert engine.model_path(file).read_bytes() == MODEL_BYTES
        assert engine.model_marker(file).read_text() == file.sha256


class TestADownloadedBinaryThatCannotRun:
    def test_a_missing_shared_library_is_named_at_install_not_at_start(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bare = LocalEngine(
            engines_dir=tmp_path / "e", models_dir=tmp_path / "m",
            model=_tiny_model(), hardware=MAC, ports=free_port_range(),
        )  # fmt: skip

        def fake_extract(archive: Path, destination: Path) -> None:
            binary = destination / "llama-b13304" / "llama-server"
            binary.parent.mkdir(parents=True)
            binary.write_text(
                "#!/bin/sh\necho 'error while loading shared libraries: libgomp.so.1' >&2\nexit 127\n"
            )
            binary.chmod(0o755)

        monkeypatch.setattr(le, "download", lambda *a, **k: tmp_path / "a")
        monkeypatch.setattr(le, "extract_archive", fake_extract)

        with pytest.raises(LocalEngineError, match=r"cannot run on this machine.*libgomp1"):
            bare.install(quant="q8_0")

    def test_a_windows_binary_that_lacks_a_library_says_which_runtime_to_install(
        self, engine: LocalEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Said at install, from the exit code alone: that process prints nothing."""
        import subprocess

        monkeypatch.setattr(
            le.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a, 3221225781, stdout="", stderr=""),
        )

        with pytest.raises(LocalEngineError) as raised:
            engine._check_runs(Path("llama-server.exe"), engine.engines_dir)

        message = str(raised.value)
        assert "exited with code 3221225781" in message
        assert "Visual C++ Redistributable" in message

    def test_a_binary_that_runs_passes(self, engine: LocalEngine) -> None:
        binary = engine.installed_engine()
        assert binary is not None
        engine._check_runs(binary, binary.parent)


class TestTheEngineOnPath:
    def test_a_new_enough_one_is_used_and_an_old_one_is_not(
        self, engine: LocalEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        new = write_fake_llama(tmp_path / "new" / "llama-server", build=13000)
        old = write_fake_llama(tmp_path / "old" / "llama-server", build=12000)

        monkeypatch.setattr(le, "on_path", lambda: str(new))
        assert engine.installed_engine() == new

        monkeypatch.setattr(le, "on_path", lambda: str(old))
        assert engine.installed_engine() != old  # the pinned build under the engines folder

    def test_a_binary_that_will_not_say_its_build_is_not_trusted(self, tmp_path: Path) -> None:
        script = tmp_path / "llama-server"
        script.write_text("#!/bin/sh\nexit 1\n")
        script.chmod(0o755)
        assert le.build_of(script) is None
        assert le.build_of(tmp_path / "missing") is None


class TestStatusStopRemove:
    def test_status_says_what_runs_and_what_is_installed(self, engine: LocalEngine) -> None:
        assert not engine.status().running
        engine.ensure_running(**RUN)

        status = engine.status()

        assert status.running and status.state is not None and not status.sleeping
        assert status.engines == [f"b13304-{MAC.asset_key}"]
        assert status.models == ["domyn-edge-q8_0"]

    def test_stop_ends_the_server_and_forgets_it(self, engine: LocalEngine) -> None:
        running = engine.ensure_running(**RUN)

        assert engine.stop() is True

        assert not srv.pid_alive(running.pid)
        assert not engine.state_file.exists()
        assert engine.stop() is False

    def test_a_server_found_without_a_record_is_named_but_not_killed(
        self, engine: LocalEngine
    ) -> None:
        stray = write_fake_llama(engine.engines_dir / "stray" / "llama-server")
        port = engine.ports.start
        pid = srv.spawn(
            [str(stray), "--port", str(port), "--alias", "domyn-edge"], engine.engines_dir / "s.log"
        )
        try:
            deadline = time.monotonic() + 10
            while not srv.healthy(port) and time.monotonic() < deadline:
                time.sleep(0.05)
            # `stop` looks in the engine's own ports, never the real 19000-19099 where a
            # server of a developer's may be running.
            with pytest.raises(LocalEngineError, match="not recorded"):
                engine.stop()
            assert srv.pid_alive(pid)
        finally:
            srv.terminate(pid, grace=5)

    def test_a_stale_record_does_not_kill_the_process_that_took_its_pid(
        self, engine: LocalEngine
    ) -> None:
        # After a reboot the record's pid can name any process of the user's; the server
        # would be listening on the recorded port, and nothing is.
        other = srv.spawn(
            [sys.executable, "-c", "import time; time.sleep(60)"], engine.engines_dir / "o.log"
        )
        try:
            srv.write_state(engine.state_file, _record(pid=other, port=engine.ports.start))

            assert engine.stop() is False

            assert srv.pid_alive(other)
            assert not engine.state_file.exists()
        finally:
            srv.terminate(other, grace=5)

    def test_a_record_whose_port_answers_another_name_is_left_alone(
        self, engine: LocalEngine
    ) -> None:
        stray = write_fake_llama(engine.engines_dir / "stray" / "llama-server")
        port = engine.ports.start
        pid = srv.spawn(
            [str(stray), "--port", str(port), "--alias", "someone-else"],
            engine.engines_dir / "s.log",
        )
        try:
            _wait_healthy(port)
            srv.write_state(engine.state_file, _record(pid=pid, port=port))

            with pytest.raises(LocalEngineError, match="does not answer"):
                engine.stop()

            assert srv.pid_alive(pid)
            assert engine.state_file.exists()
        finally:
            srv.terminate(pid, grace=5)
            srv.remove_state(engine.state_file)

    def test_stop_only_stops_the_server_it_is_given(self, engine: LocalEngine) -> None:
        running = engine.ensure_running(**RUN)

        assert engine.stop(only={running.pid + 1}) is False
        assert srv.healthy(running.port) and engine.state_file.exists()

        assert engine.stop(only={running.pid}) is True
        assert not srv.pid_alive(running.pid)

    def test_remove_stops_and_deletes_the_engine_and_the_model(self, engine: LocalEngine) -> None:
        running = engine.ensure_running(**RUN)

        removed = engine.remove()

        assert not srv.pid_alive(running.pid)
        assert not (engine.engines_dir / "llama.cpp").exists()
        assert not any(engine.models_dir.glob("domyn-edge-*"))
        assert not engine.log_file.exists()
        assert len(removed) >= 2

    def test_remove_can_keep_the_model(self, engine: LocalEngine) -> None:
        engine.remove(keep_model=True)

        assert not (engine.engines_dir / "llama.cpp").exists()
        assert engine._model_present(engine.model.files[0])

    def test_remove_leaves_other_things_in_the_models_folder_alone(
        self, engine: LocalEngine
    ) -> None:
        other = engine.models_dir / "parakeet-int8"
        other.mkdir()
        (other / "model.onnx").write_text("x")

        engine.remove()

        assert (other / "model.onnx").exists()


class TestStoppingWhenTheSessionEnds:
    """``--stop-local-engine``: a session stops the server it started, and no other."""

    def test_a_server_another_session_started_since_is_left_running(
        self, engine: LocalEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import io

        from rich.console import Console

        from domyn.agents.interfaces.cli import Theme
        from domyn.agents.interfaces.cli import local_engine as session_module
        from domyn.agents.interfaces.cli.local_engine import LocalEnginePolicy, stopped_or_hint

        monkeypatch.setattr(session_module, "LocalEngine", lambda: engine)
        shown = io.StringIO()
        console = Console(file=shown, width=200)
        theme = Theme.build(allow_animation=False)
        policy = LocalEnginePolicy(stop_on_exit=True)
        # This session started a server; `domyn engine stop` ended it, and another
        # session started a new one, which it is using.
        mine = engine.ensure_running(**RUN)
        engine.stop()
        theirs = engine.ensure_running(**RUN)
        assert theirs.pid != mine.pid

        stopped_or_hint(console, theme, [mine], policy)

        assert srv.healthy(theirs.port)
        assert "restarted by another session" in shown.getvalue()

        stopped_or_hint(console, theme, [theirs], policy)

        assert not srv.pid_alive(theirs.pid)
        assert "Domyn Edge stopped." in shown.getvalue()
