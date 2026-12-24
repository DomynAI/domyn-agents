"""The llama.cpp server as a process: state, ports, the lock, starting and stopping."""

import dataclasses
import http.server
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import ClassVar

import psutil
import pytest

from domyn.agents.llm.engines import server as srv

from .fake_llama import free_port_range

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


def _state(**changes: object) -> srv.ServerState:
    values: dict[str, object] = {
        "pid": 123, "port": 19001, "alias": "domyn-edge", "build": 13304, "quant": "q8_0",
        "context": 65536, "variant": "metal", "model_path": "/m.gguf",
        "idle_seconds": 900, "started_at": 1.0, "process_started": 1.0,
    }  # fmt: skip
    values.update(changes)
    return srv.ServerState(**values)  # type: ignore[arg-type]


class TestTheStateFile:
    def test_it_round_trips_and_gives_the_url(self, tmp_path: Path) -> None:
        path = srv.state_path(tmp_path / "engines", "domyn-edge")
        srv.write_state(path, _state())
        assert srv.read_state(path) == _state()
        assert _state().url == "http://127.0.0.1:19001/v1/chat/completions"
        assert not list(path.parent.glob("*.tmp"))

    @pytest.mark.parametrize("content", ["", "not json", "[]", '{"pid": 1}', '{"x": 1}'])
    def test_a_missing_damaged_or_foreign_file_is_no_server(
        self, tmp_path: Path, content: str
    ) -> None:
        assert srv.read_state(tmp_path / "missing.json") is None
        path = tmp_path / "state.json"
        path.write_text(content)
        assert srv.read_state(path) is None

    def test_a_record_without_the_process_start_time_is_no_server(self, tmp_path: Path) -> None:
        # Written before the start time was recorded: nothing tells its pid from a later
        # process given the same one, so it is not trusted.
        old = dataclasses.asdict(_state())
        del old["process_started"]
        path = tmp_path / "state.json"
        path.write_text(json.dumps(old))
        assert srv.read_state(path) is None

    def test_it_can_be_removed_twice(self, tmp_path: Path) -> None:
        path = tmp_path / "state.json"
        srv.write_state(path, _state())
        srv.remove_state(path)
        srv.remove_state(path)
        assert not path.exists()

    def test_the_default_folder_is_the_machines_never_a_projects(self) -> None:
        # The suite's fixture replaces the function; its source is what a project must not move.
        source = Path(srv.__file__).read_text(encoding="utf-8")
        assert 'Path.home() / ".domyn" / "engines"' in source
        assert "home_dir" not in source


class TestPorts:
    def test_the_first_free_port_of_the_range_is_taken(self) -> None:
        ports = free_port_range()
        assert srv.pick_port(ports) == ports.start

    def test_a_port_someone_holds_is_skipped(self) -> None:
        ports = free_port_range()
        with socket.socket() as holder:
            holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            holder.bind(("127.0.0.1", ports.start))
            holder.listen()
            assert not srv.port_is_free(ports.start)
            assert srv.pick_port(ports) == ports.start + 1

    def test_a_range_with_nothing_free_says_how_to_get_one(self) -> None:
        ports = free_port_range(2)
        holders = []
        try:
            for port in ports:
                holder = socket.socket()
                holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                holder.bind(("127.0.0.1", port))
                holder.listen()
                holders.append(holder)
            with pytest.raises(srv.ServerError, match="no free port"):
                srv.pick_port(ports)
        finally:
            for holder in holders:
                holder.close()


class TestTheLock:
    def test_two_holders_never_overlap(self, tmp_path: Path) -> None:
        events: list[str] = []

        def work(name: str) -> None:
            with srv.file_lock(tmp_path / "l.lock", timeout=10):
                events.append(f"in {name}")
                time.sleep(0.3)
                events.append(f"out {name}")

        threads = [threading.Thread(target=work, args=(n,)) for n in "ab"]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert events[0].startswith("in") and events[1].startswith("out")
        assert events[2].startswith("in") and events[3].startswith("out")
        assert events[0][3:] == events[1][4:]

    def test_a_lock_nobody_releases_gives_up_and_says_who_to_blame(self, tmp_path: Path) -> None:
        lock = tmp_path / "l.lock"
        # The same file locked again, from this process, stands for another process.
        with (
            srv.file_lock(lock),
            pytest.raises(srv.ServerError, match="another domyn"),
            srv.file_lock(lock, timeout=0.3),
        ):
            pass


class _Fake(http.server.BaseHTTPRequestHandler):
    answers: ClassVar[dict[str, tuple[int, object]]] = {}

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self._answer()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._answer()

    def _answer(self) -> None:
        code, body = self.answers.get(self.path, (404, {}))
        if body == "hang":
            time.sleep(2)
            return
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def http_server():
    started = []

    def make(answers: dict[str, tuple[int, object]]) -> int:
        handler = type("H", (_Fake,), {"answers": answers})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return int(server.server_address[1])

    yield make
    for server in started:
        server.shutdown()
        server.server_close()


class TestAskingAServer:
    def test_a_llama_server_is_told_by_its_alias_and_whether_it_sleeps(self, http_server) -> None:
        port = http_server(
            {
                "/v1/models": (200, {"data": [{"id": "domyn-edge"}]}),
                "/props": (200, {"is_sleeping": True}),
                "/health": (200, {"status": "ok"}),
            }
        )
        assert srv.probe(port) == srv.Probe(alias="domyn-edge", sleeping=True)
        assert srv.healthy(port)

    @pytest.mark.parametrize(
        "answers",
        [
            {},
            {"/v1/models": (500, {})},
            {"/v1/models": (200, ["not", "a", "listing"])},
            {"/v1/models": (200, {"data": []}), "/props": (404, {})},
        ],
        ids=["404", "500", "wrong shape", "no models"],
    )
    def test_anything_else_is_not_a_server_of_ours(self, http_server, answers) -> None:
        port = http_server(answers)
        found = srv.probe(port)
        assert found is None or found.alias == ""

    def test_nothing_listening_is_no_server_and_not_healthy(self) -> None:
        port = free_port_range().start
        assert srv.probe(port) is None
        assert not srv.healthy(port)

    def test_a_server_that_is_up_but_loading_is_not_yet_healthy(self, http_server) -> None:
        port = http_server({"/health": (503, {"error": "loading"})})
        assert not srv.healthy(port)

    def test_a_loopback_request_ignores_the_proxy_variables(
        self, http_server, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        port = http_server({"/health": (200, {})})
        assert srv.healthy(port)

    def test_a_server_is_found_by_alias_among_the_ports_of_a_range(self, http_server) -> None:
        port = http_server({"/v1/models": (200, {"data": [{"id": "domyn-edge"}]})})
        assert srv.find_running("domyn-edge", range(port, port + 1)) == port
        assert srv.find_running("other", range(port, port + 1)) is None


COMPLETIONS = "/v1/chat/completions"
ANSWER = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "h"}}]}
COMPUTE_ERROR = {"error": {"code": 500, "message": "Compute error.", "type": "server_error"}}
OUT_OF_MEMORY = (
    "E error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
)


class TestTheCheckRequest:
    """`/health` answers even when the GPU ran out of memory while loading; a real request
    is what tells a server that works from one that fails every request."""

    def test_a_server_that_answers_passes(self, http_server, tmp_path: Path) -> None:
        port = http_server({COMPLETIONS: (200, ANSWER)})
        srv.check_answers(port, "domyn-edge", tmp_path / "x.log")

    def test_an_error_answer_names_the_servers_message_and_its_log(
        self, http_server, tmp_path: Path
    ) -> None:
        port = http_server({COMPLETIONS: (500, COMPUTE_ERROR)})
        log = tmp_path / "x.log"

        with pytest.raises(srv.ServerError) as raised:
            srv.check_answers(port, "domyn-edge", log)

        assert not isinstance(raised.value, srv.ServerBusyError)
        assert "Compute error." in str(raised.value) and str(log) in str(raised.value)

    def test_the_memory_hint_comes_from_anywhere_in_the_log(
        self, http_server, tmp_path: Path
    ) -> None:
        # The out-of-memory line is near the top; the last lines only say decode() failed.
        log = tmp_path / "x.log"
        log.write_text(OUT_OF_MEMORY + "\n" + "\n".join(["decode() failed"] * 20), encoding="utf-8")
        port = http_server({COMPLETIONS: (500, COMPUTE_ERROR)})

        with pytest.raises(srv.ServerError, match="ran out of memory"):
            srv.check_answers(port, "domyn-edge", log)

    @pytest.mark.parametrize(
        "answer",
        [(200, {"choices": []}), (200, COMPUTE_ERROR), (200, b"not json"), (404, {})],
        ids=["no choices", "error with 200", "not json", "no such endpoint"],
    )
    def test_any_other_answer_fails(self, http_server, tmp_path: Path, answer) -> None:
        port = http_server({COMPLETIONS: answer})
        with pytest.raises(srv.ServerError, match="could not answer a test request"):
            srv.check_answers(port, "domyn-edge", tmp_path / "x.log")

    def test_nothing_listening_fails(self, tmp_path: Path) -> None:
        with pytest.raises(srv.ServerError, match="ConnectError"):
            srv.check_answers(
                free_port_range().start,
                "domyn-edge",
                tmp_path / "x.log",
            )

    def test_no_answer_in_time_is_busy_not_broken(self, http_server, tmp_path: Path) -> None:
        port = http_server({COMPLETIONS: (200, "hang")})
        with pytest.raises(srv.ServerBusyError, match="did not answer"):
            srv.check_answers(port, "domyn-edge", tmp_path / "x.log", timeout=0.3)

    def test_a_known_cause_is_recognised(self) -> None:
        assert "ran out of memory" in srv.explain_start_failure(OUT_OF_MEMORY)
        assert "ran out of memory" in srv.explain_start_failure("CUDA error: out of memory")


class TestProcesses:
    def test_a_started_process_outlives_the_call_and_is_stopped_on_request(
        self, tmp_path: Path
    ) -> None:
        pid = srv.spawn([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log")
        assert srv.pid_alive(pid)

        assert srv.terminate(pid, grace=5) is True

        assert not srv.pid_alive(pid)
        assert srv.terminate(pid) is False

    @posix_only
    def test_a_process_that_ignores_the_request_is_killed_after_the_grace(
        self, tmp_path: Path
    ) -> None:
        stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
        log = tmp_path / "x.log"
        pid = srv.spawn([sys.executable, "-c", stubborn], log)
        deadline = time.monotonic() + 5
        while "up" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.05)

        assert srv.terminate(pid, grace=0.5) is True
        time.sleep(0.2)
        assert not srv.pid_alive(pid)

    def test_no_pid_is_alive_below_one(self) -> None:
        # `kill(0, …)` and `kill(-n, …)` name process groups, never a process.
        assert not srv.pid_alive(0)
        assert not srv.pid_alive(-1)

    @pytest.mark.skipif(
        sys.platform == "win32" and psutil.Process().username().endswith("\\SYSTEM"),
        reason="SYSTEM owns the System process",
    )
    @pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root owns every pid")
    def test_another_users_process_is_not_alive(self) -> None:
        # pid 1 (init, launchd) belongs to root, pid 4 (System) to SYSTEM on Windows: a pid
        # the state file records that now names it is not our server.
        assert not srv.pid_alive(4 if sys.platform == "win32" else 1)

    def test_a_process_of_another_owner_is_not_alive_even_when_it_could_be_signalled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The owner is compared, not inferred from being allowed to signal or open the
        # process, which root, an elevated administrator or SYSTEM always is.
        pid = srv.spawn([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log")
        try:
            real_owner = srv._owner
            monkeypatch.setattr(
                srv,
                "_owner",
                lambda process: "other" if process.pid == pid else real_owner(process),
            )
            started = srv.process_started(pid)

            assert not srv.pid_alive(pid, started=started)
        finally:
            monkeypatch.undo()  # or terminate would take it for another user's, too
            srv.terminate(pid, grace=5)

    def test_a_process_is_the_recorded_one_only_when_it_started_then(self, tmp_path: Path) -> None:
        # After a reboot the recorded pid can name a later process of this user's.
        pid = srv.spawn([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log")
        try:
            started = srv.process_started(pid)
            assert started is not None

            assert srv.pid_alive(pid, started=started)
            assert not srv.pid_alive(pid, started=started + 5)
            assert not srv.pid_alive(pid, started=started - 5)
        finally:
            srv.terminate(pid, grace=5)

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc identity")
    def test_a_clock_change_does_not_disown_the_recorded_process(self, tmp_path: Path) -> None:
        # create_time() is boot wall-clock plus ticks since boot, so setting the
        # clock shifts it; the recorded ticks and boot id do not move.
        pid = srv.spawn([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log")
        try:
            started = srv.process_started(pid)
            identity = srv.process_identity(pid)
            assert started is not None and identity is not None

            assert not srv.pid_alive(pid, started=started + 60)
            assert srv.pid_alive(pid, started=started + 60, identity=identity)
            assert not srv.pid_alive(pid, identity=(identity[0] + 1, identity[1]))
            assert not srv.pid_alive(pid, identity=(identity[0], "another-boot"))
        finally:
            srv.terminate(pid, grace=5)

    def test_an_old_record_without_identity_still_reads(self, tmp_path: Path) -> None:
        # Records written before the identity fields existed keep the create_time check.
        old = dataclasses.asdict(_state())
        del old["process_start_ticks"], old["boot_id"]
        path = tmp_path / "state.json"
        path.write_text(json.dumps(old))
        state = srv.read_state(path)
        assert state is not None and state.process_identity is None

    def test_a_process_that_is_gone_has_no_start_time(self, tmp_path: Path) -> None:
        pid = srv.spawn([sys.executable, "-c", "pass"], tmp_path / "x.log")
        deadline = time.monotonic() + 5
        while srv.pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)

        assert srv.process_started(pid) is None

    def test_a_process_that_exited_is_dead_even_while_it_is_a_zombie(self, tmp_path: Path) -> None:
        pid = srv.spawn([sys.executable, "-c", "pass"], tmp_path / "x.log")
        deadline = time.monotonic() + 5
        while srv.pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not srv.pid_alive(pid)

    def test_its_output_goes_to_the_log(self, tmp_path: Path) -> None:
        log = tmp_path / "logs" / "x.log"
        pid = srv.spawn(
            [sys.executable, "-c", "print('hello'); import sys; print('err', file=sys.stderr)"], log
        )
        while srv.pid_alive(pid):
            time.sleep(0.05)
        assert sorted(log.read_text().split()) == ["err", "hello"]

    def test_a_program_that_does_not_exist_is_said_without_a_traceback(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(srv.ServerError, match="could not start"):
            srv.spawn([str(tmp_path / "no-such-program")], tmp_path / "x.log")

    def test_a_server_that_dies_while_starting_points_at_its_log(self, tmp_path: Path) -> None:
        log = tmp_path / "x.log"
        pid = srv.spawn([sys.executable, "-c", "raise SystemExit(3)"], log)
        with pytest.raises(srv.ServerError, match=r"exited while starting.*x\.log"):
            srv.wait_until_healthy(free_port_range().start, pid, log, timeout=10)

    def test_a_server_that_never_answers_gives_up(self, tmp_path: Path) -> None:
        log = tmp_path / "x.log"
        pid = srv.spawn([sys.executable, "-c", "import time; time.sleep(30)"], log)
        try:
            with pytest.raises(srv.ServerError, match="did not become ready"):
                srv.wait_until_healthy(free_port_range().start, pid, log, timeout=0.6)
        finally:
            srv.terminate(pid, grace=2)


class TestWhyAServerDied:
    """On Linux the real llama-server needs `libgomp.so.1`, which a slim image lacks: the
    message has to carry what the process said, not only where its log is."""

    LOADER = "./llama-server: error while loading shared libraries: libgomp.so.1: cannot open shared object file"

    def test_the_last_lines_of_the_log_reach_the_error_with_a_hint(self, tmp_path: Path) -> None:
        log = tmp_path / "x.log"
        log.write_text(f"\n\nnoise\n{self.LOADER}\n", encoding="utf-8")
        script = "import sys; sys.exit(127)"
        pid = srv.spawn([sys.executable, "-c", script], tmp_path / "other.log")

        with pytest.raises(srv.ServerError) as raised:
            srv.wait_until_healthy(free_port_range().start, pid, log, timeout=10)

        message = str(raised.value)
        assert "libgomp.so.1" in message and "apt install libgomp1" in message
        assert str(log) in message

    def test_a_log_that_says_nothing_still_names_itself(self, tmp_path: Path) -> None:
        pid = srv.spawn([sys.executable, "-c", "raise SystemExit(1)"], tmp_path / "o.log")
        with pytest.raises(srv.ServerError, match=r"exited while starting\. Its log is"):
            srv.wait_until_healthy(
                free_port_range().start, pid, tmp_path / "missing.log", timeout=10
            )

    def test_only_a_known_cause_gets_a_hint(self) -> None:
        assert srv.explain_start_failure("libgomp.so.1: cannot open") != ""
        assert "C library" in srv.explain_start_failure("version `GLIBC_2.38' not found")
        assert srv.explain_start_failure("something else") == ""

    def test_the_tail_is_short_and_trimmed(self, tmp_path: Path) -> None:
        log = tmp_path / "x.log"
        log.write_text("\n".join(f"line {n}" for n in range(50)), encoding="utf-8")
        assert srv.log_tail(log, 2) == "line 48 | line 49"
        assert srv.log_tail(tmp_path / "missing.log") == ""


class TestAWindowsLibraryThatIsMissing:
    """A program that needs a DLL Windows cannot find ends at once with 0xC0000135 and
    prints nothing: the exit code is all there is to say what happened. The Visual C++
    runtime is what llama.cpp's Windows build needs from outside its own archive."""

    @pytest.mark.parametrize("code", [0xC0000135, 3221225781, -1073741515])
    def test_the_code_says_what_to_install_however_it_is_signed(self, code: int) -> None:
        hint = srv.explain_start_failure("", code)

        assert "Visual C++ Redistributable" in hint
        assert "vc_redist.x64.exe" in hint and "vc_redist.arm64.exe" in hint

    @pytest.mark.parametrize("code", [None, 0, 1, 127, 0xC0000005])
    def test_another_code_says_nothing_of_it(self, code: int | None) -> None:
        assert srv.explain_start_failure("", code) == ""

    def test_a_server_that_ended_that_way_is_explained_without_a_word_in_its_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = srv.spawn([sys.executable, "-c", "raise SystemExit(1)"], tmp_path / "x.log")
        # A POSIX exit status holds 8 bits, so the Windows code is put where it is read.
        monkeypatch.setattr(srv, "exit_code", lambda _pid: 0xC0000135)

        with pytest.raises(srv.ServerError) as raised:
            srv.wait_until_healthy(free_port_range().start, pid, tmp_path / "x.log", timeout=10)

        assert "Visual C++ Redistributable" in str(raised.value)

    def test_the_exit_code_of_a_server_this_process_saw_end_is_kept(self, tmp_path: Path) -> None:
        pid = srv.spawn([sys.executable, "-c", "raise SystemExit(7)"], tmp_path / "x.log")
        deadline = time.monotonic() + 10
        while srv.pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)

        assert srv.exit_code(pid) == 7
        assert srv.exit_code(999999) is None
