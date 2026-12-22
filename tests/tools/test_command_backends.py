"""Tests for the command backend seam.

Only the local backend exists, so half of what is pinned here is the *shape*
rather than the behaviour: that a lifecycle exists and is called, that a backend
failure is distinguishable from a command failure, that an unknown backend name
refuses instead of quietly running on the host. Those are the three things a
container backend will rely on, and each of them is easy to get wrong later and
hard to notice.

The rest runs real commands. Mocking the subprocess would test the mock; the
parts worth checking — the working directory, a timeout actually killing
something, the exit code coming back — only exist in the real thing.
"""

# No `from __future__ import annotations`: this imports the tool modules, which
# rely on real annotations at construction time.
import asyncio
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from domyn.agents.tools.builtin import (
    BackendUnavailableError,
    BuiltinTools,
    CommandBackend,
    CommandResult,
    GitBashBackend,
    LocalBackend,
    Workspace,
    build_backend,
    bundle,
)
from domyn.agents.tools.builtin.backends import (
    command_backends,
    docker_backends,
    fallbacks,
)
from domyn.agents.tools.builtin.backends import local as local_backend
from domyn.agents.tools.builtin.git_bash import GitBashNotFoundError
from domyn.agents.tools.builtin.shell import render


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace.at(tmp_path)


class TestLocalBackend:
    @pytest.mark.asyncio
    async def test_it_returns_the_exit_code(self, workspace: Workspace) -> None:
        result = await build_backend("local", workspace).run("exit 7", timeout=10)
        assert result.exit_code == 7
        assert not result.timed_out
        assert result.backend_error is None

    @pytest.mark.asyncio
    async def test_it_separates_the_streams(self, workspace: Workspace) -> None:
        result = await build_backend("local", workspace).run("echo out; echo err >&2", timeout=10)
        assert "out" in result.stdout
        assert "err" in result.stderr

    @pytest.mark.asyncio
    async def test_it_runs_in_the_workspace(self, workspace: Workspace) -> None:
        # Git Bash prints /c/Users/…; its -W gives C:/Users/…. Elsewhere -W fails.
        result = await build_backend("local", workspace).run(
            "pwd -W 2>/dev/null || pwd", timeout=10
        )
        assert workspace.root.as_posix() in result.stdout

    @pytest.mark.asyncio
    async def test_a_timeout_is_reported_not_raised(self, workspace: Workspace) -> None:
        result = await build_backend("local", workspace).run("sleep 30", timeout=0.5)
        assert result.timed_out
        assert result.exit_code is None

    @pytest.mark.asyncio
    async def test_a_timed_out_process_is_killed(self, workspace: Workspace) -> None:
        """Abandoning it would leave something holding the port or the lock."""
        started = asyncio.get_running_loop().time()
        await build_backend("local", workspace).run("sleep 40", timeout=0.5)
        assert asyncio.get_running_loop().time() - started < 20

    @pytest.mark.asyncio
    async def test_the_whole_process_tree_goes(self, workspace: Workspace) -> None:
        """Killing only the shell left a child alive holding the pipes, and
        `wait()` then blocked on it: a one-second timeout returned after
        forty-seven seconds. Whether the shell forks decides whether it
        happens, which is why this only showed up in CI."""
        started = asyncio.get_running_loop().time()
        result = await build_backend("local", workspace).run("sleep 40 & wait", timeout=1.0)
        elapsed = asyncio.get_running_loop().time() - started
        assert result.timed_out
        assert elapsed < 20, f"waited {elapsed:.0f}s for the tree to die"

    @pytest.mark.skipif(os.name == "nt", reason="pgrep reads a POSIX process table")
    @pytest.mark.asyncio
    async def test_nothing_is_left_running(self, workspace: Workspace) -> None:
        """The promise the old code made in a comment and did not keep.

        Polled rather than checked once: a killed process lingers as a zombie
        until its parent is reaped, and `pgrep` counts zombies. Asserting
        immediately would measure how fast the OS cleans up, which is not the
        property under test — what matters is that nothing keeps *running*.
        """
        import subprocess
        import uuid

        # A unique marker, because this greps the process table: a fixed string
        # can collide with another test's sleep and fail for a reason that has
        # nothing to do with this one.
        marker = f"domyn-orphan-{uuid.uuid4().hex[:8]}"
        await build_backend("local", workspace).run(
            f"sh -c 'sleep 41 # {marker}' & wait", timeout=1.0
        )

        survivors = "still here"
        for _ in range(30):
            survivors = subprocess.run(
                ["pgrep", "-f", marker], capture_output=True, text=True
            ).stdout.strip()
            if not survivors:
                break
            await asyncio.sleep(0.1)

        if survivors:
            subprocess.run(["pkill", "-f", marker], check=False)
        assert not survivors, f"orphans still alive after 3s: {survivors}"

    @pytest.mark.asyncio
    async def test_the_lifecycle_is_a_no_op(self, workspace: Workspace) -> None:
        """The local backend has nothing to set up, and must survive being told
        to anyway — including being closed without ever being started."""
        backend = build_backend("local", workspace)
        await backend.close()
        await backend.start()
        await backend.start()
        assert (await backend.run("echo ok", timeout=10)).exit_code == 0
        await backend.close()

    def test_it_does_not_claim_isolation(self, workspace: Workspace) -> None:
        assert build_backend("local", workspace).is_isolated is False


class TestResolvingABackend:
    def test_local_resolves(self, workspace: Workspace) -> None:
        assert isinstance(build_backend("local", workspace), LocalBackend)

    @pytest.mark.skipif(os.name != "nt", reason="what local means on Windows")
    def test_local_is_git_bash_on_windows(self, workspace: Workspace) -> None:
        """Never cmd.exe: the approval gate judged the line as POSIX shell."""
        assert isinstance(build_backend("local", workspace), GitBashBackend)

    @pytest.mark.skipif(os.name == "nt", reason="off Windows only")
    def test_local_is_not_git_bash_elsewhere(self, workspace: Workspace) -> None:
        assert not isinstance(build_backend("local", workspace), GitBashBackend)

    @pytest.mark.skipif(os.name == "nt", reason="off Windows only")
    def test_git_bash_refuses_off_windows(self, workspace: Workspace) -> None:
        """Running /bin/sh instead would run something else than configured."""
        with pytest.raises(BackendUnavailableError, match="Windows only"):
            build_backend("git_bash", workspace)

    @pytest.mark.skipif(os.name != "nt", reason="Windows only")
    def test_git_bash_by_name(self, workspace: Workspace) -> None:
        assert isinstance(build_backend("git_bash", workspace), GitBashBackend)

    def test_the_fallbacks_resolve_local_too(self, tmp_path: Path) -> None:
        """The bundle builds its backend by name, so on Windows it is Git Bash
        and never a LocalBackend running cmd.exe."""
        tools = bundle("shell", root=tmp_path)
        assert type(tools.backend) is type(build_backend("local", Workspace.at(tmp_path)))


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
@pytest.mark.asyncio
async def test_local_backend_never_runs_cmd_exe(workspace: Workspace) -> None:
    """Built directly on Windows, it refuses rather than hand a line the POSIX
    parser approved to cmd.exe, which would read it differently."""
    result = await LocalBackend(workspace, isolate_environment=False).run("echo hi", timeout=5)

    assert result.exit_code is None
    assert result.backend_error is not None
    assert "Git Bash" in result.backend_error


class TestTheLineArrivesAsWritten:
    """Git Bash started from a Windows program re-reads its command line with
    rules of its own (single quotes as quotes, globbing), so the line travels in
    the environment. Run here with this machine's bash, so it is checked
    everywhere; the Windows-only process flags are off where they do not exist."""

    @pytest.fixture
    def backend(self, workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> GitBashBackend:
        bash = shutil.which("bash")
        if bash is None:
            pytest.skip("no bash on this machine")
        if os.name != "nt":
            monkeypatch.setattr(local_backend, "_WINDOWS_CREATION_FLAGS", 0)
        return GitBashBackend(workspace, isolate_environment=False, bash=Path(bash))

    @pytest.mark.asyncio
    async def test_quotes_and_globs_are_untouched(self, backend: GitBashBackend) -> None:
        result = await backend.run("""printf '%s|' 'a b' "c'd" '*' 'x"y'; echo""", timeout=10)

        assert result.exit_code == 0, result.stderr
        assert result.stdout.strip() == """a b|c'd|*|x"y|"""

    @pytest.mark.asyncio
    async def test_the_command_does_not_see_its_own_carrier(self, backend: GitBashBackend) -> None:
        result = await backend.run('echo "[${DOMYN_COMMAND-unset}]"', timeout=10)

        assert result.stdout.strip() == "[unset]"

    @pytest.mark.asyncio
    async def test_exit_code_stdin_and_streams_are_the_commands(
        self, backend: GitBashBackend
    ) -> None:
        result = await backend.run("cat; echo err >&2; exit 3", timeout=10, stdin="in\n")

        assert (result.exit_code, result.stdout, result.stderr) == (3, "in\n", "err\n")

    @pytest.mark.asyncio
    async def test_a_timeout_ends_the_command_and_keeps_no_job(
        self, backend: GitBashBackend
    ) -> None:
        """The whole way a timeout goes: the job (Windows), taskkill (Windows; a
        missing one is passed over), the kill, the pipes read to their end."""
        started = asyncio.get_running_loop().time()
        result = await backend.run("exec sleep 30", timeout=0.5)
        elapsed = asyncio.get_running_loop().time() - started

        assert result.timed_out and result.exit_code is None
        assert elapsed < 10, f"took {elapsed:.1f}s to end"
        assert backend._jobs == {}


def _windows_sleeps(seconds: int) -> list[str]:
    r"""The pids of Git Bash's ``sleep <seconds>``, whose command line reads
    ``"C:\…\sleep.exe" <seconds>``: a unique duration is the marker."""
    import subprocess

    query = (
        "Get-CimInstance Win32_Process -Filter \"Name='sleep.exe'\" | Where-Object "
        f"{{ $_.CommandLine -like '* {seconds}' }} | ForEach-Object {{ $_.ProcessId }}"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True
    ).stdout
    return out.split()


def _end_windows_processes(pids: list[str]) -> None:
    import subprocess

    for pid in pids:
        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, check=False)


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects")
class TestATimeoutOnWindows:
    """Git Bash starts a command bash forks for from a process outside bash's
    tree, so ``taskkill /T`` missed it: ``sleep 40; true`` outlived its timeout,
    held the pipes, and Python printed "Event loop is closed" on exit. The
    command's job reaches it. Durations are unique, as the markers looked for."""

    @pytest.mark.asyncio
    async def test_a_forking_command_is_ended(self, workspace: Workspace) -> None:
        backend = build_backend("git_bash", workspace)
        started = asyncio.get_running_loop().time()
        result = await backend.run("sleep 4711; true", timeout=1.0)
        elapsed = asyncio.get_running_loop().time() - started

        survivors = _windows_sleeps(4711)
        _end_windows_processes(survivors)
        assert result.timed_out
        assert not survivors, f"still running after the timeout: {survivors}"
        # Without the job the pipes stayed open until the reaping gave up (5s).
        assert elapsed < 4, f"took {elapsed:.1f}s to end"

    @pytest.mark.asyncio
    async def test_what_a_finished_command_started_keeps_running(
        self, workspace: Workspace
    ) -> None:
        """The job is ended on a timeout only: a server started with ``&`` by a
        command that returned is meant to run on."""
        backend = build_backend("git_bash", workspace)
        result = await backend.run("sleep 4712 >/dev/null 2>&1 &", timeout=10)
        await asyncio.sleep(0.5)

        running = _windows_sleeps(4712)
        _end_windows_processes(running)
        assert result.exit_code == 0
        assert running, "the background command was ended with the one that started it"

    @pytest.mark.asyncio
    async def test_no_job_is_kept_after_a_command(self, workspace: Workspace) -> None:
        backend = build_backend("git_bash", workspace)
        assert isinstance(backend, GitBashBackend)
        await backend.run("true", timeout=10)
        await backend.run("sleep 4713", timeout=0.5)
        _end_windows_processes(_windows_sleeps(4713))
        assert backend._jobs == {}


class TestWithoutGitBash:
    """On Windows with no Git for Windows: the agent still works, and a
    command says what to install instead of failing obscurely."""

    @pytest.mark.asyncio
    async def test_a_command_reports_what_to_install(
        self, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def missing() -> Path:
            raise GitBashNotFoundError("Git Bash was not found. Install Git for Windows")

        monkeypatch.setattr(local_backend, "find_git_bash", missing)
        backend = GitBashBackend(workspace, isolate_environment=False)

        result = await backend.run("echo hi", timeout=5)

        assert result.exit_code is None
        assert result.backend_error is not None
        assert "Git for Windows" in result.backend_error

    @pytest.mark.asyncio
    async def test_it_is_looked_for_again_after_installing(
        self, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not cached when missing: installing Git mid-session needs no restart."""
        calls = []

        def missing() -> Path:
            calls.append(1)
            raise GitBashNotFoundError("Git Bash was not found.")

        monkeypatch.setattr(local_backend, "find_git_bash", missing)
        backend = GitBashBackend(workspace, isolate_environment=False)
        await backend.run("true", timeout=5)
        await backend.run("true", timeout=5)
        assert len(calls) == 2

    def test_an_unknown_name_refuses(self, workspace: Workspace) -> None:
        """Unlike an unknown tool bundle, which degrades with a warning. Handing
        a local backend to someone who asked for a container gives them the
        illusion of a boundary, which is worse than having none."""
        with pytest.raises(BackendUnavailableError, match="Refusing to fall back"):
            build_backend("firecracker", workspace)

    def test_the_bundle_refuses_too(self, tmp_path: Path) -> None:
        with pytest.raises(BackendUnavailableError):
            bundle("shell", root=tmp_path, backend="firecracker")

    def test_a_tool_bundle_refuses_too(self, tmp_path: Path) -> None:
        from domyn.agents.resources import LocalDirResource
        from domyn.agents.tools.builtin import BuiltinBundleConfig

        config = BuiltinBundleConfig(name="cli_tools", bundles=["shell"], backend="firecracker")
        with pytest.raises(BackendUnavailableError):
            config.build(resource=LocalDirResource(id="w", paths=[str(tmp_path)]))


class TestBackendFailuresAreDistinguishable:
    """ "The container is gone" must never be reported as "your command failed"."""

    @pytest.mark.asyncio
    async def test_a_backend_error_is_reported_as_such(self) -> None:
        result = CommandResult(
            exit_code=None, stdout="", stderr="", backend_error="the container is gone"
        )
        rendered = render(result, timeout=10)
        assert "could not be run" in rendered
        assert "exit code" not in rendered

    @pytest.mark.asyncio
    async def test_a_timeout_says_what_to_do_next(self) -> None:
        rendered = render(
            CommandResult(exit_code=None, stdout="", stderr="", timed_out=True), timeout=5
        )
        assert "larger timeout" in rendered

    def test_an_ordinary_failure_keeps_its_exit_code(self) -> None:
        rendered = render(CommandResult(exit_code=2, stdout="", stderr="boom"), timeout=10)
        assert "exit code: 2" in rendered
        assert "boom" in rendered


class TestTheBundleOwnsTheBackend:
    def test_the_shell_bundle_builds_one(self, tmp_path: Path) -> None:
        built = bundle("shell", root=tmp_path)
        assert isinstance(built, BuiltinTools)
        assert built.backend is not None

    def test_the_files_bundle_needs_none(self, tmp_path: Path) -> None:
        """Nothing to release when nothing runs commands."""
        assert bundle("files", root=tmp_path).backend is None

    def test_one_backend_is_shared(self, tmp_path: Path) -> None:
        """Two backends would be two containers for one session."""
        built = bundle("files", "shell", root=tmp_path)
        assert built.backend is not None

    def test_it_still_iterates_as_a_list_of_tools(self, tmp_path: Path) -> None:
        """Callers that only want to mount them should not have to know about
        any of this."""
        built = bundle("files", root=tmp_path)
        assert len(list(built)) == len(built) > 0

    @pytest.mark.asyncio
    async def test_closing_with_no_backend_is_fine(self, tmp_path: Path) -> None:
        await bundle("files", root=tmp_path).close()


class TestTheSessionReleasesIt:
    """The reason the lifecycle is wired now rather than when it is needed:
    finding the end of a session later, under pressure, is how teardown gets
    forgotten."""

    class _Recording(CommandBackend):
        name = "recording"

        def __init__(self) -> None:
            self.closed = 0

        async def run(
            self,
            command: str,
            *,
            timeout: float,
            conversation_id: str = "",
            stdin: str | None = None,
        ) -> CommandResult:
            return CommandResult(exit_code=0, stdout="", stderr="")

        async def close(self) -> None:
            self.closed += 1

    def _repl_with(self, backend: CommandBackend, tmp_path: Path, *script: str):  # type: ignore[no-untyped-def]
        import io

        from rich.console import Console

        from domyn.agents.interfaces.cli import Theme
        from domyn.agents.interfaces.cli.repl import Repl
        from tests.cli.test_repl_session import ScriptedEditor, _agent

        agent = _agent()
        built = bundle("shell", root=tmp_path, backend=backend)
        agent.tools = list(built)
        agent.builtin_tools = [built]

        repl = Repl(
            agent,
            Console(file=io.StringIO(), width=100),
            Theme.build(allow_animation=False),
            enable_enhanced_input=False,
        )
        repl._input._session = ScriptedEditor(*script)
        return repl

    @pytest.mark.asyncio
    async def test_a_normal_exit_releases_it(self, tmp_path: Path) -> None:
        backend = self._Recording()
        await self._repl_with(backend, tmp_path, "/exit").run()
        assert backend.closed == 1

    @pytest.mark.asyncio
    async def test_end_of_input_releases_it(self, tmp_path: Path) -> None:
        backend = self._Recording()
        await self._repl_with(backend, tmp_path).run()
        assert backend.closed == 1

    @pytest.mark.asyncio
    async def test_a_crash_still_releases_it(self, tmp_path: Path) -> None:
        """A container leaked on every crash is a container still running
        tomorrow."""
        backend = self._Recording()
        repl = self._repl_with(backend, tmp_path)

        async def boom(initial_prompt: str | None = None) -> int:
            raise RuntimeError("the session broke")

        repl._loop = boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            await repl.run()
        assert backend.closed == 1

    @pytest.mark.asyncio
    async def test_a_failing_teardown_does_not_mask_the_real_error(self, tmp_path: Path) -> None:
        """Raising from a finally would replace the reason the session ended."""

        class Broken(self._Recording):  # type: ignore[name-defined,misc]
            async def close(self) -> None:
                raise RuntimeError("teardown failed")

        repl = self._repl_with(Broken(), tmp_path)

        async def boom(initial_prompt: str | None = None) -> int:
            raise ValueError("the actual problem")

        repl._loop = boom  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="the actual problem"):
            await repl.run()

    @pytest.mark.asyncio
    async def test_every_bundle_on_one_agent_is_released(self, tmp_path: Path) -> None:
        """An agent can declare more than one `tool_bundles` entry — all of
        them need tearing down, not just the first."""
        from tests.cli.test_repl_session import _agent

        first, second = self._Recording(), self._Recording()
        agent = _agent()
        agent.builtin_tools = [
            bundle("shell", root=tmp_path, backend=first),
            bundle("shell", root=tmp_path, backend=second),
        ]

        await agent.close()

        assert first.closed == 1
        assert second.closed == 1

    @pytest.mark.asyncio
    async def test_a_sub_agents_bundle_is_also_released(self, tmp_path: Path) -> None:
        """`Repl.close()` only ever held the root agent's own bundle — a
        sub-agent's containerised shell never got torn down."""
        from tests.cli.test_repl_session import _agent

        root_backend, sub_backend = self._Recording(), self._Recording()
        sub = _agent()
        sub.builtin_tools = [bundle("shell", root=tmp_path, backend=sub_backend)]
        root = _agent()
        root.builtin_tools = [bundle("shell", root=tmp_path, backend=root_backend)]
        root.sub_agents = [sub]

        await root.close()

        assert root_backend.closed == 1
        assert sub_backend.closed == 1


class TestStdinIsNotInherited:
    """The child must never read the parent's stdin.

    Left unset, ``create_subprocess_shell`` hands the child whatever this
    process is reading from. In the CLI that is the terminal the user is typing
    into, so a command asking "continue? [y/N]" races prompt_toolkit for their
    keystrokes — it does not hang, it *steals*, which is worse because it looks
    like the user mistyped.

    This is checked end to end rather than by asserting on the call: the whole
    claim is about a file descriptor being inherited, and only a real parent
    with a real stdin can show it. So the backend runs inside a child process
    whose stdin is a pipe with a known secret in it.
    """

    @pytest.mark.asyncio
    async def test_the_child_cannot_read_the_parents_stdin(self, tmp_path: Path) -> None:
        import subprocess
        import sys

        script = (
            "import asyncio, sys\n"
            f"sys.path.insert(0, {str(Path.cwd())!r})\n"
            "from domyn.agents.tools.builtin.backends import build_backend\n"
            "from domyn.agents.tools.builtin.workspace import Workspace\n"
            f"b = build_backend('local', Workspace.at({str(tmp_path)!r}), isolate_environment=False)\n"
            "r = asyncio.run(b.run('cat', timeout=10))\n"
            "print('CHILD_SAW:' + r.stdout.strip())\n"
        )

        done = subprocess.run(
            [sys.executable, "-c", script],
            input=b"SECRET-OF-THE-PARENT\n",
            capture_output=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr.decode()
        assert b"CHILD_SAW:" in done.stdout
        assert b"SECRET" not in done.stdout

    @pytest.mark.asyncio
    async def test_a_command_reading_input_gets_eof_instead_of_hanging(
        self, workspace: Workspace
    ) -> None:
        # Without DEVNULL this is the case that blocks until the timeout kills
        # it; with it, `cat` sees EOF at once and exits cleanly.
        result = await build_backend("local", workspace).run("cat", timeout=10)
        assert result.exit_code == 0
        assert not result.timed_out
        assert result.stdout == ""


class TestSuppliedStdin:
    """Answers given up front, which is how a prompt gets answered with no
    terminal: `stdin` is the whole input the command will ever get."""

    @pytest.mark.asyncio
    async def test_it_reaches_the_command(self, workspace: Workspace) -> None:
        result = await build_backend("local", workspace).run("cat", timeout=10, stdin="hello\n")
        assert result.stdout.strip() == "hello"

    @pytest.mark.asyncio
    async def test_several_answers_arrive_in_order(self, workspace: Workspace) -> None:
        result = await build_backend("local", workspace).run(
            'read -r a; read -r b; echo "$b then $a"', timeout=10, stdin="first\nsecond\n"
        )
        assert result.stdout.strip() == "second then first"

    @pytest.mark.asyncio
    async def test_it_answers_a_yes_no_prompt(self, workspace: Workspace) -> None:
        # The shape of the case this exists for: a command with no --yes flag.
        script = 'printf "continue? [y/N] "; read -r answer; test "$answer" = y && echo proceeding'
        result = await build_backend("local", workspace).run(script, timeout=10, stdin="y\n")
        assert "proceeding" in result.stdout

    @pytest.mark.asyncio
    async def test_the_tool_hands_it_to_the_command(self, tmp_path: Path) -> None:
        """End to end through the tool, because the path changed underneath it.

        ``run_command`` no longer passes ``stdin`` down to ``CommandBackend.run``:
        the command it builds detaches, so the caller is gone by the time the
        process reads anything and there is no pipe left to write into. The input
        is written to a file the detached command reads instead. The backend
        parameter stays — it is a real capability, and a remote backend accepts one — but
        it is not what answers a prompt any more.
        """
        from domyn.agents.tools.builtin import bundle

        tools = {t.name: t for t in bundle("shell", root=tmp_path)}
        script = 'printf "continue? [y/N] "; read -r a; test "$a" = y && echo proceeding'
        result = await tools["run_command"].execute(command=script, stdin="y\n")
        assert "proceeding" in str(result.data)

    @pytest.mark.asyncio
    async def test_without_it_the_command_is_not_left_waiting(self, tmp_path: Path) -> None:
        from domyn.agents.tools.builtin import bundle

        tools = {t.name: t for t in bundle("shell", root=tmp_path)}
        result = await tools["run_command"].execute(command="cat; echo done", timeout=10)
        # EOF, not a wait: it must finish rather than yield a handle.
        assert "done" in str(result.data)
        assert "still running" not in str(result.data)


class TestTheTimeoutMessageSaysWhatToDo:
    def test_it_names_both_ways_out(self) -> None:
        text = render(
            CommandResult(exit_code=None, stdout="", stderr="", timed_out=True), timeout=120
        )
        # A model that reads "it cannot be run here" gives up; one that reads
        # this retries in a way that works.
        assert "stdin" in text
        assert "yes |" in text


class TestOffWindows:
    """What the Windows-only parts of the Git Bash backend do anywhere else."""

    # On Windows it would put this very process in a job.
    @pytest.mark.skipif(os.name == "nt", reason="off Windows only")
    def test_there_is_no_job(self) -> None:
        assert local_backend._Job.around(os.getpid()) is None

    def test_a_job_handle_is_inert_once_closed(self) -> None:
        job = local_backend._Job(0)
        job.close()
        job.terminate()
        job.close()

    def test_the_state_folder_is_given_for_bash(self, workspace: Workspace, tmp_path: Path) -> None:
        r"""Every path built on it goes into a bash line, where `\` is an escape."""
        backend = GitBashBackend(workspace, state_dir=tmp_path / "home", bash=Path("bash"))
        assert backend.state_dir == (tmp_path / "home").as_posix()
        assert "\\" not in backend.state_dir


def _agent(
    *backends: CommandBackend, sub_agents: tuple[SimpleNamespace, ...] = ()
) -> SimpleNamespace:
    return SimpleNamespace(
        builtin_tools=[BuiltinTools(backend=backend) for backend in backends],
        sub_agents=list(sub_agents),
    )


class TestTheBackendsOfAnAgent:
    def test_a_sub_agents_own_is_found_after_the_agents(self, workspace: Workspace) -> None:
        own, subs = build_backend("local", workspace), build_backend("local", workspace)
        assert command_backends(_agent(own, sub_agents=(_agent(subs),))) == [own, subs]

    def test_a_shared_one_is_found_once(self, workspace: Workspace) -> None:
        shared = build_backend("local", workspace)
        assert command_backends(_agent(shared, sub_agents=(_agent(shared),))) == [shared]

    def test_agents_that_name_each_other_end(self, workspace: Workspace) -> None:
        backend = build_backend("local", workspace)
        first = _agent(backend)
        first.sub_agents.append(_agent(sub_agents=(first,)))
        assert command_backends(first) == [backend]

    def test_an_agent_without_tools_has_none(self) -> None:
        assert command_backends(SimpleNamespace()) == []

    def test_docker_ones_leave_out_this_machine(self, workspace: Workspace) -> None:
        local, docker = build_backend("local", workspace), build_backend("docker", workspace)
        auto = build_backend("auto", workspace)
        assert docker_backends(_agent(local, docker, auto)) == [docker, auto]

    def test_a_fallback_is_reported_with_its_reason(self, workspace: Workspace) -> None:
        fell_back = build_backend("auto", workspace)
        problem = BackendUnavailableError("Docker is not running.")
        fell_back.fallback = problem  # type: ignore[attr-defined]
        undecided = build_backend("auto", workspace)
        assert fallbacks(_agent(undecided, fell_back)) == [problem]

    def test_without_a_fallback_there_is_nothing_to_report(self, workspace: Workspace) -> None:
        assert fallbacks(_agent(build_backend("local", workspace))) == []
