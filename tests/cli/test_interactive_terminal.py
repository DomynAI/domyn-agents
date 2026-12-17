"""``interactive_terminal()``: whether a person is at the keyboard.

On Windows the ``NUL`` device, which a program started with its input closed gets
(``subprocess.DEVNULL``), reports ``isatty()`` true. The command then took itself for
interactive: it installed the CLI's requirements, asked "Download now?" of nobody and
failed in the line editor. Found by the real command-line test on a Windows runner
(``tests/llm/engines/test_real_cli.py``); the Windows probe itself runs only there, so the
logic around it is driven here through its seam.
"""

import io
from typing import Any

import pytest

from domyn.agents.interfaces.cli import prompt


class _Stream(io.StringIO):
    """A stand-in for stdin that says whether it is a terminal, and which descriptor it is."""

    def __init__(self, tty: bool, fd: int | None = 7) -> None:
        super().__init__()
        self._tty = tty
        self._fd = fd

    def isatty(self) -> bool:
        return self._tty

    def fileno(self) -> int:
        if self._fd is None:
            raise io.UnsupportedOperation("fileno")
        return self._fd


class TestWhetherAStreamIsAConsole:
    def test_off_windows_the_answer_is_always_yes(self) -> None:
        assert prompt._is_console(_Stream(True), windows=False) is True

    def test_on_windows_a_handle_that_is_no_console_is_not_one(self) -> None:
        """`NUL`: a character device that is not a console."""
        asked: list[int] = []

        def probe(fd: int) -> bool:
            asked.append(fd)
            return False

        assert prompt._is_console(_Stream(True, fd=5), windows=True, probe=probe) is False
        assert asked == [5]

    def test_on_windows_a_console_is_one(self) -> None:
        assert prompt._is_console(_Stream(True), windows=True, probe=lambda fd: True) is True

    @pytest.mark.parametrize("fd", [None])
    def test_a_stream_with_no_descriptor_keeps_what_isatty_said(self, fd: int | None) -> None:
        """What tests put in `sys.stdin`: nothing to ask about, nothing is changed."""

        def probe(_fd: int) -> bool:
            raise AssertionError("asked about a stream with no descriptor")

        assert prompt._is_console(_Stream(True, fd=fd), windows=True, probe=probe) is True

    def test_a_probe_that_cannot_look_keeps_what_isatty_said(self) -> None:
        def probe(_fd: int) -> bool:
            raise OSError("bad descriptor")

        assert prompt._is_console(_Stream(True), windows=True, probe=probe) is True

    def test_an_object_that_is_not_a_stream_at_all_is_left_alone(self) -> None:
        assert prompt._is_console(object(), windows=True, probe=lambda fd: False) is True


class TestInteractiveTerminal:
    def _stdin(self, monkeypatch: pytest.MonkeyPatch, stream: Any) -> None:
        monkeypatch.setattr(prompt.sys, "stdin", stream)

    def test_a_pipe_is_not_interactive(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._stdin(monkeypatch, _Stream(False))
        assert prompt.interactive_terminal() is False

    def test_a_terminal_that_is_a_console_is(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._stdin(monkeypatch, _Stream(True))
        monkeypatch.setattr(prompt, "_is_console", lambda stream: True)
        assert prompt.interactive_terminal() is True

    def test_something_that_says_tty_but_is_no_console_is_not(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Windows' `NUL`."""
        self._stdin(monkeypatch, _Stream(True))
        monkeypatch.setattr(prompt, "_is_console", lambda stream: False)
        assert prompt.interactive_terminal() is False

    def test_a_stdin_with_no_isatty_is_not_interactive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._stdin(monkeypatch, object())
        assert prompt.interactive_terminal() is False

    def test_the_real_stdin_of_the_test_run_is_not_interactive_under_pytest_capture(self) -> None:
        # Under capture stdin is not a terminal on any system: the old answer, unchanged.
        assert prompt.interactive_terminal() is False
