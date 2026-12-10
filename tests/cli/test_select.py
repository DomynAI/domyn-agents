"""Tests for the arrow-key option selector."""

import asyncio
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import pytest

from domyn.agents.interfaces.cli import Theme
from domyn.agents.interfaces.cli import select as select_mod
from domyn.agents.interfaces.cli.prompt import GoBack, back_key
from domyn.agents.interfaces.cli.select import select

OPTIONS = ["openai", "anthropic", "custom"]


@pytest.fixture
def theme() -> Theme:
    return Theme.build(allow_animation=False)


@pytest.fixture(autouse=True)
def force_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests run without a TTY, which is exactly the fallback path."""
    monkeypatch.setattr(select_mod, "_interactive", lambda theme: False)


class TestNumberedFallback:
    """The wizard must stay drivable from a pipe: scripted installs depend on it."""

    def test_number_picks_the_option(self, theme: Theme) -> None:
        with patch("builtins.input", return_value="2"):
            assert select(MagicMock(), theme, "provider", OPTIONS) == "anthropic"

    def test_name_picks_the_option(self, theme: Theme) -> None:
        with patch("builtins.input", return_value="custom"):
            assert select(MagicMock(), theme, "provider", OPTIONS) == "custom"

    def test_empty_keeps_the_current_value(self, theme: Theme) -> None:
        with patch("builtins.input", return_value=""):
            assert select(MagicMock(), theme, "provider", OPTIONS, current="custom") == "custom"

    def test_empty_without_current_takes_the_first(self, theme: Theme) -> None:
        with patch("builtins.input", return_value=""):
            assert select(MagicMock(), theme, "provider", OPTIONS) == "openai"

    def test_invalid_input_reprompts(self, theme: Theme) -> None:
        with patch("builtins.input", side_effect=["nope", "99", "1"]):
            assert select(MagicMock(), theme, "provider", OPTIONS) == "openai"

    def test_abort_returns_none(self, theme: Theme) -> None:
        with patch("builtins.input", side_effect=EOFError):
            assert select(MagicMock(), theme, "provider", OPTIONS) is None

    def test_descriptions_are_shown(self, theme: Theme) -> None:
        console = MagicMock()
        with patch("builtins.input", return_value="1"):
            select(
                console,
                theme,
                "provider",
                OPTIONS,
                descriptions={"openai": "OpenAI API"},
            )
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list if c.args)
        assert "OpenAI API" in printed

    def test_empty_option_list_returns_none(self, theme: Theme) -> None:
        assert select(MagicMock(), theme, "provider", []) is None


class TestInteractiveGate:
    """Arrow mode must never engage where it cannot work."""

    def test_requires_a_tty(self, theme: Theme, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.undo()  # restore the real _interactive
        fake_stdin: Any = type("S", (), {"isatty": lambda self: False})()
        monkeypatch.setattr("sys.stdin", fake_stdin)
        assert select_mod._interactive(theme) is False


class TestHelpAlias:
    """`-h` is what most people type; it must work everywhere `--help` does."""

    @pytest.mark.parametrize("flag", ["-h", "--help"])
    @pytest.mark.parametrize("command", [[], ["run"], ["setup"], ["skills"]])
    def test_help_flags(self, flag: str, command: list[str]) -> None:
        from typer.testing import CliRunner

        from domyn.agents.cli.cli import app

        result = CliRunner().invoke(app, [*command, flag])
        assert result.exit_code == 0
        assert "Usage:" in result.output


class TestInsideARunningLoop:
    """``/model`` opens the picker from inside the REPL's event loop.

    Same trap as the input editor: prompt_toolkit's synchronous ``run()`` calls
    ``asyncio.run()``, which raises when a loop is already running. The picker
    sidesteps it with ``in_thread=True`` — prompt_toolkit's own worker thread and
    loop — and that only stays true if something checks it asks for one.
    """

    @pytest.mark.asyncio
    async def test_the_arrow_picker_asks_for_its_own_thread(
        self, theme: Theme, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import prompt_toolkit.application

        started: list[bool] = []

        class StubApplication:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def run(self, *, in_thread: bool = False) -> None:
                started.append(in_thread)

            def exit(self) -> None:  # pragma: no cover - not reached by the stub
                pass

        monkeypatch.setattr(prompt_toolkit.application, "Application", StubApplication)
        monkeypatch.setattr(select_mod, "_interactive", lambda theme: True)

        chosen = select(MagicMock(), theme, "provider", OPTIONS, current="anthropic")

        assert started == [True], "the picker must run on its own thread, off the outer loop"
        assert chosen == "anthropic", "it should return the highlighted option"


def test_the_selected_row_is_a_reversed_bar() -> None:
    """A cyan bar with dark text, not cyan text: set by our own style, not inherited
    from prompt_toolkit's built-in rule for a class that happens to be `selected`."""
    from prompt_toolkit.styles import Attrs, Style

    from domyn.agents.interfaces.cli.select import CHOICE_STYLES

    attrs: Attrs = Style.from_dict(CHOICE_STYLES).get_attrs_for_style_str("class:choice-selected")
    assert attrs.reverse and attrs.bold


class TestDigitsInTheArrowPicker:
    """A digit moves the highlight and Enter confirms, as in the session's editor.

    Driven through a real ``Application`` on a pipe: what is under test is the key
    bindings, which a stub has none of.
    """

    def _pick(self, theme: Theme, keys: str, options: list[str]) -> str | None:
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text(keys)
            return select_mod._select_with_arrows(theme, "pick", options, 0, {})

    def test_a_digit_then_enter_picks_that_row(self, theme: Theme) -> None:
        assert self._pick(theme, "3\r", OPTIONS) == "custom"

    def test_two_digits_reach_a_row_past_nine(self, theme: Theme) -> None:
        options = [f"model-{n}" for n in range(1, 13)]
        assert self._pick(theme, "12\r", options) == "model-12"

    def test_a_digit_naming_no_row_leaves_the_highlight(self, theme: Theme) -> None:
        assert self._pick(theme, "\x1b[B9\r", OPTIONS) == "anthropic"


class TestGoingBackInTheArrowPickers:
    """Inside ``back_key`` (the setup wizard) Ctrl-B goes back; Esc cancels everywhere."""

    def _run(self, keys: str, picker: Any) -> Any:
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text(keys)
            return picker()

    def _select(self, theme: Theme) -> Any:
        return lambda: select_mod._select_with_arrows(theme, "pick", OPTIONS, 0, {})

    def _multiselect(self, theme: Theme) -> Any:
        ticks = select_mod._TickList(OPTIONS, None, [])
        return lambda: select_mod._multiselect_with_arrows(theme, "tick", ticks, {})

    def test_ctrl_b_goes_back_from_a_pick_inside_back_key(self, theme: Theme) -> None:
        with back_key(), pytest.raises(GoBack):
            self._run("\x02", self._select(theme))

    def test_ctrl_b_does_nothing_to_a_pick_elsewhere(self, theme: Theme) -> None:
        assert self._run("\x02\r", self._select(theme)) == "openai"

    def test_esc_still_cancels_a_pick_inside_back_key(self, theme: Theme) -> None:
        with back_key():
            assert self._run("\x1b", self._select(theme)) is None

    def test_ctrl_c_still_cancels_a_pick_inside_back_key(self, theme: Theme) -> None:
        with back_key():
            assert self._run("\x03", self._select(theme)) is None

    def test_ctrl_b_goes_back_from_a_tick_list_inside_back_key(self, theme: Theme) -> None:
        with back_key(), pytest.raises(GoBack):
            self._run("\x02", self._multiselect(theme))

    def test_esc_still_cancels_a_tick_list_inside_back_key(self, theme: Theme) -> None:
        with back_key():
            assert self._run("\x1b", self._multiselect(theme)) is None

    def test_a_pick_is_printed_back_inside_back_key(
        self, theme: Theme, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The picker erases itself when it ends, so what stays is printed through the console.
        monkeypatch.setattr(select_mod, "_interactive", lambda theme: True)
        console = MagicMock()

        with back_key():
            chosen = self._run("\x1b[B\r", lambda: select(console, theme, "Provider", OPTIONS))

        assert chosen == "anthropic"
        assert str(console.print.call_args.args[0]) == "  Provider: anthropic"

    def test_a_pick_is_not_printed_back_elsewhere(
        self, theme: Theme, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(select_mod, "_interactive", lambda theme: True)
        console = MagicMock()

        self._run("\r", lambda: select(console, theme, "Provider", OPTIONS))

        console.print.assert_not_called()

    def test_the_hint_names_ctrl_b_only_where_it_goes_back(self, theme: Theme) -> None:
        ticks = select_mod._TickList(OPTIONS, None, [])

        def hint(back: bool) -> str:
            return select_mod.multi_choice_rows(theme, "tick", ticks, 0, back=back)[-1][1]

        assert "ctrl-b back" in hint(True)
        assert "ctrl-b back" not in hint(False)


def test_rows_are_numbered(theme: Theme) -> None:
    rows = select_mod.choice_rows(theme, "pick", OPTIONS, 0, ["enter select"])
    texts = [text.rstrip() for _, text in rows]
    assert any(text.endswith("1. openai") for text in texts)
    assert any(text.endswith("3. custom") for text in texts)


class TestALongListScrolls:
    MANY: ClassVar[list[str]] = [f"option {n}" for n in range(1, 41)]
    # 80 columns, and room for 10 rows under a label, a hint and the terminal's margin.
    SCREEN = (80, 14)

    @staticmethod
    def _options(rows: list[tuple[str, str]]) -> list[str]:
        return [
            text.strip()
            for style, text in rows
            if style.startswith("class:choice-") and ". " in text
        ]

    def test_only_the_rows_that_fit_are_drawn(self, theme: Theme) -> None:
        rows = select_mod.choice_rows(theme, "pick", self.MANY, 0, [], screen=self.SCREEN)
        assert len(self._options(rows)) == 10

    def test_the_window_follows_the_highlight_to_the_end(self, theme: Theme) -> None:
        rows = select_mod.choice_rows(theme, "pick", self.MANY, 39, [], screen=self.SCREEN)
        shown = self._options(rows)
        assert shown[-1].endswith("40. option 40")
        assert len(shown) == 10

    def test_a_cut_list_says_where_the_highlight_is(self, theme: Theme) -> None:
        rows = select_mod.choice_rows(theme, "pick", self.MANY, 24, [], screen=self.SCREEN)
        assert rows[0][1] == "  pick (25/40)\n"

    def test_a_list_that_fits_is_drawn_whole(self, theme: Theme) -> None:
        rows = select_mod.choice_rows(theme, "pick", OPTIONS, 0, [], screen=self.SCREEN)
        assert rows[0][1] == "  pick\n"
        assert len(self._options(rows)) == len(OPTIONS)

    def test_rows_that_wrap_count_for_every_line_they_take(self, theme: Theme) -> None:
        long = [f"{n} " + "word " * 30 for n in range(20)]
        columns, lines = 60, 20
        rows = select_mod.choice_rows(theme, "pick", long, 10, [], screen=(columns, lines))
        drawn = sum(
            select_mod._height(text, columns)
            for style, text in rows
            if style == "class:choice-selected" or style == "class:choice-option"
        )
        # Label and hint are one line each, and the margin is kept free.
        assert drawn + 2 + select_mod._MARGIN_ROWS <= lines
        assert any(style == "class:choice-selected" for style, _ in rows)

    def test_a_row_taller_than_the_screen_is_still_drawn(self, theme: Theme) -> None:
        rows = select_mod.choice_rows(theme, "pick", ["x " * 200] * 3, 1, [], screen=(20, 6))
        assert any(style == "class:choice-selected" for style, _ in rows)

    def test_a_tick_list_scrolls_too(self, theme: Theme) -> None:
        ticks = select_mod._TickList(self.MANY, None, [])
        rows = select_mod.multi_choice_rows(theme, "tick", ticks, 39, screen=self.SCREEN)
        assert rows[0][1] == "  tick (40/40)\n"
        assert sum("option " in text for _, text in rows) == 10


class TestEraseOnCancel:
    def _erased(self, theme: Theme, keys: str, *, erase_on_cancel: bool) -> tuple[Any, bool]:
        from prompt_toolkit.application import Application, create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        seen: list[Application[Any]] = []
        run = Application.run

        def recording(self: Application[Any], *args: Any, **kwargs: Any) -> Any:
            seen.append(self)
            return run(self, *args, **kwargs)

        with (
            patch.object(Application, "run", recording),
            create_pipe_input() as pipe,
            create_app_session(input=pipe, output=DummyOutput()),
        ):
            pipe.send_text(keys)
            chosen = select_mod._select_with_arrows(theme, "pick", OPTIONS, 0, {}, erase_on_cancel)
        return chosen, seen[0].erase_when_done

    def test_a_cancelled_pick_is_taken_off_the_screen_when_asked(self, theme: Theme) -> None:
        assert self._erased(theme, "\x03", erase_on_cancel=True) == (None, True)
        assert self._erased(theme, "\x1b", erase_on_cancel=True) == (None, True)

    def test_a_cancelled_pick_stays_by_default(self, theme: Theme) -> None:
        assert self._erased(theme, "\x03", erase_on_cancel=False) == (None, False)

    def test_a_chosen_row_is_not_erased_by_this_option(self, theme: Theme) -> None:
        assert self._erased(theme, "\r", erase_on_cancel=True) == ("openai", False)


class TestDisabledOptions:
    """An option can be listed, with its reason, and still not be choosable."""

    DISABLED: ClassVar[dict[str, str]] = {"openai": "needs access"}

    def test_the_reason_is_shown(self, theme: Theme) -> None:
        console = MagicMock()
        with patch("builtins.input", return_value="2"):
            select(console, theme, "provider", OPTIONS, disabled=self.DISABLED)
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list if c.args)
        assert "needs access" in printed

    def test_naming_it_asks_again(self, theme: Theme) -> None:
        with patch("builtins.input", side_effect=["1", "openai", "3"]):
            assert select(MagicMock(), theme, "provider", OPTIONS, disabled=self.DISABLED) == (
                "custom"
            )

    def test_empty_opens_on_the_first_usable_option(self, theme: Theme) -> None:
        with patch("builtins.input", return_value=""):
            assert (
                select(MagicMock(), theme, "provider", OPTIONS, disabled=self.DISABLED)
                == "anthropic"
            )

    def test_nothing_usable_returns_none(self, theme: Theme) -> None:
        everything = dict.fromkeys(OPTIONS, "no")
        assert select(MagicMock(), theme, "provider", OPTIONS, disabled=everything) is None
