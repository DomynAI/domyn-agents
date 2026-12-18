"""The banner is skipped when any session started or ended in the last five minutes."""

import json

from domyn.agents.interfaces.cli import config as cli_config
from domyn.agents.interfaces.cli import global_state
from domyn.agents.interfaces.cli.global_state import (
    BANNER_QUIET_SECONDS,
    banner_is_due,
    touch_last_session,
)


def _file():
    return cli_config.GLOBAL_DIR / global_state.GLOBAL_STATE_FILENAME


class TestTheBanner:
    def test_is_due_when_nothing_was_recorded(self) -> None:
        assert banner_is_due() is True

    def test_is_quiet_right_after_a_session(self) -> None:
        touch_last_session(now=1000.0)
        assert banner_is_due(now=1000.0 + BANNER_QUIET_SECONDS - 1) is False

    def test_is_due_again_after_the_window(self) -> None:
        touch_last_session(now=1000.0)
        assert banner_is_due(now=1000.0 + BANNER_QUIET_SECONDS) is True

    def test_a_later_session_moves_the_clock_for_every_reader(self) -> None:
        touch_last_session(now=1000.0)
        touch_last_session(now=5000.0)
        assert banner_is_due(now=5000.0 + 60) is False

    def test_a_clock_set_back_is_due(self) -> None:
        touch_last_session(now=5000.0)
        assert banner_is_due(now=1000.0) is True

    def test_garbage_is_due(self) -> None:
        _file().parent.mkdir(parents=True, exist_ok=True)
        for text in ("not json", "[]", '{"last_session_at": "soon"}', '{"last_session_at": true}'):
            _file().write_text(text, encoding="utf-8")
            assert banner_is_due() is True

    def test_keeps_keys_it_does_not_know(self) -> None:
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text('{"other": 1}', encoding="utf-8")
        touch_last_session(now=1.0)
        assert json.loads(_file().read_text(encoding="utf-8")) == {
            "other": 1,
            "last_session_at": 1.0,
        }
