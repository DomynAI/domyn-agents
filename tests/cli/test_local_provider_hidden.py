"""Domyn Edge on this machine is not offered yet: no row in the provider picker, no
`domyn engine` in `--help`. A configuration that already says `type: local` still works."""

import pytest
from rich.console import Console
from typer.testing import CliRunner

from domyn.agents.cli.cli import app
from domyn.agents.interfaces.cli import Theme, setup


def _offered(monkeypatch: pytest.MonkeyPatch, current: str) -> list[str]:
    seen: list[str] = []

    def fake_select(console, theme, title, options, **kwargs):  # type: ignore[no-untyped-def]
        seen.extend(options)
        return options[0]

    monkeypatch.setattr(setup, "_select", fake_select)
    setup._choose_provider(Console(), Theme.build(allow_animation=False), current)
    return seen


def test_the_picker_has_no_local_row(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "local" not in _offered(monkeypatch, "domyn")


def test_not_even_a_config_already_local_gets_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "local" not in _offered(monkeypatch, "local")


def test_the_blurb_says_beta() -> None:
    assert setup._PROVIDER_BLURB["local"].endswith("(beta)")


def test_engine_is_not_in_the_help() -> None:
    out = CliRunner().invoke(app, ["--help"]).output
    assert "engine" not in out
    # Hidden, not removed: it still runs for whoever types it.
    assert CliRunner().invoke(app, ["engine", "--help"]).exit_code == 0
