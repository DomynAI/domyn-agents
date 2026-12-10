"""The provider picker lists `domyn` greyed out when the platform SDK is missing."""

from typing import Any

import pytest

from domyn.agents.interfaces.cli import Theme, setup


def _capture(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake(console: Any, theme: Any, label: str, options: list[str], **kwargs: Any) -> str:
        seen.update(kwargs, options=options)
        return "openai"

    monkeypatch.setattr(setup, "_select", fake)
    return seen


def test_domyn_is_disabled_without_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup, "sdk_installed", lambda: False)
    seen = _capture(monkeypatch)
    setup._choose_provider(None, Theme.build(allow_animation=False), "openai")  # type: ignore[arg-type]
    assert "domyn" in seen["options"]
    assert set(seen["disabled"]) == {"domyn"}


def test_nothing_is_disabled_with_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup, "sdk_installed", lambda: True)
    seen = _capture(monkeypatch)
    setup._choose_provider(None, Theme.build(allow_animation=False), "openai")  # type: ignore[arg-type]
    assert not seen["disabled"]
