"""The line under the banner when the provider reports no window: what is assumed, and
what to set before an answer is cut at the model's limit."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from rich.console import Console

from domyn.agents.cli.commands.run import command
from domyn.agents.interfaces.cli import Theme
from domyn.agents.interfaces.cli import config as cfg
from domyn.agents.loader import load_application_from_file


async def _done(value: int) -> int:
    return value


async def _startup(reported: int | None, monkeypatch: pytest.MonkeyPatch) -> str:
    path = cfg.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    provider = cfg.ProviderConfig(
        type="vllm", url="http://vllm.test/v1/chat/completions", model_name="flint"
    )
    written = cfg.configuration_v1_dict_from(provider, cfg.AgentConfig(), cfg.CompactionConfig())
    path.write_text(yaml.safe_dump(written), encoding="utf-8")
    agent = await load_application_from_file(str(path))
    buffer = io.StringIO()
    monkeypatch.setattr(command, "console", Console(file=buffer, width=400, force_terminal=False))

    with (
        patch("domyn.agents.llm.vllm.VLLMProvider.fetch_context_window", return_value=reported),
        patch.object(command, "Repl", new=MagicMock(return_value=MagicMock())) as repl,
    ):
        repl.return_value.run = MagicMock(return_value=_done(0))
        await command.start_session(
            agent,
            Theme.build(allow_animation=False),
            initial_prompt=None,
            verbose=False,
            show_status=True,
            config=written,
            config_file=Path(path),
        )
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_an_assumed_window_is_named_with_what_to_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown = await _startup(None, monkeypatch)
    assert "Context window not reported by the provider: 150,000 tokens assumed" in shown
    assert "Set `context_window`" in shown


@pytest.mark.asyncio
async def test_a_reported_window_says_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = await _startup(262_144, monkeypatch)
    assert "Context window not reported" not in shown
