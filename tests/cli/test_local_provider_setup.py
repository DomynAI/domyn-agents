"""`domyn setup` offering Domyn Edge on this machine: what it asks, what it writes, and
how it sends the user back to the choice of provider when the machine is too small.

Nothing is downloaded or started by setup: the check is arithmetic over the memory the
operating system reports.
"""

import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from rich.console import Console

from domyn.agents.interfaces.cli import Theme, setup
from domyn.agents.interfaces.cli import config as cfg
from domyn.agents.interfaces.cli import select as select_mod
from domyn.agents.interfaces.cli.prompt import GoBack
from domyn.agents.llm.engines import hardware
from domyn.agents.llm.engines.manifest import GIB


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "GLOBAL_DIR", tmp_path / "home" / ".domyn")
    monkeypatch.setattr(select_mod, "_interactive", lambda theme: False)
    for name in ("OPENAI_API_KEY", "VLLM_API_KEY", "LLM_API_KEY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    # An Apple Silicon Mac with 36 GiB, whatever machine the suite runs on.
    monkeypatch.setattr(hardware, "PLATFORM", "darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hardware, "total_memory", lambda: 36 * GIB)
    monkeypatch.setattr(hardware, "is_musl", lambda: False)
    monkeypatch.delenv(hardware.VARIANT_ENV, raising=False)


@pytest.fixture
def theme() -> Theme:
    return Theme.build(allow_animation=False)


def _run(theme: Theme, tmp_path: Path, answers: list[Any]) -> tuple[dict | None, str]:
    buffer = io.StringIO()
    with patch("builtins.input", side_effect=answers):
        result = setup.run_setup(
            Console(file=buffer, width=200), theme, path=tmp_path / "config.yaml"
        )
    return result, buffer.getvalue()


class TestChoosingIt:
    def test_it_is_a_provider_in_the_menu_after_the_others(self) -> None:
        assert list(cfg.PROVIDER_HINTS)[-1] == "local"
        assert setup._PROVIDER_BLURB["local"] == "run Domyn Edge on this machine"

    def test_it_asks_for_no_url_key_model_window_or_image_check(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        # provider, then max tokens (Enter): nothing else of the model section is asked.
        result, shown = _run(theme, tmp_path, ["local"] + [""] * 30)

        assert result is not None
        provider = result["llm_providers"][0]
        assert provider == {
            "name": "default_provider",
            "type": "local",
            "model_name": "domyn-edge",
            "generation_params": {"max_tokens": 16000},
            "body": {"max_tokens": 16000},
        }
        for question in ("URL", "API key", "Context window", "Checking whether the model reads"):
            assert question not in shown
        assert "Domyn Edge will run on this machine" in shown
        assert "downloaded on the first `domyn run`" in shown

    def test_the_fit_is_said_with_the_context_and_the_memory(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        _, shown = _run(theme, tmp_path, ["local"] + [""] * 30)
        assert "q8_0, up to 256k context, about" in shown and "GiB" in shown
        assert "`domyn engine stop`" in shown

    def test_nothing_is_downloaded_or_started_while_setting_up(
        self, theme: Theme, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from domyn.agents.llm.engines import local_engine

        def forbidden(*_: Any, **__: Any) -> None:
            raise AssertionError("setup touched the network or started a process")

        monkeypatch.setattr(local_engine, "download", forbidden)
        monkeypatch.setattr(local_engine.srv, "spawn", forbidden)

        result, _ = _run(theme, tmp_path, ["local"] + [""] * 30)

        assert result is not None

    def test_the_max_tokens_question_is_still_asked_and_written(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        result, _ = _run(theme, tmp_path, ["local", "4000"] + [""] * 30)

        assert result is not None
        assert result["llm_providers"][0]["generation_params"] == {"max_tokens": 4000}

    def test_a_key_in_the_environment_is_not_written_into_the_config(
        self, theme: Theme, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM_API_KEY", "sk-something")

        result, _ = _run(theme, tmp_path, ["local"] + [""] * 30)

        assert result is not None
        assert "api_key" not in result["llm_providers"][0]
        assert "sk-something" not in str(result)


class TestAMachineThatCannotRunIt:
    def test_a_small_one_is_told_why_and_sent_back_to_the_choice_of_provider(
        self, theme: Theme, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(hardware, "total_memory", lambda: 6 * GIB)

        # local -> too small -> back at the choice -> openai, its url, key and model.
        result, shown = _run(
            theme, tmp_path, ["local", "openai", "", "sk-test", "gpt-test"] + [""] * 30
        )

        assert result is not None
        assert result["llm_providers"][0]["type"] == "openai"
        text = " ".join(shown.split())
        assert "Domyn Edge needs about 8.0 GiB of memory" in text
        assert "Choose another model provider" in text
        assert text.count("Select a model provider") == 2

    def test_why_an_unsupported_platform_cannot_choose_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert setup._local_unavailable() is None

        monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
        assert "Intel Macs are not supported" in str(setup._local_unavailable())

        monkeypatch.setattr(hardware, "PLATFORM", "linux")
        monkeypatch.setattr(hardware, "is_musl", lambda: True)
        assert "musl" in str(setup._local_unavailable())

    def test_going_back_from_the_fit_check_is_what_the_wizard_does_with_ctrl_b(
        self, theme: Theme, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The step raises GoBack itself: nothing is saved for the abandoned provider.
        monkeypatch.setattr(hardware, "total_memory", lambda: 6 * GIB)
        result, _ = _run(
            theme, tmp_path, ["local", GoBack(), "openai", "", "sk", "gpt-test"] + [""] * 30
        )
        assert result is not None
        assert result["llm_providers"][0]["model_name"] == "gpt-test"


class TestRunningSetupAgain:
    def test_the_saved_local_provider_is_read_back_and_kept(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        first, _ = _run(theme, tmp_path, ["local"] + [""] * 30)
        assert first is not None
        provider, _, _ = cfg.current_settings_from(first)

        assert (provider.type, provider.model_name, provider.url) == ("local", "domyn-edge", None)
        assert cfg.is_configuration_v1_usable(first)

    def test_the_config_names_nothing_a_machine_decides(self, theme: Theme, tmp_path: Path) -> None:
        result, _ = _run(theme, tmp_path, ["local"] + [""] * 30)

        assert result is not None
        provider = result["llm_providers"][0]
        for key in ("url", "api_key", "context_window", "vision", "path"):
            assert key not in provider


class TestReloadingASessionThatUsesIt:
    """A reload rebuilds the agent from the file (`load_session_agent`): the new provider
    is bound to the running server like the first one was, or its first request would fail."""

    @pytest.mark.asyncio
    async def test_the_agent_is_rebuilt_and_prepared_with_the_sessions_permission(
        self, theme: Theme, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import yaml

        from domyn.agents.cli.commands.run.command import SessionOptions, load_session_agent
        from domyn.agents.interfaces.cli.local_engine import LocalEnginePolicy
        from domyn.agents.llm import LocalProvider
        from domyn.agents.llm.engines import RunningServer

        result, _ = _run(theme, tmp_path, ["local"] + [""] * 30)
        assert result is not None
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(result), encoding="utf-8")
        asked: list[dict[str, Any]] = []

        async def prepare(self: LocalProvider, **kwargs: Any) -> RunningServer:
            asked.append(kwargs)
            self.url = "http://127.0.0.1:19001/v1/chat/completions"
            return RunningServer(
                url=self.url, port=19001, alias="domyn-edge", context=65536, quant="q8_0",
                started_here=False, pid=1,
            )  # fmt: skip

        monkeypatch.setattr(LocalProvider, "prepare", prepare)
        monkeypatch.setattr(
            "domyn.agents.interfaces.cli.local_engine.interactive_terminal", lambda: False
        )

        agent, raw = await load_session_agent(
            path, SessionOptions(local_engine=LocalEnginePolicy(allow_download=True))
        )

        assert isinstance(agent.llm_provider, LocalProvider)
        assert agent.llm_provider.url.startswith("http://127.0.0.1:19001")
        assert asked[0]["allow_download"] is True
        assert raw["llm_providers"][0]["type"] == "local"
