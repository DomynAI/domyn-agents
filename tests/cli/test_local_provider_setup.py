"""`domyn setup` offering Domyn Edge on this machine: the quant and context it suggests,
the quant and context the user gives instead, and what it writes.

Nothing is downloaded or started by setup: the estimates are arithmetic over the memory
the operating system reports.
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


@pytest.fixture(autouse=True)
def local_row_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """The picker does not offer `local` yet; these tests are about what happens once it is
    chosen, so they show the row."""
    monkeypatch.setattr(setup, "_HIDDEN_PROVIDERS", ())


@pytest.fixture
def theme() -> Theme:
    return Theme.build(allow_animation=False)


# Declining the recommendation: then the quant and the context are asked.
CUSTOM = ["local", "no"]


def _run(
    theme: Theme, tmp_path: Path, answers: list[Any], existing: dict | None = None
) -> tuple[dict | None, str]:
    buffer = io.StringIO()
    with patch("builtins.input", side_effect=answers):
        result = setup.run_setup(
            Console(file=buffer, width=200),
            theme,
            existing=existing,
            path=tmp_path / "config.yaml",
        )
    return result, buffer.getvalue()


class TestChoosingIt:
    def test_it_is_a_provider_in_the_menu_after_the_others(self) -> None:
        assert list(cfg.PROVIDER_HINTS)[-1] == "local"
        assert setup._PROVIDER_BLURB["local"] == "run Domyn Edge on this machine (beta)"

    def test_enter_takes_the_recommendation_and_writes_it(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        # provider, the proposal (Enter), then max tokens (Enter): nothing else is asked.
        result, shown = _run(theme, tmp_path, ["local"] + [""] * 30)

        assert result is not None
        provider = result["llm_providers"][0]
        assert provider == {
            "name": "default_provider",
            "type": "local",
            "model_name": "domyn-edge",
            "quant": "bf16",
            "context_window": 131072,
            "generation_params": {"max_tokens": 16000},
            "body": {"max_tokens": 16000},
        }
        text = " ".join(shown.split())
        for question in ("URL", "API key", "Context window", "quant:", "Checking whether"):
            assert question not in text
        assert "Recommended for this machine: bf16, 128k context, about 21.1 GiB" in text
        assert "(7.3 GiB download)" in text
        assert "Use the recommended setup?" in text
        assert "Domyn Edge will run on this machine (bf16, 128k context, about" in text
        assert "downloaded on the first `domyn run`" in text
        assert "`domyn engine stop`" in text

    def test_declined_the_quant_and_the_context_given_are_written(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        result, shown = _run(theme, tmp_path, [*CUSTOM, "bf16", "32768"] + [""] * 30)

        assert result is not None
        provider = result["llm_providers"][0]
        assert (provider["quant"], provider["context_window"]) == ("bf16", 32768)
        text = " ".join(shown.split())
        assert "Domyn Edge quant:" in text
        assert "q8_0 — 3.9 GiB download, about 5.7 GiB of memory at 16k tokens to 31.4" in text
        assert "bf16 — 7.3 GiB download, about 9.1 GiB of memory at 16k tokens to 34.9" in text
        assert "Context window (tokens, 16384 to 262144)" in text
        assert "Domyn Edge will run on this machine (bf16, 32k context" in text

    def test_any_number_of_tokens_in_range_is_taken_and_anything_else_asked_again(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        result, shown = _run(
            theme, tmp_path, [*CUSTOM, "q8_0", "abc", "1000", "100000"] + [""] * 30
        )

        text = " ".join(shown.split())
        assert "Not a number: 'abc'" in text
        assert "from 16384 to 262144 tokens, not 1000" in text
        assert result is not None
        assert result["llm_providers"][0]["context_window"] == 100000

    def test_a_context_over_the_estimate_is_warned_and_still_written(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        result, shown = _run(theme, tmp_path, [*CUSTOM, "bf16", "262144"] + [""] * 30)

        text = " ".join(shown.split())
        assert "bf16 with 262144 tokens of context needs about 34.9 GiB" in text
        assert "more than this machine has for it (about 25.2 GiB)" in text
        assert result is not None
        provider = result["llm_providers"][0]
        assert (provider["quant"], provider["context_window"]) == ("bf16", 262144)

    def test_the_context_opens_on_the_largest_that_fits_the_chosen_quant(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        # bf16 at 256k is over the estimate on this machine: 128k is the largest that fits.
        result, _ = _run(theme, tmp_path, [*CUSTOM, "bf16"] + [""] * 30)

        assert result is not None
        assert result["llm_providers"][0]["context_window"] == 131072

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
        result, _ = _run(theme, tmp_path, ["local", "", "4000"] + [""] * 30)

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
    def test_a_small_one_is_warned_and_asked_the_quant_and_context_directly(
        self, theme: Theme, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(hardware, "total_memory", lambda: 6 * GIB)

        result, shown = _run(theme, tmp_path, ["local"] + [""] * 30)

        text = " ".join(shown.split())
        assert "None of the options is estimated to fit" in text and "(about 4.2 GiB)" in text
        assert "Use the recommended setup?" not in text
        assert "Domyn Edge quant:" in text
        assert "[16384]" in text  # the smallest context, as nothing fits
        assert result is not None
        provider = result["llm_providers"][0]
        assert (provider["quant"], provider["context_window"]) == ("q4_k_m", 16384)

    def test_why_an_unsupported_platform_cannot_choose_it(
        self, theme: Theme, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def disabled() -> dict[str, str]:
            seen: dict[str, Any] = {}

            def pick(*_args: Any, **kwargs: Any) -> str:
                seen.update(kwargs)
                return "openai"

            monkeypatch.setattr(setup, "_select", pick)
            setup._choose_provider(None, theme, "openai")  # type: ignore[arg-type]
            return dict(seen["disabled"])

        assert "local" not in disabled()

        monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
        assert "Intel Macs are not supported" in disabled()["local"]

        monkeypatch.setattr(hardware, "PLATFORM", "linux")
        monkeypatch.setattr(hardware, "is_musl", lambda: True)
        assert "musl" in disabled()["local"]

    def test_going_back_from_the_proposal_returns_to_the_choice_of_provider(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        # Nothing is saved for the abandoned provider.
        result, _ = _run(
            theme, tmp_path, ["local", GoBack(), "openai", "", "sk", "gpt-test"] + [""] * 30
        )
        assert result is not None
        assert result["llm_providers"][0]["model_name"] == "gpt-test"

    def test_going_back_from_the_context_asks_the_quant_again(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        result, shown = _run(
            theme, tmp_path, [*CUSTOM, "bf16", GoBack(), "q8_0", "20000"] + [""] * 30
        )

        assert " ".join(shown.split()).count("Domyn Edge quant:") == 2
        assert result is not None
        provider = result["llm_providers"][0]
        assert (provider["quant"], provider["context_window"]) == ("q8_0", 20000)


class TestRunningSetupAgain:
    def test_the_saved_local_provider_is_read_back_and_kept(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        first, _ = _run(theme, tmp_path, ["local"] + [""] * 30)
        assert first is not None
        provider, _, _ = cfg.current_settings_from(first)

        assert (provider.type, provider.model_name, provider.url) == ("local", "domyn-edge", None)
        assert (provider.quant, provider.context_window) == ("bf16", 131072)
        assert cfg.is_configuration_v1_usable(first)

    def test_declined_it_opens_on_the_saved_quant_and_context(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        first, _ = _run(theme, tmp_path, [*CUSTOM, "q8_0", "32768"] + [""] * 30)

        # provider (Enter: local), decline the recommendation, then Enter on both.
        again, shown = _run(theme, tmp_path, ["", "no"] + [""] * 40, existing=first)

        assert "choice [q8_0]" in shown and "[32768]" in shown
        assert again is not None
        assert again["llm_providers"][0]["context_window"] == 32768

    def test_the_kept_model_is_shown_with_its_quant_and_window(
        self, theme: Theme, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first, _ = _run(theme, tmp_path, [*CUSTOM, "q8_0", "65536"] + [""] * 30)
        shown_sections: list[list[str]] = []

        def keep(console: Any, theme: Any, name: str, lines: list[str], **_: Any) -> bool:
            if name == "model":
                shown_sections.append(lines)
            return name == "model"

        monkeypatch.setattr(setup, "_keep", keep)

        again, _ = _run(theme, tmp_path, [""] * 40, existing=first)

        assert "quant: q8_0" in shown_sections[0]
        assert "context window: 64k" in shown_sections[0]
        assert again is not None
        assert again["llm_providers"][0]["context_window"] == 65536

    def test_the_config_names_the_choice_and_nothing_else_of_the_machine(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        result, _ = _run(theme, tmp_path, ["local"] + [""] * 30)

        assert result is not None
        provider = result["llm_providers"][0]
        assert {"quant", "context_window"} <= set(provider)
        for key in ("url", "api_key", "vision", "path"):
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

        agent, raw, servers = await load_session_agent(
            path, SessionOptions(local_engine=LocalEnginePolicy(allow_download=True))
        )

        assert isinstance(agent.llm_provider, LocalProvider)
        assert agent.llm_provider.url.startswith("http://127.0.0.1:19001")
        assert asked[0]["allow_download"] is True
        assert raw["llm_providers"][0]["type"] == "local"
        # The server is handed back, so the session can stop it on exit.
        assert [server.port for server in servers] == [19001]
