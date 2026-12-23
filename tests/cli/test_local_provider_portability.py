"""A `type: local` project travels, and the flags that govern its server reach every command.

Two things that were only checked by hand: that an exported project of the local provider
imports as it was written (it names nothing a machine decides), and that
`--allow-local-download` / `--stop-local-engine` and their environment variables arrive in
the session or the service of `run`, `run-headless`, `serve` and `connect`, not only of
`engine start`. `run-headless` has both on by default, since nobody is there to answer.
"""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from domyn.agents.cli.cli import app
from domyn.agents.cli.commands.run import command as run_module
from domyn.agents.cli.commands.run_headless import command as run_headless
from domyn.agents.cli.commands.serve import command as serve_module
from domyn.agents.interfaces.cli import config as cfg
from domyn.agents.interfaces.cli.export import export_configuration
from domyn.agents.interfaces.cli.local_engine import (
    ALLOW_DOWNLOAD_ENV,
    STOP_ENGINE_ENV,
    LocalEnginePolicy,
)
from domyn.agents.interfaces.cli.project_import import import_project
from domyn.agents.llm import LLMProviderFactory, LocalProvider
from tests.cli.test_repl_session import _agent


def _local_config() -> dict[str, Any]:
    """The configuration `domyn setup` writes for the local provider."""
    provider = cfg.ProviderConfig(
        type="local", model_name="domyn-edge", quant="q8_0", context_window=65536
    )
    return cfg.configuration_v1_dict_from(provider, cfg.AgentConfig(), cfg.CompactionConfig())


class TestAnExportedLocalProject:
    def test_it_imports_with_the_provider_exactly_as_it_was_written(self, tmp_path: Path) -> None:
        config = _local_config()
        written = config["llm_providers"][0]
        shared = tmp_path / "shared"

        export_configuration(config, shared, cwd=tmp_path)
        imported = import_project(shared, tmp_path / "new")

        assert imported.config["llm_providers"][0] == written
        assert written["type"] == "local"
        assert (written["quant"], written["context_window"]) == ("q8_0", 65536)

    def test_nothing_a_machine_decides_is_in_it(self, tmp_path: Path) -> None:
        config = _local_config()
        shared = tmp_path / "shared"

        export_configuration(config, shared, cwd=tmp_path)
        exported = (shared / "config.yaml").read_text(encoding="utf-8")

        for machine_specific in ("url:", "api_key", "http://", "/Users/", str(tmp_path)):
            assert machine_specific not in exported

    def test_the_imported_provider_builds_the_same_provider(self, tmp_path: Path) -> None:
        config = _local_config()
        shared = tmp_path / "shared"
        export_configuration(config, shared, cwd=tmp_path)

        entry = import_project(shared, tmp_path / "new").config["llm_providers"][0]
        built = LLMProviderFactory.from_config(entry)

        assert isinstance(built, LocalProvider)
        assert (built.quant, built.context_window) == ("q8_0", 65536)
        assert built.url == "" and built.api_key is None
        assert cfg.is_configuration_v1_usable(import_project_config(tmp_path, config))


def import_project_config(tmp_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    shared = tmp_path / "again"
    export_configuration(config, shared, cwd=tmp_path)
    return import_project(shared, tmp_path / "again-new").config


# What each command is given: the policy it hands to its session, or sets for its service.
def _run_policy(monkeypatch: pytest.MonkeyPatch, args: list[str], env: dict[str, str]) -> Any:
    seen: dict[str, Any] = {}

    async def resolve(*_args: object, **_kwargs: object) -> tuple[Any, dict]:
        return _agent(), {}

    async def start(agent: Any, theme: Any, **kwargs: Any) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(run_module, "resolve_agent_from_file", resolve)
    monkeypatch.setattr(run_module, "start_session", start)
    result = CliRunner().invoke(app, ["run", "--no-banner", *args], env=env, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return seen["local_engine"]


def _headless_policy(
    monkeypatch: pytest.MonkeyPatch, args: list[str], env: dict[str, str], tmp_path: Path
) -> Any:
    seen: dict[str, Any] = {}

    async def start(agent: Any, theme: Any, **kwargs: Any) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(run_headless, "start_session", start)
    monkeypatch.setenv("LOCAL_PORTABILITY_KEY", "sk-test")
    command = [
        "run-headless",
        "--model_url",
        "http://llm.example/v1",
        "--api-key-env",
        "LOCAL_PORTABILITY_KEY",
        "--model_name",
        "m",
        "--state-dir",
        str(tmp_path / "state"),
        *args,
        "a task",
    ]
    result = CliRunner().invoke(app, command, env=env, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return seen["local_engine"]


def _service_policy(
    monkeypatch: pytest.MonkeyPatch, command: list[str], env: dict[str, str]
) -> Any:
    """What a served agent's local provider is allowed, read where the service starts."""
    seen: dict[str, Any] = {}

    def remember(*_args: object, **_kwargs: object) -> None:
        seen["policy"] = serve_module._policy

    monkeypatch.setattr(serve_module, "_serve_rest", remember)
    monkeypatch.setattr(serve_module, "_serve_relay", remember)
    monkeypatch.setattr(serve_module, "_serve_multi", remember)
    result = CliRunner().invoke(app, command, env=env, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return seen["policy"]


@pytest.fixture(params=["run", "serve", "connect"])
def policy_of(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """``policy_of(flags, env)``: the `LocalEnginePolicy` the command in question ends up with."""

    def get(flags: list[str], env: dict[str, str]) -> LocalEnginePolicy:
        match request.param:
            case "run":
                return _run_policy(monkeypatch, flags, env)  # type: ignore[no-any-return]
            case "serve":
                return _service_policy(monkeypatch, ["serve", "agent.py", *flags], env)  # type: ignore[no-any-return]
            case _:
                return _service_policy(monkeypatch, ["connect", "module:symbol", *flags], env)  # type: ignore[no-any-return]

    return get


class TestTheFlagsReachEveryCommand:
    @pytest.mark.parametrize(
        ("flags", "env", "allow_download", "stop_on_exit"),
        [
            pytest.param([], {}, False, False, id="neither"),
            pytest.param(["--allow-local-download"], {}, True, False, id="allow"),
            pytest.param(["--stop-local-engine"], {}, False, True, id="stop"),
            pytest.param(
                ["--allow-local-download", "--stop-local-engine"], {}, True, True, id="both"
            ),
            pytest.param(
                [], {ALLOW_DOWNLOAD_ENV: "1", STOP_ENGINE_ENV: "1"}, True, True, id="variables"
            ),
            pytest.param(
                [],
                {ALLOW_DOWNLOAD_ENV: "0", STOP_ENGINE_ENV: "false"},
                False,
                False,
                id="variables-set-to-false",
            ),
        ],
    )
    def test_the_flags_and_their_variables(  # type: ignore[no-untyped-def]
        self,
        policy_of,
        flags: list[str],
        env: dict[str, str],
        allow_download: bool,
        stop_on_exit: bool,
    ) -> None:
        policy = policy_of(flags, env)

        assert policy.allow_download is allow_download
        assert policy.stop_on_exit is stop_on_exit

    def test_only_run_may_ask(self, policy_of, request: pytest.FixtureRequest) -> None:  # type: ignore[no-untyped-def]
        """`serve` and `connect` never ask: the question would hold every space served."""
        command = request.node.callspec.params["policy_of"]

        assert policy_of([], {}).ask is (command == "run")


class TestRunHeadlessDownloadsByDefault:
    """Nobody answers a headless run, even with a terminal attached (`docker run -t`,
    tmux, CI): asking before downloading would wait forever. The server is left running,
    as for `domyn run`: headless runs side by side share it, and the first to end would
    stop it under the others."""

    def test_without_flags_it_downloads_and_leaves_the_server_running(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        assert _headless_policy(monkeypatch, [], {}, tmp_path) == LocalEnginePolicy(
            allow_download=True, stop_on_exit=False, ask=False
        )

    def test_ask_local_download_turns_the_download_off(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        assert _headless_policy(
            monkeypatch, ["--ask-local-download"], {}, tmp_path
        ) == LocalEnginePolicy(allow_download=False, stop_on_exit=False, ask=False)

    def test_stop_local_engine_turns_the_stop_on(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        assert _headless_policy(
            monkeypatch, ["--stop-local-engine"], {}, tmp_path
        ) == LocalEnginePolicy(allow_download=True, stop_on_exit=True, ask=False)

    def test_a_variable_set_to_false_turns_them_off(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        env = {ALLOW_DOWNLOAD_ENV: "0", STOP_ENGINE_ENV: "false"}
        assert _headless_policy(monkeypatch, [], env, tmp_path) == LocalEnginePolicy(
            allow_download=False, stop_on_exit=False, ask=False
        )
