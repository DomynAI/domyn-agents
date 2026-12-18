"""``domyn engine``: the local Domyn Edge server, without an agent."""

from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from domyn.agents.cli.commands.engine import command as engine_command
from domyn.agents.cli.commands.engine.command import engine_app
from domyn.agents.interfaces.cli import local_engine as ui
from domyn.agents.llm.engines import (
    DoesNotFitError,
    Download,
    DownloadNotAllowedError,
    EngineStatus,
    LocalEngine,
    RunningServer,
)
from domyn.agents.llm.engines import server as srv
from domyn.agents.llm.engines.manifest import load_model

runner = CliRunner()

# Paths are printed as the platform writes them: `\home\x\...` on Windows.
FAKE_HOME = Path("/home/x/.domyn")

STATE = srv.ServerState(
    pid=42, port=19003, alias="domyn-edge", build=13304, quant="q8_0", context=262144,
    variant="metal", model_path="/m", idle_seconds=900, started_at=0.0,
    process_started=0.0,
)  # fmt: skip


class FakeEngine:
    """Records what the commands ask of the real one."""

    calls: list[tuple[str, dict[str, Any]]]
    running: bool = False
    pending_items: ClassVar[list[Download]] = []
    fail: Exception | None = None
    too_small: bool = False
    warn: str = ""

    def __init__(self) -> None:
        self.model = load_model()
        self.engines_dir = FAKE_HOME / "engines"
        self.models_dir = FAKE_HOME / "models"

    def _record(self, name: str, **kwargs: Any) -> None:
        type(self).calls.append((name, kwargs))
        if type(self).fail is not None:
            raise type(self).fail

    def current(self) -> srv.ServerState | None:
        return STATE if type(self).running else None

    def pending(self, quant: str) -> list[Download]:
        return type(self).pending_items

    def check_fits(self, quant: str | None = None) -> Any:
        if type(self).too_small:
            raise DoesNotFitError("Domyn Edge needs about 8.0 GiB of memory")
        return self.plan(quant or "q8_0", 131072)

    def plan(self, quant: str, context: int) -> Any:
        return LocalEngine(model=self.model).plan(quant, context)

    def install(self, **kwargs: Any) -> Any:
        self._record("install", quant=kwargs["quant"])
        return self.model.file_for(kwargs["quant"])

    def ensure_running(self, **kwargs: Any) -> RunningServer:
        self._record(
            "start",
            allow=kwargs["allow_download"],
            quant=kwargs["quant"],
            context=kwargs["context"],
        )
        if kwargs["on_warning"] and type(self).warn:
            kwargs["on_warning"](type(self).warn)
        return RunningServer(
            url="u", port=19003, alias="domyn-edge", context=262144, quant="q8_0",
            started_here=not type(self).running, pid=42,
        )  # fmt: skip

    def stop(self) -> bool:
        self._record("stop")
        return type(self).running

    def status(self) -> EngineStatus:
        return EngineStatus(
            running=type(self).running,
            state=STATE if type(self).running else None,
            sleeping=False,
            engines=["b13304-macos-arm64-metal"],
            models=["domyn-edge-q8_0"],
            engines_dir=self.engines_dir,
            models_dir=self.models_dir,
            log=self.engines_dir / "domyn-edge.log",
        )

    def remove(self, *, keep_model: bool = False) -> list[Path]:
        self._record("remove", keep_model=keep_model)
        return [self.engines_dir / "llama.cpp"]


@pytest.fixture(autouse=True)
def fake(monkeypatch: pytest.MonkeyPatch) -> type[FakeEngine]:
    FakeEngine.calls = []
    FakeEngine.running = False
    FakeEngine.pending_items = []
    FakeEngine.fail = None
    FakeEngine.too_small = False
    FakeEngine.warn = ""
    monkeypatch.setattr(engine_command, "LocalEngine", FakeEngine)
    monkeypatch.setattr(ui, "LocalEngine", FakeEngine, raising=False)
    monkeypatch.setattr(engine_command, "interactive_terminal", lambda: False)
    return FakeEngine


def _out(result: Any) -> str:
    return " ".join(result.output.split())


class TestInstall:
    def test_it_installs_and_says_where_and_what_next(self, fake: type[FakeEngine]) -> None:
        result = runner.invoke(engine_app, ["install"])

        assert result.exit_code == 0
        assert fake.calls == [("install", {"quant": "q8_0"})]  # the recommendation
        assert f"Domyn Edge (q8_0) is installed in {FAKE_HOME / 'models'}" in _out(result)

    def test_a_quant_can_be_named(self, fake: type[FakeEngine]) -> None:
        runner.invoke(engine_app, ["install", "--quant", "bf16"])
        assert fake.calls == [("install", {"quant": "bf16"})]

    def test_a_machine_too_small_exits_one_with_the_reason(self, fake: type[FakeEngine]) -> None:
        fake.too_small = True

        result = runner.invoke(engine_app, ["install"])

        assert result.exit_code == 1 and "needs about 8.0 GiB" in result.output
        assert fake.calls == []


class TestStart:
    def test_it_starts_and_reports_the_port(self, fake: type[FakeEngine]) -> None:
        result = runner.invoke(engine_app, ["start", "--allow-local-download"])

        assert result.exit_code == 0
        # Neither given: the recommendation for this machine.
        assert fake.calls == [("start", {"allow": True, "quant": "q8_0", "context": 131072})]
        assert "started on port 19003 (q8_0, 256k context)" in _out(result)

    def test_the_quant_and_the_context_can_be_named(self, fake: type[FakeEngine]) -> None:
        runner.invoke(engine_app, ["start", "--quant", "bf16", "--context", "32768"])
        assert fake.calls[0][1] | {"allow": None} == {
            "allow": None,
            "quant": "bf16",
            "context": 32768,
        }

    def test_a_machine_too_small_says_how_to_run_one_anyway(self, fake: type[FakeEngine]) -> None:
        fake.too_small = True

        result = runner.invoke(engine_app, ["start"])

        assert result.exit_code == 1 and fake.calls == []
        assert "needs about 8.0 GiB" in _out(result)
        assert "Pass --quant and --context to run one anyway" in _out(result)

    def test_both_given_need_no_recommendation(self, fake: type[FakeEngine]) -> None:
        fake.too_small = True

        result = runner.invoke(engine_app, ["start", "--quant", "q8_0", "--context", "16384"])

        assert result.exit_code == 0 and fake.calls[0][1]["context"] == 16384

    def test_what_the_engine_warns_about_is_said(self, fake: type[FakeEngine]) -> None:
        fake.warn = "Domyn Edge is already running with 256k context"
        assert fake.warn in _out(runner.invoke(engine_app, ["start"]))

    def test_a_running_server_is_said_to_be_found(self, fake: type[FakeEngine]) -> None:
        fake.running = True
        assert "was already running on port 19003" in _out(runner.invoke(engine_app, ["start"]))

    def test_nothing_is_downloaded_without_permission_when_nobody_can_be_asked(
        self, fake: type[FakeEngine]
    ) -> None:
        fake.fail = DownloadNotAllowedError(
            "Domyn Edge is not installed. Run `domyn engine install`, or pass --allow-local-download."
        )

        result = runner.invoke(engine_app, ["start"])

        assert result.exit_code == 1
        assert "domyn engine install" in _out(result) and "--allow-local-download" in _out(result)

    def test_the_environment_variable_stands_for_the_flag(self, fake: type[FakeEngine]) -> None:
        runner.invoke(engine_app, ["start"], env={ui.ALLOW_DOWNLOAD_ENV: "1"})
        assert fake.calls[0][1]["allow"] is True

    def test_a_person_is_asked_first_and_no_downloads_nothing(
        self, fake: type[FakeEngine], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake.pending_items = [Download("llama.cpp b13304", 17_000_000)]
        monkeypatch.setattr(engine_command, "interactive_terminal", lambda: True)
        monkeypatch.setattr(engine_command, "read_line", lambda *a, **k: "n")

        result = runner.invoke(engine_app, ["start"])

        assert result.exit_code == 1 and fake.calls == []
        assert "was not downloaded" in result.output


class TestStopAndStatus:
    def test_stop_says_whether_anything_was_running(self, fake: type[FakeEngine]) -> None:
        assert "was not running" in _out(runner.invoke(engine_app, ["stop"]))
        fake.running = True
        assert "Domyn Edge stopped." in _out(runner.invoke(engine_app, ["stop"]))

    def test_status_of_a_running_server_names_what_the_user_needs(
        self, fake: type[FakeEngine]
    ) -> None:
        fake.running = True

        text = _out(runner.invoke(engine_app, ["status"]))

        for part in (
            "running: yes, port 19003, pid 42, q8_0, 256k context, llama.cpp b13304 (metal)",
            "domyn engine stop",
            "llama.cpp installed: b13304-macos-arm64-metal",
            "model files: domyn-edge-q8_0",
            f"log: {FAKE_HOME / 'engines' / 'domyn-edge.log'}",
        ):
            assert part in text

    def test_status_of_a_stopped_one(self, fake: type[FakeEngine]) -> None:
        assert "running: no" in _out(runner.invoke(engine_app, ["status"]))


class TestRemove:
    def test_it_will_not_delete_without_being_told_when_nobody_can_be_asked(
        self, fake: type[FakeEngine]
    ) -> None:
        result = runner.invoke(engine_app, ["remove"])

        assert result.exit_code == 1 and fake.calls == []
        assert "pass --yes" in _out(result)

    def test_yes_removes_and_lists_what_went(self, fake: type[FakeEngine]) -> None:
        result = runner.invoke(engine_app, ["remove", "--yes"])

        assert result.exit_code == 0
        assert fake.calls == [("remove", {"keep_model": False})]
        assert f"removed {FAKE_HOME / 'engines' / 'llama.cpp'}" in _out(result)

    def test_the_model_can_be_kept(self, fake: type[FakeEngine]) -> None:
        runner.invoke(engine_app, ["remove", "--yes", "--keep-model"])
        assert fake.calls == [("remove", {"keep_model": True})]

    @pytest.mark.parametrize(("answer", "removed"), [("y", True), ("n", False), ("", False)])
    def test_a_person_is_asked_and_the_default_is_no(
        self, fake: type[FakeEngine], monkeypatch: pytest.MonkeyPatch, answer: str, removed: bool
    ) -> None:
        monkeypatch.setattr(engine_command, "interactive_terminal", lambda: True)
        monkeypatch.setattr(engine_command, "read_line", lambda *a, **k: answer)

        runner.invoke(engine_app, ["remove"])

        assert bool(fake.calls) is removed
