import os
from collections.abc import AsyncGenerator, Coroutine, Generator
from pathlib import Path
from typing import Any

import pytest

from domyn.agents.agents import Agent
from domyn.agents.core import BaseEvent, ExecutionEventType, Part, ToolAction
from domyn.agents.llm import BaseLLMProvider, LLMMessage, LLMResponse


class MockLLMProvider(BaseLLMProvider):
    type: str = "mock"
    name: str = "mock-llm"
    model_name: str = "mock-model"
    supported_structured_outputs: None = None

    async def generate(  # type: ignore
        self, messages: list[LLMMessage], **kwargs
    ) -> LLMResponse:
        return LLMResponse(
            content="mock response",
            generated_tokens=0,
            execution_time=0.0,
        )

    async def generate_streaming(  # type: ignore
        self, messages: list[LLMMessage], **kwargs
    ) -> AsyncGenerator[LLMResponse, None]:
        yield LLMResponse(
            content="mock response",
            generated_tokens=0,
            execution_time=0.0,
        )


@pytest.fixture
def llm_provider() -> BaseLLMProvider:
    return MockLLMProvider()


@pytest.fixture
def agent(llm_provider: BaseLLMProvider) -> Agent:
    return Agent(
        name="TestAgent",
        description="A test agent",
        instruction="Help with tests",
        llm_provider=llm_provider,
    )


@pytest.fixture
def child_agent(llm_provider: BaseLLMProvider) -> Agent:
    return Agent(
        name="ChildAgent",
        description="A child sub-agent",
        instruction="Sub-agent instruction",
        llm_provider=llm_provider,
    )


@pytest.fixture
def response_event() -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.RESPONSE,
        author="TestAgent",
        content=[Part(text="Hello from agent!")],
        is_partial=False,
    )


@pytest.fixture
def tool_start_event() -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.TOOL_START,
        author="TestAgent",
        action=ToolAction(
            name="my_tool", parameters={"key": "value"}, thought="I will call my_tool"
        ),
    )


@pytest.fixture
def tool_end_event() -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.TOOL_END,
        author="TestAgent",
        action=ToolAction(name="my_tool", parameters={}, observation="tool result"),
        content=[Part(text="Result: tool result")],
    )


@pytest.fixture(autouse=True)
def _no_windows_console_needed() -> Generator[None, None, None]:
    """On Windows, prompt_toolkit draws only to a real console, which a test run
    has none of (NoConsoleScreenBufferError). An editor a test builds draws to
    nothing instead; a test that sets up its own app session still wins, being
    inside this one. Elsewhere it changes nothing."""
    if os.name != "nt":
        yield
        return
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.output import DummyOutput

    with create_app_session(output=DummyOutput()):
        yield


@pytest.fixture(autouse=True)
def _fresh_rich_styles() -> None:
    """Every test renders its styles for its own console's colour system.

    rich caches the `Style` a definition parses to (`Style.parse`) and stores
    on it, the first time it is rendered, the escape for whatever colour system
    that console had (`Style._ansi`), never computing it again. Without this,
    `#1f6dff` printed once by a console that detected 16 colours (a Windows
    runner) comes out as `94` from every later console of the worker, a
    truecolor one included, and a test asserting the 24-bit escape fails or
    passes depending on which tests ran before it on that worker.
    """
    from rich.style import Style

    Style.parse.cache_clear()
    Style.normalize.cache_clear()
    Style._add.cache_clear()
    Style.clear_meta_and_links.cache_clear()


@pytest.fixture(autouse=True)
def _approvals_off_the_real_home(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep persisted approvals out of the developer's ``~/.domyn``.

    Autouse and unconditional. Building a ``Repl`` without an explicit runner
    wires the disk-backed stores — that is the product behaviour — so any test
    that constructs one would otherwise read, and on approval *write*, the real
    user's standing permissions. A test suite that can grant itself a permission
    on the machine running it is not a test suite anyone should run twice.
    """
    from domyn.agents.interfaces.cli import config as cli_config

    root = tmp_path_factory.mktemp("approvals")
    # `--project` selects a folder for the rest of the process; a test invoking a
    # command with it must not leave the next test reading that project.
    monkeypatch.setattr(cli_config, "_active_project", None)
    # And the variable it sets for the project's config: put back as it was, by
    # recording it first (a `delenv` of an unset variable records nothing to undo).
    monkeypatch.setenv(cli_config.PROJECT_DIR_VAR, "")
    monkeypatch.delenv(cli_config.PROJECT_DIR_VAR)
    # Likewise what the credentials loader remembers having put in the environment.
    monkeypatch.setattr(cli_config, "_credentials_in_environment", {})
    monkeypatch.setattr(
        cli_config,
        "approvals_paths",
        lambda: {"user": root / "user.yaml", "project": root / "project.yaml"},
    )
    # `domyn run` puts the tools' state (venvs, background commands' logs, the
    # browser's files) in `home_dir()`; a test running a command would otherwise
    # build a venv in the real `~/.domyn/conversations`. Redirected at the source,
    # so every caller is covered, and under the test's own `tmp_path`, where
    # `tests/conftest.py` stops the background commands it leaves after each test.
    monkeypatch.setattr(cli_config, "GLOBAL_DIR", tmp_path / "home" / ".domyn")
    # A Repl built without a runner also wires the persistent conversation store,
    # which is the product behaviour and would otherwise leave every test's
    # transcript in the real history — and offer it back on the next /resume.
    from domyn.agents.interfaces.cli import conversations

    monkeypatch.setattr(conversations, "store_path", lambda: root / "conversations.db")
    # `domyn setup` replaces the whole skills directory from scratch, so a test that
    # reaches the wizard without choosing a location would delete the developer's
    # own `~/.domyn/builtin-skills`. Patched where it is defined and where the wizard
    # imported it.
    from domyn.agents.interfaces.cli import setup as cli_setup

    for module in (cli_config, cli_setup):
        monkeypatch.setattr(
            module, "skills_install_dir", lambda: root / cli_config.BUILTIN_SKILLS_DIRNAME
        )
    # Setup also asks whether to load `./.domyn/skills` and `./.agents/skills` from
    # wherever domyn runs, every time: a prompt every scripted wizard answer would then be
    # off by one for. The step is skipped here, keeping the config as it was; the tests of
    # that step put it back. And those folders for a test run are this repository's, so
    # they are pointed at absolute folders that do not exist, for the entries to load
    # nothing.
    from domyn.agents.interfaces.cli import repl as cli_repl

    monkeypatch.setattr(
        cli_setup, "_choose_local_skills", lambda console, theme, current, **_: current
    )
    # The same for the question asking for a folder of the user's own skills, asked
    # before it. `test_custom_skills_setup.py` puts it back.
    monkeypatch.setattr(
        cli_setup, "_choose_custom_skills", lambda console, theme, current, **_: current
    )
    # The same for the agent's name and the extra instructions, asked first and last in
    # the instructions section: the current ones are kept. `test_agent_name_setup.py` and
    # `test_instruction_setup.py` put the real questions back.
    real_ask = cli_setup._ask

    def ask(console: Any, theme: Any, label: str, current: str = "", **kwargs: Any) -> str:
        if label.startswith(("Agent name", "Optional extra instruction for the agent")):
            return current
        return real_ask(console, theme, label, current, **kwargs)

    monkeypatch.setattr(cli_setup, "_ask", ask)
    # The same for the instructions path, asked after the provider: the step keeps what
    # the config already declares. `test_instructions_setup.py` puts it back.
    monkeypatch.setattr(
        cli_setup, "_choose_instructions", lambda console, theme, current, **_: current
    )
    # The same for the instructions autodiscovery question asked after it, and for the
    # same reason as the skills one its folders are pointed where nothing exists: this
    # repository has a `.domyn` of its own. `test_local_instructions_setup.py` puts
    # both back.
    monkeypatch.setattr(
        cli_setup, "_choose_local_instructions", lambda console, theme, current, **_: current
    )
    for module in (cli_config, cli_setup):
        monkeypatch.setattr(
            module,
            "AUTODISCOVERY_DIRS",
            # The same folders the skills' are under (below): one autodiscovery resource.
            (root / "no-local-skills" / ".domyn", root / "no-local-skills" / ".agents"),
        )
    # The same for the tool bundles, asked after the instructions path: the step keeps
    # what the config already mounts. `test_tool_bundles_setup.py` puts it back.
    monkeypatch.setattr(cli_setup, "_choose_tools", lambda console, theme, current, **_: current)
    # A re-run asks, before each section, whether to keep it: answered no here, so a
    # scripted re-run goes through every section's questions as it did before the
    # question existed. `test_keep_sections_setup.py` puts it back.
    monkeypatch.setattr(cli_setup, "_keep", lambda *_, **__: False)
    # A vLLM or custom endpoint's models are listed from its `/models`: a scripted setup
    # must not reach the network for it, so the listing is empty and the model is typed,
    # as before the listing existed. `test_endpoint_models_setup.py` puts it back.
    monkeypatch.setattr(cli_setup, "_discover_endpoint_models", lambda *_, **__: {})
    nowhere = root / "no-local-skills"
    for module in (cli_config, cli_setup, cli_repl):
        monkeypatch.setattr(
            module,
            "LOCAL_SKILLS_DIRS",
            (nowhere / ".domyn" / "skills", nowhere / ".agents" / "skills"),
        )


@pytest.fixture(autouse=True)
def _no_docker_for_the_default_backend(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session built from the default configuration (`backend: auto`) runs its tools
    on this machine, whether or not the developer's has Docker. The file and browser
    tools follow the backend, so a test that opens a file would otherwise run in a
    container. tests/tools/test_docker_backend.py and test_auto_backend.py cover Docker,
    and test_backend_session.py checks the real answer of a machine without it."""
    if request.module.__name__.endswith("test_backend_session"):
        return
    from domyn.agents.tools.builtin import BackendUnavailableError
    from domyn.agents.tools.builtin.backends.docker import DockerBackend

    async def unavailable(self: DockerBackend) -> None:
        raise BackendUnavailableError("Docker is not used in these tests.")

    monkeypatch.setattr(DockerBackend, "check", unavailable)


@pytest.fixture(autouse=True)
def no_decision_or_memory_prompt(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wizard's decision-model and memory steps keep their default, so the scripted
    answers of the other setup tests stay about what they test. test_setup_decisions.py
    and test_setup_memory.py cover them."""
    from domyn.agents.interfaces.cli import setup
    from domyn.agents.interfaces.cli.config import DecisionsChoice, MemoryChoice

    module = request.module.__name__
    if not module.endswith("test_setup_decisions"):
        monkeypatch.setattr(
            setup,
            "_ask_decisions",
            lambda console, theme, current, suggested_url=None: DecisionsChoice(),
        )
    if not module.endswith("test_setup_memory"):
        monkeypatch.setattr(setup, "_ask_memory", lambda console, theme, current: MemoryChoice())


@pytest.fixture(autouse=True)
def no_image_probe(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Setup does not send the provider an image, which would be a request to a real
    endpoint from every wizard test. test_setup_vision.py covers it."""
    if request.module.__name__.endswith("test_setup_vision"):
        return
    from domyn.agents.interfaces.cli import setup

    monkeypatch.setattr(setup, "_image_rejection", lambda provider: "not asked in tests")


@pytest.fixture(autouse=True)
def domyn_provider_selectable(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picker greys out `domyn` without the platform SDK, which a test env lacks.
    test_provider_picker.py covers the greyed row."""
    if request.module.__name__.endswith("test_provider_picker"):
        return
    from domyn.agents.interfaces.cli import setup

    monkeypatch.setattr(setup, "sdk_installed", lambda: True)


@pytest.fixture(autouse=True)
def _serve_env_does_not_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_serve_relay` writes the CLI values into `os.environ` directly.

    Setting each name through `monkeypatch` first makes it restore the original
    state afterwards, so a value written by one test never reaches the next one
    that runs in the same xdist worker.
    """
    for name in (
        "DOMYN_CHANNEL_ID",
        "DOMYN_SPACE_ID",
        "DOMYN_CONFIGURATION_ID",
        "DOMYN_BASE_URL",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
