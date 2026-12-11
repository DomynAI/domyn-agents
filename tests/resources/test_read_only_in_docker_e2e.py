"""End-to-end: a read-only resource cannot be written by ``run_command`` in a container.

Everything below the scripted model is real: a YAML file loaded by the loader, its
``resources:`` bound to the agent's ``tool_bundles`` and ``skills``, the runner with its
approval gate, the ``shell`` bundle on the Docker backend and the container it starts.
The backend's own tests hand it a `Workspace` built by hand; these check that the
access a configuration declares is the one the container is given.

They need Docker and the test image, and are skipped otherwise (see `needs_docker`).
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
import yaml

from domyn.agents import Runner, load_application_from_file
from domyn.agents.agents import Agent
from domyn.agents.core import BaseEvent, ExecutionEventType, Part
from domyn.agents.llm import BaseLLMProvider, LLMResponse, LLMToolCall, ToolCallFunction
from tests.tools.test_docker_backend import TEST_IMAGE, needs_docker

READ_ONLY = "Read-only file system"


class _RunsInTurn(BaseLLMProvider):
    """Calls ``run_command`` with each of ``commands``, one per response, then answers."""

    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None
    commands: tuple[str, ...] = ()

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        done = sum(1 for m in messages if getattr(m, "role", "") == "tool")
        if done >= len(self.commands):
            return LLMResponse(content="Done.", generated_tokens=1, execution_time=0.0)
        arguments = {"command": self.commands[done], "reasoning": "asked to"}
        call = LLMToolCall(
            id=f"call-{done}",
            function=ToolCallFunction(name="run_command", arguments=json.dumps(arguments)),
        )
        return LLMResponse(content="", generated_tokens=1, execution_time=0.0, tool_calls=[call])

    async def generate_streaming(self, messages: Any, **kwargs: Any) -> Any:
        yield await self.generate(messages, **kwargs)


def _write_config(
    tmp_path: Path, *, workspace_read_only: bool, skills: Path, reference: Path
) -> Path:
    config = {
        "version": "1.0",
        "entrypoint": "Main",
        "llm_providers": [
            {
                "name": "p",
                "type": "vllm",
                "model_name": "m",
                "url": "http://localhost:8000/v1/chat/completions",
            }
        ],
        "resources": [
            {
                "id": "project",
                "type": "local_dir",
                "paths": [str(tmp_path / "work")],
                "read_only": workspace_read_only,
            },
            {"id": "reference", "type": "local_dir", "paths": [str(reference)], "read_only": True},
            {"id": "team_skills", "type": "local_dir", "paths": [str(skills)], "read_only": True},
        ],
        "tool_bundles": [
            {
                "name": "cli_tools",
                "bundles": ["files", "shell"],
                "backend": "docker",
                "docker": {"image": TEST_IMAGE, "allowed_network": "none"},
            }
        ],
        "agents": [
            {
                "name": "Main",
                "description": "d",
                "instruction": "i",
                "llm_provider": "p",
                "stream": False,
                "tool_bundles": [{"use": "cli_tools", "workspace": "project"}],
                "skills": {"source": {"type": "resource", "resource": "team_skills"}},
            }
        ],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


class _Project:
    """The folders a configuration names, with a file already in each."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.work = tmp_path / "work"
        self.reference = self.work / "reference"
        self.skills = tmp_path / "skills"
        self.reference.mkdir(parents=True)
        (self.skills / "demo").mkdir(parents=True)
        (self.work / "notes.md").write_text("notes", encoding="utf-8")
        (self.reference / "spec.md").write_text("spec", encoding="utf-8")
        (self.skills / "demo" / "SKILL.md").write_text(
            "---\nname: demo\ndescription: A demo skill.\n---\n\nBody.\n", encoding="utf-8"
        )

    def snapshot(self, folder: Path) -> dict[str, str]:
        return {
            str(p.relative_to(folder)): p.read_text(encoding="utf-8")
            for p in sorted(folder.rglob("*"))
            if p.is_file() and ".domyn" not in p.relative_to(folder).parts
        }


@pytest_asyncio.fixture
async def load(tmp_path: Path) -> AsyncIterator[Any]:
    """Loads the configuration as ``domyn run`` does, the skill folders passed as
    workspace roots, and closes every agent it loaded: their containers go with them."""
    loaded: list[Agent] = []
    project = _Project(tmp_path)

    async def _load(*, workspace_read_only: bool = False) -> Agent:
        path = _write_config(
            tmp_path,
            workspace_read_only=workspace_read_only,
            skills=project.skills,
            reference=project.reference,
        )
        agent = await load_application_from_file(
            str(path), extra_workspace_roots=[str(project.skills)]
        )
        assert isinstance(agent, Agent)
        loaded.append(agent)
        return agent

    _load.project = project  # type: ignore[attr-defined]
    yield _load
    for agent in loaded:
        await agent.close()


async def _run(agent: Agent, commands: tuple[str, ...]) -> list[BaseEvent]:
    """One turn in which the model runs ``commands``, every approval granted.

    Returns the ``TOOL_END`` / ``TOOL_ERROR`` of each command, in order.
    """
    agent.llm_provider = _RunsInTurn(commands=commands)
    runner = Runner()
    pending: BaseEvent | None = BaseEvent(
        event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="go")]
    )
    results: list[BaseEvent] = []
    for _ in range(len(commands) + 2):  # a bound, so a wiring bug fails instead of hanging
        needs = None
        async for event in runner.run(
            application_name="app",
            user_id="u1",
            root=agent,
            user_input=pending,
            conversation_id="c1",
        ):
            if event.event_type is ExecutionEventType.TOOL_NEEDS_FEEDBACK:
                needs = event
            elif event.event_type in (ExecutionEventType.TOOL_END, ExecutionEventType.TOOL_ERROR):
                results.append(event)
        if needs is None:
            assert len(results) == len(commands), [r.content for r in results]
            return results
        action = needs.action
        action.approve = True
        pending = BaseEvent(
            event_type=ExecutionEventType.TOOL_FEEDBACK, author="user", action=action
        )
    raise AssertionError("the turn never settled")


def _output(event: BaseEvent) -> str:
    """What the model is shown of the command: its output, or the error."""
    assert event.action is not None
    return str(event.action.observation or event.error_message or "")


@needs_docker
class TestReadOnlyResourcesInTheContainer:
    @pytest.mark.asyncio
    async def test_a_command_cannot_change_a_read_only_resource_inside_a_writable_workspace(
        self, load: Any
    ) -> None:
        project: _Project = load.project
        before = project.snapshot(project.reference)
        agent = await load()

        created, appended, removed, moved, written = await _run(
            agent,
            (
                "echo new > reference/new.md",
                "echo more >> reference/spec.md",
                "rm reference/spec.md",
                "mv reference/spec.md reference/renamed.md",
                # The control: the same command line works where the resource is writable,
                # so the refusals above are the mount, not a command that never ran.
                "echo written > written.md && cat written.md",
            ),
        )

        for refused in (created, appended, removed, moved):
            assert READ_ONLY in _output(refused), _output(refused)
        assert "written" in _output(written), _output(written)
        assert READ_ONLY not in _output(written)
        assert project.snapshot(project.reference) == before
        assert (project.work / "written.md").read_text(encoding="utf-8").strip() == "written"

    @pytest.mark.asyncio
    async def test_a_command_cannot_change_a_read_only_skills_resource(self, load: Any) -> None:
        project: _Project = load.project
        before = project.snapshot(project.skills)
        agent = await load()
        skill = project.skills / "demo" / "SKILL.md"

        read, created, overwritten, removed = await _run(
            agent,
            (
                f"cat {skill}",
                f"echo new > {project.skills}/new.md",
                f"echo changed > {skill}",
                f"rm -rf {project.skills}/demo",
            ),
        )

        assert "A demo skill." in _output(read), "the skill folder is mounted, to read"
        for refused in (created, overwritten, removed):
            assert READ_ONLY in _output(refused), _output(refused)
        assert project.snapshot(project.skills) == before

    @pytest.mark.asyncio
    async def test_a_read_only_workspace_cannot_be_written_but_the_home_can(
        self, load: Any
    ) -> None:
        project: _Project = load.project
        before = project.snapshot(project.work)
        agent = await load(workspace_read_only=True)

        created, overwritten, home = await _run(
            agent,
            (
                "echo new > new.md",
                "echo changed > notes.md",
                "echo scratch > ~/scratch.md && cat ~/scratch.md",
            ),
        )

        for refused in (created, overwritten):
            assert READ_ONLY in _output(refused), _output(refused)
        assert "scratch" in _output(home) and READ_ONLY not in _output(home), _output(home)
        assert project.snapshot(project.work) == before
