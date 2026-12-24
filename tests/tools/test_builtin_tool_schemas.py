"""What a model is told about the arguments of the tools the package ships: all of it, type,
limits, meaning and other names, comes from the signature, and nothing is left generic."""

import inspect
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from domyn.agents.memory.managers import FilesystemMemoryManager
from domyn.agents.planner_strategy.context_management.compaction.strategies.compact_context import (
    COMPACT_CONTEXT,
)
from domyn.agents.skills.integration import skill_tools
from domyn.agents.skills.runtime import SkillsRuntime
from domyn.agents.skills.sources import InMemorySkillSource
from domyn.agents.tools import FunctionTool
from domyn.agents.tools.base import NOT_FROM_MODEL, model_arguments
from domyn.agents.tools.base import _create_params_from_signature as signature_params
from domyn.agents.tools.builtin import bundle, processes
from domyn.agents.tools.builtin.browser_sessions import BrowserSessions
from domyn.agents.tools.builtin.files import DEFAULT_READ_LINES
from domyn.agents.tools.builtin.images import image_tools
from domyn.agents.tools.builtin.memory import memory_tools
from domyn.agents.tools.builtin.workspace import Workspace
from domyn.agents.tools.read_tool_result import READ_TOOL_RESULT


@pytest.fixture
def tools(tmp_path: Path) -> dict[str, FunctionTool]:
    memory = FilesystemMemoryManager(file_path=str(tmp_path / "memory.md"))
    shipped = [
        *bundle("files", "shell", "browser", root=str(tmp_path)),
        *image_tools(Workspace.at(str(tmp_path)), MagicMock()),
        *memory_tools(memory, None),
        *skill_tools(SkillsRuntime(source=InMemorySkillSource(skills={}))),
        READ_TOOL_RESULT,
        COMPACT_CONTEXT,
    ]
    return {tool.name: tool for tool in shipped}


def _properties(tool: FunctionTool) -> dict[str, dict[str, Any]]:
    properties: dict[str, dict[str, Any]] = tool.tool_definition["function"]["parameters"][
        "properties"
    ]
    return properties


def test_every_argument_has_a_type_and_words_of_its_own(tools: dict[str, FunctionTool]) -> None:
    for name, tool in tools.items():
        assert not tool.description.startswith("Function "), name
        for argument, schema in _properties(tool).items():
            assert "type" in schema, (name, argument)
            assert schema["description"] != f"Parameter {argument}", (name, argument)


def test_no_description_carries_the_indentation_of_the_code(
    tools: dict[str, FunctionTool],
) -> None:
    for name, tool in tools.items():
        assert tool.description == inspect.cleandoc(tool.description), name


# Per type: what is read all the same, and what is refused.
_READ: dict[str, list[Any]] = {
    "integer": ["3", 3.0],
    "boolean": ["false", "yes", 1],
    "string": [12345],
    "array": ['[{"old": "a", "new": "b"}]', [{"old_string": "a", "new_str": "b"}]],
}
_REFUSED: dict[str, list[Any]] = {
    "integer": ["abc", [1], -1],
    "boolean": ["maybe", [True]],
    "string": [["a"], {"a": 1}],
    "array": ["not json", [{"old": "a"}], [1]],
}


def test_every_argument_of_every_tool_is_checked(tools: dict[str, FunctionTool]) -> None:
    for name, tool in tools.items():
        assert tool.validate_arguments, name
        required = tool.tool_definition["function"]["parameters"]["required"]
        for argument, schema in _properties(tool).items():
            allowed = schema.get("enum")
            for value in allowed or _READ[schema["type"]]:
                assert tool.invalid_arguments({argument: value}) is None, (name, argument, value)
            for value in [*_REFUSED[schema["type"]], *(["other"] if allowed else [])]:
                refusal = tool.invalid_arguments({argument: value})
                assert refusal and f'"{argument}' in refusal, (name, argument, value)
            if argument not in required:
                assert tool.invalid_arguments({argument: None}) is None, (name, argument)


@pytest.mark.asyncio
async def test_a_wait_is_read_and_a_wrong_one_refused(tools: dict[str, FunctionTool]) -> None:
    started = await tools["run_command"].execute(command="sleep 30", background=True, state={})
    (handle,) = processes.registry(started.state)

    async def look(wait: Any) -> Any:
        call = tools["check_command"].execute(handle=handle, wait=wait, state=started.state)
        return [result async for result in call][-1]

    for wait in ("1", 0.5, "", None):
        assert (await look(wait)).success, wait
    refused = await look("abc")
    assert not refused.success
    assert 'invalid argument "wait"' in refused.error


@pytest.mark.parametrize(
    ("tool", "argument", "sent", "read"),
    [
        ("read_file", "start_line", 0, 1),
        ("read_file", "start_line", "0", 1),
        ("compact_context", "first", 0, 1),
        ("skill_search", "limit", 50, 10),
        ("skill_search", "limit", "50", 10),
    ],
)
def test_a_number_just_outside_its_limits_is_read_when_its_meaning_is_plain(
    tools: dict[str, FunctionTool], tool: str, argument: str, sent: Any, read: int
) -> None:
    checked, problems = tools[tool]._checked_arguments({argument: sent})
    assert (checked, problems) == ({argument: read}, [])


@pytest.mark.parametrize(
    ("tool", "argument", "sent"),
    [
        ("read_file", "start_line", -20),  # maybe the last 20 lines
        ("compact_context", "last", 0),
        ("skill_search", "limit", 0),
        ("run_command", "timeout", -1),
        ("check_command", "wait", -1),
    ],
)
def test_one_whose_meaning_is_not_plain_is_refused(
    tools: dict[str, FunctionTool], tool: str, argument: str, sent: int
) -> None:
    assert tools[tool].invalid_arguments({argument: sent}) is not None


def test_every_alias_stands_for_an_argument_and_hides_none(
    tools: dict[str, FunctionTool],
) -> None:
    for name, tool in tools.items():
        targets = tool.alias_targets()
        listed = [alias for a in tool._signature_arguments.values() for alias in a.aliases]
        # None dropped (a declared or a runner's name), none listed for two arguments.
        assert sorted(targets) == sorted(listed), name
        assert tool.argument_aliases == {}, name  # in the signature, like the rest
        for alias, target in targets.items():
            assert model_arguments(tool, {alias: "x"}) == ({target: "x"}, []), (name, alias)
            assert alias not in _properties(tool), (name, alias)


@pytest.mark.asyncio
async def test_a_file_is_read_with_the_names_of_another_harness(
    tools: dict[str, FunctionTool], tmp_path: Path
) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\n")
    result = await tools["read_file"].execute(file_path="a.txt", offset=2, limit=1)
    assert result.success
    assert "two" in result.data and "one" not in result.data and "three\n" not in result.data


def test_every_argument_is_described_in_the_signature_alone(
    tools: dict[str, FunctionTool],
) -> None:
    """A docstring's type and description win over the signature's: an ``Args:`` section
    left in one would hide what the signature says."""
    for name, tool in tools.items():
        doc = tool.callable_function.__doc__ or ""
        assert not re.search(r"^\s*(Args|Arguments|Parameters):", doc, re.MULTILINE), name
        described = {p.name: p for p in signature_params(inspect.signature(tool.callable_function))}
        for argument, schema in _properties(tool).items():
            assert described[argument].schema_for_model == schema, (name, argument)


def test_nothing_of_the_runner_or_the_planner_is_offered(tools: dict[str, FunctionTool]) -> None:
    for name, tool in tools.items():
        assert not (NOT_FROM_MODEL | {"reasoning"}) & set(_properties(tool)), name


@pytest.mark.parametrize(
    ("tool", "argument", "expected"),
    [
        ("read_file", "start_line", {"minimum": 1, "default": 1}),
        ("read_file", "max_lines", {"minimum": 0, "default": 0}),
        ("run_command", "timeout", {"minimum": 0, "default": 0}),
        ("check_command", "wait", {"minimum": 0, "default": 0}),
        ("read_tool_result", "offset", {"minimum": 0, "default": 0}),
        ("compact_context", "first", {"minimum": 1}),
        ("skill_search", "limit", {"minimum": 1, "maximum": 10, "default": 5}),
        ("browser_scroll", "direction", {"enum": ["up", "down"]}),
        ("browser_press", "key", {"enum": list(BrowserSessions.KEYS)}),
    ],
)
def test_the_limits_are_told(
    tools: dict[str, FunctionTool], tool: str, argument: str, expected: dict[str, Any]
) -> None:
    schema = _properties(tools[tool])[argument]
    assert {key: schema.get(key) for key in expected} == expected


def test_the_numbers_in_the_words_are_the_ones_in_the_code(tools: dict[str, FunctionTool]) -> None:
    lines = _properties(tools["read_file"])["max_lines"]["description"]
    assert f"up to {DEFAULT_READ_LINES}." in lines
    for name, argument in (("run_command", "timeout"), ("check_command", "wait")):
        words = _properties(tools[name])[argument]["description"]
        assert f"at most {processes.MAX_BLOCK_S}." in words, name


def test_an_edit_names_its_two_texts_and_null_is_not_offered(
    tools: dict[str, FunctionTool],
) -> None:
    properties = _properties(tools["edit_file"])
    assert properties["old"]["type"] == properties["new"]["type"] == "string"
    edits = properties["edits"]
    assert edits["type"] == "array"
    assert set(edits["items"]["properties"]) == {"old", "new"}
    assert "description" not in edits["items"]
    assert edits["items"]["required"] == ["old", "new"]


def test_null_is_never_told_as_a_default(tools: dict[str, FunctionTool]) -> None:
    for name, tool in tools.items():
        for argument, schema in _properties(tool).items():
            assert schema.get("default", "") is not None, (name, argument)
