"""Calls that worked before arguments were checked still reach the function as they were.

The check is new for every tool already written, so what it must *not* touch is pinned
here: a right value, whatever its type, and everything that does not come from the model.
"""

# No `from __future__ import annotations`: declarations are built from real annotations.
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict, TypeVar, Union
from uuid import UUID

import pytest
from pydantic import BaseModel, Field

from domyn.agents.loader import load_application_from_file
from domyn.agents.tools import ConfigParam, FunctionTool, StreamableFunctionTool, ToolContext


class Colour(Enum):
    RED = "red"


class Point(BaseModel):
    x: int


@dataclass
class Size:
    width: int


class Options(TypedDict):
    depth: int


T = TypeVar("T")


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        (str, "text"),
        (str, ""),
        (str, "3"),
        (str, "null"),
        (str, " two\nlines "),
        (int, 3),
        (int, -1),
        (int, 0),
        (float, 2.5),
        (bool, True),
        (bool, False),
        (list, [1, "a", None]),
        (list, []),
        (list[str], ["a", ""]),
        (list[dict[str, Any]], [{"a": 1}]),
        (dict, {"a": {"b": [1]}}),
        (dict, {}),
        (dict[str, Any], {"a": None}),
        (dict[str, int], {"a": 1}),
        (Optional[int], None),  # noqa: UP045
        (int | None, 3),
        (Union[str, int], 3),  # noqa: UP007
        (str | int, "3"),
        (str | list[str], ["a"]),
        (str | list[str], "a"),
        (Literal["a", "b"], "b"),
        (Literal[1, 2], 2),
        (Colour, "red"),
        (Point, {"x": 1}),
        (Size, {"width": 1}),
        (Options, {"depth": 1}),
        (tuple[int, int], [1, 2]),
        (set[str], ["a", "b"]),
        (date, "2024-01-02"),
        (datetime, "2024-01-02T03:04:05Z"),
        (Decimal, "1.50"),
        (Decimal, 1.5),
        (Path, "a/../b"),
        (UUID, "00000000-0000-0000-0000-000000000001"),
        (Any, {"a": 1}),
        (Any, None),
        (T, "anything"),
        (Annotated[int, "words"], 3),
    ],
)
@pytest.mark.asyncio
async def test_a_right_value_arrives_exactly_as_sent(annotation: Any, value: Any) -> None:
    seen: list[Any] = []

    def f(x: annotation) -> str:  # type: ignore[valid-type]
        """Do."""
        seen.append(x)
        return "ok"

    result = await FunctionTool(func=f).execute(x=value)
    assert result.success, result.error
    assert seen == [value]
    assert type(seen[0]) is type(value)


@pytest.mark.parametrize("value", ["3", None, [1], {"a": 1}, "", 2.5])
@pytest.mark.asyncio
async def test_an_argument_with_no_type_takes_anything(value: Any) -> None:
    seen: list[Any] = []

    def f(x, y=1):  # type: ignore[no-untyped-def]
        """Do."""
        seen.append((x, y))

    assert (await FunctionTool(func=f).execute(x=value, y=value)).success
    assert seen == [(value, value)]


@pytest.mark.asyncio
async def test_defaults_are_the_functions_own() -> None:
    seen: list[Any] = []
    marker = object()

    def f(a: str = None, b: int = "x", c: list[int] = (), d: Any = marker) -> None:  # type: ignore[assignment]  # noqa: RUF013
        """Do."""
        seen.append((a, b, c, d))

    assert (await FunctionTool(func=f).execute()).success
    assert seen == [(None, "x", (), marker)]


@pytest.mark.asyncio
async def test_what_the_runner_gives_is_not_checked() -> None:
    """Not the model's: an annotation that does not match has always been harmless."""
    seen: list[Any] = []

    def f(x: int, ctx: ToolContext, state: list[int], conversation_id: int) -> None:
        """Do."""
        seen.append((x, type(ctx), state, conversation_id))

    result = await FunctionTool(func=f).execute(x=1, state={"a": 1}, conversation_id="c1")
    assert result.success, result.error
    assert seen == [(1, ToolContext, {"a": 1}, "c1")]


@pytest.mark.asyncio
async def test_a_config_parameter_is_not_checked() -> None:
    seen: list[Any] = []

    def f(x: int, retries: int) -> None:
        """Do."""
        seen.append((x, retries))

    tool = FunctionTool(func=f, config_params=[ConfigParam(name="retries", value="3")])
    result = await tool.execute(x=1)
    assert result.success, result.error
    assert seen == [(1, "3")]


@pytest.mark.asyncio
async def test_methods_and_async_functions_are_tools_as_before() -> None:
    class Shop:
        name = "shop"

        def price(self, item: str) -> str:
            """The price."""
            return f"{self.name}:{item}"

        async def stock(self, item: str, least: int = 1) -> str:
            """The stock."""
            return f"{item}:{least}"

    price, stock = FunctionTool(func=Shop().price), FunctionTool(func=Shop().stock)
    assert (await price.execute(item="tea")).data == "shop:tea"
    assert (await stock.execute(item="tea")).data == "tea:1"
    assert list(price.tool_definition["function"]["parameters"]["properties"]) == ["item"]


@pytest.mark.asyncio
async def test_a_streamable_tool_yields_what_it_did() -> None:
    async def count(to: int, words: list[str] | None = None):  # type: ignore[no-untyped-def]
        """Count."""
        for i in range(to):
            yield f"{i}{words}"

    chunks = [c async for c in StreamableFunctionTool(func=count).execute(to=2, words=["a"])]
    assert chunks[-1].data == "1['a']"


@pytest.mark.asyncio
async def test_a_tool_declared_in_yaml_is_told_and_checked_alike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tables.py").write_text(
        "from typing import Annotated, Literal\n"
        "from pydantic import Field\n\n"
        "def book(guests: Annotated[int, Field(ge=1, le=10, alias='people')],\n"
        "         area: Literal['in', 'out'] = 'in') -> str:\n"
        "    '''Book a table.'''\n"
        "    return f'{guests} {area}'\n"
    )
    (tmp_path / "config.yaml").write_text(
        "version: '1.0'\n"
        "entrypoint: A\n"
        "llm_providers:\n"
        "  - {name: m, type: vllm, model_name: m, url: http://localhost:1/v1/chat/completions}\n"
        "tools:\n"
        "  - {name: book, type: function, path: tables.py}\n"
        "agents:\n"
        "  - {name: A, description: d, instruction: i, llm_provider: m, tools: [book]}\n"
    )
    agent = await load_application_from_file("config.yaml")
    tool = agent.get_tool_by_name("book")
    properties = tool.tool_definition["function"]["parameters"]["properties"]
    assert properties["guests"]["maximum"] == 10
    assert properties["area"]["enum"] == ["in", "out"]
    assert (await tool.execute(people=2)).data == "2 in"
    assert not (await tool.execute(guests=11)).success


def test_a_stored_tool_is_told_to_the_model_in_the_same_way() -> None:
    tool = FunctionTool(func=stored)
    again = FunctionTool.model_validate(tool.model_dump())
    assert again.tool_definition == tool.tool_definition
    assert again.invalid_arguments({"guests": 11}) == tool.invalid_arguments({"guests": 11})
    assert again.invalid_arguments({"guests": 11})


def stored(guests: int = Field(2, ge=1, le=10)) -> int:
    """Book."""
    return guests
