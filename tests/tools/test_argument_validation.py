"""What an annotation says about an argument reaches the model and is enforced.

``Field(ge=1, le=10)`` used to be dropped twice: the model was told ``integer`` and
nothing checked the value it sent.
"""

# No `from __future__ import annotations`: declarations are built from real annotations.
import copy
import json
from collections.abc import AsyncGenerator, Callable
from datetime import date
from enum import Enum
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from domyn.agents import FunctionTool
from domyn.agents.tools import StreamableFunctionTool, ToolResult


class Colour(Enum):
    RED = "red"
    BLUE = "blue"


class Room(BaseModel):
    beds: int = Field(ge=1, le=4)
    view: str = "sea"
    paint: Colour = Colour.RED
    size: float | None = Field(default=None, alias="squareMetres")


class Opaque:
    """A type pydantic knows nothing about."""


def _property(func: Callable[..., Any], name: str) -> dict[str, Any]:
    definition = FunctionTool(func=func).tool_definition
    json.dumps(definition)  # it is sent as JSON
    prop: dict[str, Any] = definition["function"]["parameters"]["properties"][name]
    return prop


def _received(annotation: Any, *default: Any) -> tuple[FunctionTool, list[Any]]:
    """A tool with one parameter ``x``, and the values its function was called with."""
    seen: list[Any] = []
    if default:

        def f(x: annotation = default[0]) -> str:  # type: ignore[valid-type]
            """Do."""
            seen.append(x)
            return "ok"
    else:

        def f(x: annotation) -> str:  # type: ignore[valid-type,no-redef]
            """Do."""
            seen.append(x)
            return "ok"

    return FunctionTool(func=f), seen


class TestTheModelIsTold:
    @pytest.mark.parametrize(
        ("annotation", "default"),
        [
            (int, (Field(2, ge=1, le=10, description="How many"),)),
            (Annotated[int, Field(ge=1, le=10, description="How many")], (2,)),
            (Annotated[int, Field(default=2, ge=1, le=10), "How many"], ()),
        ],
    )
    def test_the_range_default_and_description_wherever_field_is_written(
        self, annotation: Any, default: tuple[Any, ...]
    ) -> None:
        tool, _ = _received(annotation, *default)
        parameters = tool.tool_definition["function"]["parameters"]
        assert parameters["properties"]["x"] == {
            "description": "How many",
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "default": 2,
        }
        assert parameters["required"] == []

    def test_a_field_without_a_default_is_required(self) -> None:
        tool, _ = _received(int, Field(ge=1))
        assert tool.tool_definition["function"]["parameters"]["required"] == ["x"]

    def test_the_allowed_values(self) -> None:
        def f(kind: Literal["a", "b"], colour: Colour) -> str:
            """Do."""
            return ""

        assert _property(f, "kind")["enum"] == ["a", "b"]
        assert _property(f, "colour")["enum"] == ["red", "blue"]

    def test_the_fields_of_a_model_without_refs_or_titles(self) -> None:
        def f(rooms: list[Room]) -> str:
            """Do."""
            return ""

        schema = _property(f, "rooms")
        assert schema["items"]["properties"]["beds"] == {
            "type": "integer",
            "minimum": 1,
            "maximum": 4,
        }
        assert schema["items"]["required"] == ["beds"]
        assert "$ref" not in json.dumps(schema)

    def test_a_model_field_named_title_is_kept(self) -> None:
        class Book(BaseModel):
            title: str

        def f(book: Book) -> str:
            """Do."""
            return ""

        assert _property(f, "book")["properties"] == {"title": {"type": "string"}}

    def test_constraints_come_through_an_args_section(self) -> None:
        def f(a: int = Field(2, le=10), b: int = Field(2, le=10)) -> str:
            """Do.

            Args:
                a: Untyped.
                b (int): Typed.
            """
            return ""

        assert _property(f, "a")["maximum"] == 10
        assert _property(f, "b")["maximum"] == 10
        assert _property(f, "a")["description"] == "Untyped."

    def test_plain_types_read_as_before(self) -> None:
        def f(a: str, b: int = 1, c: dict | None = None, d: list | None = None) -> str:
            """Do."""
            return ""

        assert _property(f, "a") == {"description": "Parameter a", "type": "string"}
        assert _property(f, "b") == {"description": "Parameter b", "type": "integer"}
        assert _property(f, "c")["anyOf"][0] == {"type": "object", "additionalProperties": {}}
        assert _property(f, "d")["anyOf"][0] == {"type": "array", "items": {}}

    def test_every_array_has_items(self) -> None:
        """Chat Completions validators refuse one without."""

        def f(pair: tuple[int, int]) -> str:
            """Do."""
            return ""

        assert "items" in _property(f, "pair")


class TestTheCallIsChecked:
    @pytest.mark.asyncio
    async def test_a_value_out_of_range_never_reaches_the_function(self) -> None:
        tool, seen = _received(int, Field(2, ge=1, le=10))
        result = await tool.execute(x=99)
        assert seen == []
        assert not result.success
        assert 'invalid argument "x"' in result.error
        assert "less than or equal to 10, got 99" in result.error

    @pytest.mark.parametrize(
        ("annotation", "value"),
        [
            (int, "abc"),
            (Literal["a", "b"], "c"),
            (Colour, "green"),
            (Room, {"beds": 9}),
            (Room, {}),
            (str, None),
        ],
    )
    @pytest.mark.asyncio
    async def test_other_refusals(self, annotation: Any, value: Any) -> None:
        tool, seen = _received(annotation)
        assert not (await tool.execute(x=value)).success
        assert seen == []

    @pytest.mark.asyncio
    async def test_the_message_names_the_field_and_is_bounded(self) -> None:
        tool, _ = _received(Room)
        assert "x.beds" in (await tool.execute(x={"beds": 9})).error
        assert len((await tool.execute(x={"beds": "z" * 5000})).error) < 500

    @pytest.mark.asyncio
    async def test_a_streamable_tool_checks_too(self) -> None:
        started: list[int] = []

        async def f(n: int = Field(2, le=10)) -> AsyncGenerator[str, None]:
            """Do."""
            started.append(n)
            yield str(n)

        tool = StreamableFunctionTool(func=f)
        refused = [r async for r in tool.execute(n=11)]
        assert isinstance(refused[-1], ToolResult) and not refused[-1].success
        assert started == []
        assert [r async for r in tool.execute()][-1].data == "2"

    @pytest.mark.asyncio
    async def test_a_tool_can_opt_out(self) -> None:
        _, seen = _received(int)

        def f(x: int) -> str:
            """Do."""
            seen.append(x)
            return "ok"

        assert (await FunctionTool(func=f, validate_arguments=False).execute(x="abc")).success
        assert seen == ["abc"]


class TestATypeInTheDocstringIsCheckedToo:
    @staticmethod
    def _tool(seen: list[Any]) -> FunctionTool:
        def f(a, b: str = "1", c: int = Field(1, le=5), d=None, e=None) -> str:  # type: ignore[no-untyped-def]
            """Do.

            Args:
                a (int): No annotation.
                b (int): Another annotation.
                c (int, optional): The same type, with a range in the annotation.
                d (list[int], optional): Nested.
                e (Whatever): Not a type we know.
            """
            seen.append((a, b, c, d, e))
            return "ok"

        return FunctionTool(func=f)

    @pytest.mark.parametrize(
        "wrong", [{"a": "x"}, {"a": 1, "b": "x"}, {"a": 1, "c": 9}, {"a": 1, "d": ["x"]}]
    )
    @pytest.mark.asyncio
    async def test_a_value_of_another_type_is_refused(self, wrong: dict[str, Any]) -> None:
        seen: list[Any] = []
        assert not (await self._tool(seen).execute(**wrong)).success
        assert seen == []

    @pytest.mark.asyncio
    async def test_right_values_are_converted_and_an_unknown_type_is_not_checked(self) -> None:
        seen: list[Any] = []
        result = await self._tool(seen).execute(a="3", b=2, d=["4"], e={"any": 1})
        assert result.success, result.error
        assert seen == [(3, 2, 1, [4], {"any": 1})]

    @pytest.mark.asyncio
    async def test_the_default_need_not_match_the_docstring(self) -> None:
        seen: list[Any] = []
        assert (await self._tool(seen).execute(a=1, b="1")).success
        assert seen == [(1, "1", 1, None, None)]


class TestWhatTheFunctionReceives:
    @pytest.mark.asyncio
    async def test_the_default_inside_a_field_not_the_field(self) -> None:
        tool, seen = _received(int, Field(2, ge=1))
        await tool.execute()
        assert seen == [2]

    @pytest.mark.asyncio
    async def test_a_default_factory_makes_a_new_value_each_time(self) -> None:
        tool, seen = _received(list, Field(default_factory=list))
        await tool.execute()
        await tool.execute()
        assert seen == [[], []] and seen[0] is not seen[1]

    @pytest.mark.asyncio
    async def test_a_model_arrives_as_a_dict_with_its_defaults(self) -> None:
        tool, seen = _received(Room)
        await tool.execute(x={"beds": "2", "note": "extra"})
        assert seen == [
            {"beds": 2, "note": "extra", "view": "sea", "paint": "red", "squareMetres": None}
        ]
        assert type(seen[0]) is dict

    @pytest.mark.asyncio
    async def test_models_in_a_list_arrive_as_dicts(self) -> None:
        tool, seen = _received(list[Room])
        await tool.execute(x=[{"beds": 1, "paint": "blue"}])
        assert seen[0][0]["beds"] == 1 and seen[0][0]["paint"] == "blue"
        assert type(seen[0][0]) is dict

    @pytest.mark.parametrize(
        ("annotation", "sent", "received"),
        [
            (int, "3", 3),
            (str, 20121, "20121"),
            (Colour, "red", "red"),
            (date, "2026-12-23", "2026-12-23"),
            (Any, {"a": 1}, {"a": 1}),
        ],
    )
    @pytest.mark.asyncio
    async def test_plain_values_are_converted_and_others_left_as_sent(
        self, annotation: Any, sent: Any, received: Any
    ) -> None:
        tool, seen = _received(annotation)
        assert (await tool.execute(x=sent)).success
        assert seen == [received] and type(seen[0]) is type(received)

    @pytest.mark.asyncio
    async def test_null_for_an_optional_argument_is_its_default(self) -> None:
        tool, seen = _received(int, 5)
        await tool.execute(x=None)
        nullable, given = _received(int | None, 5)
        await nullable.execute(x=None)
        assert (seen, given) == ([5], [None])

    @pytest.mark.asyncio
    async def test_an_object_passed_from_python_is_kept(self) -> None:
        tool, seen = _received(Room)
        await tool.execute(x=Room(beds=1))
        assert isinstance(seen[0], Room)

    @pytest.mark.asyncio
    async def test_a_type_pydantic_does_not_know_is_not_checked(self) -> None:
        tool, seen = _received(Opaque)
        assert (await tool.execute(x="anything")).success
        assert seen == ["anything"]

    @pytest.mark.asyncio
    async def test_a_copied_tool_still_checks(self) -> None:
        """The loader copies a tool taken from the registry."""
        tool, _ = _received(int, Field(2, le=10))
        await tool.execute(x=1)
        assert not (await copy.deepcopy(tool).execute(x=99)).success


@pytest.mark.asyncio
async def test_an_empty_string_for_an_optional_number_is_an_argument_left_out() -> None:
    def book(guests: int = 2, inside: bool = True, name: str = "Ada") -> str:
        """Book."""
        return repr((guests, inside, name))

    tool = FunctionTool(func=book)
    assert (await tool.execute(guests="", inside="", name="")).data == "(2, True, '')"


def test_the_null_a_model_was_not_offered_is_not_in_the_refusal() -> None:
    def tag(names: list[str] | SkipJsonSchema[None] = None) -> str:
        """Tag."""
        return ""

    refusal = FunctionTool(func=tag).invalid_arguments({"names": "x"})
    assert refusal and refusal.startswith(
        """tag: invalid argument "names": Input should be a valid list, got 'x'. tag takes:"""
    )


@pytest.mark.asyncio
async def test_optional_in_a_docstring_means_it_may_be_left_out() -> None:
    def book(guests: int = 5, day: int | None = None, table=None, area: str = None) -> str:  # noqa: RUF013
        """Book.

        Args:
            guests (int, optional): How many.
            day (int, optional): When.
            table (int, optional): Which.
            area (int, optional): Where.
        """
        return repr((guests, day, table, area))

    tool = FunctionTool(func=book)
    assert tool.required_param_names() == set()
    nulls = dict.fromkeys(("guests", "day", "table", "area"))
    assert (await tool.execute()).data == "(5, None, None, None)"
    assert (await tool.execute(**nulls)).data == "(5, None, None, None)"
    assert (await tool.execute(guests=3)).data == "(3, None, None, None)"


def test_a_null_default_is_told_only_where_null_may_be_sent() -> None:
    def tool(
        a: Annotated[int, Field(description="A")] = None,  # type: ignore[assignment]  # noqa: RUF013
        b: Annotated[int | None, Field(description="B")] = None,
        c: Annotated[Any, Field(description="C")] = None,
    ) -> str:
        """Do it."""
        return ""

    properties = FunctionTool(func=tool).tool_definition["function"]["parameters"]["properties"]
    assert "default" not in properties["a"]
    assert properties["b"]["default"] is None
    assert properties["c"]["default"] is None
