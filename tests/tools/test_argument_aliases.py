"""Other names a model may send for an argument, given in the signature or on the tool."""

from typing import Annotated, Any

import pytest
from pydantic import AliasChoices, Field

from domyn.agents.approvals.subject import build_request
from domyn.agents.core import ApprovalType
from domyn.agents.tools import FunctionTool, StreamableFunctionTool
from domyn.agents.tools.base import model_arguments


def forecast(
    city: Annotated[str, Field(validation_alias=AliasChoices("town", "location"))],
    days: Annotated[int, Field(alias="num_days", ge=1)] = 1,
) -> str:
    """Get the forecast.

    Args:
        city: The city.
        days: How many days.
    """
    return f"{city} {days}"


def in_the_default(size: int = Field(2, alias="width")) -> str:
    """Take a size."""
    return str(size)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        ({"city": "Rome", "days": 2}, "Rome 2"),
        ({"town": "Rome"}, "Rome 1"),
        ({"location": "Rome", "num_days": "3"}, "Rome 3"),
        ({"city": "Rome", "town": "Milan"}, "Rome 1"),
        ({"town": "Milan", "city": "Rome"}, "Rome 1"),
    ],
)
async def test_an_alias_gives_the_argument(sent: dict[str, Any], expected: str) -> None:
    assert (await FunctionTool(func=forecast).execute(**sent)).data == expected


@pytest.mark.asyncio
async def test_one_written_in_the_default_works_too() -> None:
    assert (await FunctionTool(func=in_the_default).execute(width=5)).data == "5"


@pytest.mark.asyncio
async def test_a_streamable_tool_takes_them() -> None:
    async def stream(city: Annotated[str, Field(alias="town")]):
        """Stream it."""
        yield city

    results = [r async for r in StreamableFunctionTool(func=stream).execute(town="Rome")]
    assert "Rome" in str(results)


def test_the_model_is_told_the_parameters_own_name_only() -> None:
    definition = FunctionTool(func=forecast).tool_definition["function"]["parameters"]
    assert list(definition["properties"]) == ["city", "days"]
    assert definition["required"] == ["city"]
    for alias in ("town", "location", "num_days"):
        assert alias not in str(definition)


def test_a_value_sent_under_an_alias_is_checked() -> None:
    refusal = FunctionTool(func=forecast).invalid_arguments({"town": "Rome", "num_days": 0})
    assert refusal and 'invalid argument "days"' in refusal


def test_those_of_the_tool_are_added_to_those_of_the_signature() -> None:
    tool = FunctionTool(func=forecast, argument_aliases={"city": ["place"]})
    assert tool.alias_targets() == {
        "place": "city",
        "town": "city",
        "location": "city",
        "num_days": "days",
    }


def test_an_alias_never_takes_another_arguments_value_nor_the_runners() -> None:
    def move(
        source: Annotated[str, Field(alias="target")],
        target: Annotated[str, Field(validation_alias=AliasChoices("state", "dest"))],
    ) -> str:
        """Move it."""
        return f"{source} {target}"

    tool = FunctionTool(func=move)
    assert tool.alias_targets() == {"dest": "target"}
    assert model_arguments(tool, {"source": "a", "target": "b", "state": "c"}) == (
        {"source": "a", "target": "b"},
        ["state"],
    )


def test_the_user_is_asked_about_the_value_sent_under_an_alias() -> None:
    tool = FunctionTool(
        func=forecast, approval_type=ApprovalType.USER_CONFIRM, approval_subject=["city"]
    )
    by_alias = build_request(tool, {"town": "Rome"})
    assert "Rome" in by_alias.subject
    assert by_alias.subject == build_request(tool, {"city": "Rome"}).subject
