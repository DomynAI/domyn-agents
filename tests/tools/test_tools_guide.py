"""What the tools guide says a tool does is what it does: its code runs, its tables hold."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from domyn.agents import FunctionTool

GUIDE = (Path(__file__).parents[2] / "docs/docs/guides/tools.md").read_text(encoding="utf-8")


def _section(title: str) -> str:
    """The text under a heading, up to the next one of any level."""
    _, _, after = GUIDE.partition(f"# {title}\n")
    assert after, f"the guide has no section {title!r}"
    return re.split(r"^#{2,} ", after, maxsplit=1, flags=re.MULTILINE)[0]


def _function(section: str, name: str) -> Any:
    [code] = [
        c
        for c in re.findall(r"```python\n(.*?)```", _section(section), re.DOTALL)
        if f"def {name}(" in c
    ]
    namespace: dict[str, Any] = {}
    exec(code, namespace)
    return namespace[name]


def _properties(tool: FunctionTool) -> dict[str, Any]:
    properties: dict[str, Any] = tool.tool_definition["function"]["parameters"]["properties"]
    return properties


def test_the_schema_shown_is_the_one_the_model_gets() -> None:
    tool = FunctionTool(func=_function("Function tools", "search_documents"))
    [shown] = re.findall(r"```json\n(.*?)```", _section("Signature and docstring"), re.DOTALL)
    assert tool.tool_definition["function"] == json.loads(shown)


def test_everything_in_the_signature() -> None:
    days = _properties(FunctionTool(func=_function("Everything in the signature", "get_forecast")))[
        "days"
    ]
    assert days == {
        "type": "integer",
        "minimum": 1,
        "maximum": 7,
        "default": 1,
        "description": "How many days to return.",
    }


@pytest.mark.asyncio
async def test_the_table_that_is_too_large_is_refused_in_the_words_shown() -> None:
    tool = FunctionTool(func=_function("Constraints on the arguments", "book_table"))
    error = (await tool.execute(guests=99)).error
    [shown] = re.findall(r"`(invalid argument [^`]*)`", _section("Constraints on the arguments"))
    assert error is not None and shown in error
    assert (await tool.execute(guests="3", area="terrace")).success


@pytest.mark.parametrize("name", ["city", "town", "location"])
def test_the_other_names_are_taken(name: str) -> None:
    tool = FunctionTool(func=_function("Other names for an argument", "get_forecast"))
    assert tool._resolve_aliases({name: "Rome", "num_days": 2}) == {"city": "Rome", "days": 2}
    assert set(_properties(tool)) == {"city", "days"}


def test_the_priority_table() -> None:
    """Each row builds a tool from its signature and docstring, and names what is seen."""
    rows = re.findall(
        r"^\| `(size.*?)` \| (.*?) \| (.*?) \|$", _section("Which one has priority"), re.M
    )
    assert len(rows) == 7
    for signature, docstring, seen in rows:
        namespace: dict[str, Any] = {}
        args = (
            "" if docstring == "nothing" else f"\n\n    Args:\n        {docstring.strip('`')}\n    "
        )
        exec(
            "from typing import Annotated\nfrom pydantic import Field\n"
            f"def f({signature}):\n    '''Do.{args}'''\n",
            namespace,
        )
        size = _properties(FunctionTool(func=namespace["f"]))["size"]
        named = re.match(r"`(\w+)`", seen)
        assert size.get("type") == (named[1] if named else None), signature
        assert size.get("minimum") == (1 if "at least 1" in seen else None), signature
        if "described as" in seen:
            assert size["description"] in seen


@pytest.mark.asyncio
async def test_the_optional_arguments_table() -> None:
    rows = re.findall(
        r"^\| `(days.*?)` \| `(.*?)` \| `(.*?)` \|$", _section("Optional arguments"), re.M
    )
    assert len(rows) == 3
    for signature, left_out, null in rows:
        namespace: dict[str, Any] = {}
        exec(
            "from typing import Annotated\nfrom pydantic import Field\n"
            f"def f({signature.replace(chr(92), '')}):\n    '''Do.'''\n    return repr(days)\n",
            namespace,
        )
        tool = FunctionTool(func=namespace["f"])
        assert (await tool.execute()).data == left_out, signature
        assert (await tool.execute(days=None)).data == null, signature
