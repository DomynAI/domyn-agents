"""An argument the model sends that the tool does not take.

It is dropped, as it always was, and the call runs without it. The result says so,
so that a misnamed argument (``timeout_seconds`` for ``timeout``) is not taken by the
model for one that was used.
"""

# No `from __future__ import annotations`: FunctionTool introspects the tool
# signature at construction time.
import json
from typing import Any

import pytest

from domyn.agents import Agent, Runner
from domyn.agents.core import BaseEvent, ExecutionEventType, Part
from domyn.agents.llm import BaseLLMProvider, LLMResponse, LLMToolCall, ToolCallFunction
from domyn.agents.planner_strategy import PlannerStrategyFactory
from domyn.agents.tools import FunctionTool
from domyn.agents.tools.base import IGNORED_ARGUMENTS_METADATA_KEY


class _Calls(BaseLLMProvider):
    """Makes ``calls`` one after another, one per request, then answers."""

    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None
    calls: list[tuple[str, dict[str, Any]]] = []  # noqa: RUF012 (a pydantic field)

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        done = sum(1 for m in messages if getattr(m, "role", "") == "tool")
        if done >= len(self.calls):
            return LLMResponse(content="Done.", generated_tokens=1, execution_time=0.0)
        name, arguments = self.calls[done]
        call = LLMToolCall(
            id=f"call-{done}",
            function=ToolCallFunction(name=name, arguments=json.dumps(arguments)),
        )
        return LLMResponse(content="", generated_tokens=1, execution_time=0.0, tool_calls=[call])

    async def generate_streaming(self, messages: Any, **kwargs: Any) -> Any:
        yield


async def _results(tool: FunctionTool, arguments: dict[str, Any]) -> list[BaseEvent]:
    agent = Agent(
        name="Assistant",
        description="d",
        instruction="i",
        llm_provider=_Calls(calls=[(tool.name, arguments)]),
        planner=PlannerStrategyFactory.from_config({"type": "tool_use"}, save_in_registry=False),
        tools=[tool],
    )
    events = [
        event
        async for event in Runner().run(
            application_name="app",
            user_id="u1",
            root=agent,
            user_input=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="go")]
            ),
            conversation_id="conv-1",
        )
    ]
    return [
        event
        for event in events
        if event.event_type in (ExecutionEventType.TOOL_END, ExecutionEventType.TOOL_ERROR)
    ]


def search(query: str, limit: int = 5) -> str:
    """Search.

    Args:
        query: What to look for.
        limit: How many results.
    """
    return f"found {query} ({limit})"


def lookup(query: str) -> dict:
    """Look something up.

    Args:
        query: What to look for.
    """
    return {"query": query}


class TestAnArgumentTheToolDoesNotTake:
    @pytest.mark.asyncio
    async def test_is_dropped_and_named_after_the_result(self) -> None:
        tool = FunctionTool(func=search)

        (end,) = await _results(tool, {"query": "x", "max_results": 3})

        assert end.event_type is ExecutionEventType.TOOL_END
        observation = end.action.observation
        assert observation.startswith("found x (5)")
        assert observation.endswith(tool.ignored_arguments_note(["max_results"]))
        assert '[Ignored argument "max_results": search does not take it.' in observation
        assert "It takes: query (string, required), limit (integer, optional)." in observation
        assert end.metadata[IGNORED_ARGUMENTS_METADATA_KEY] == ["max_results"]

    @pytest.mark.asyncio
    async def test_a_structured_result_is_left_as_the_tool_returned_it(self) -> None:
        (end,) = await _results(FunctionTool(func=lookup), {"query": "x", "verbose": True})

        assert end.action.observation == {"query": "x"}
        assert end.metadata[IGNORED_ARGUMENTS_METADATA_KEY] == ["verbose"]

    @pytest.mark.asyncio
    async def test_a_failed_call_names_it_beside_the_error(self) -> None:
        """The usual case: the required argument sent under another name."""
        (end,) = await _results(FunctionTool(func=search), {"q": "x"})

        assert end.event_type is ExecutionEventType.TOOL_ERROR
        assert 'missing required argument "query"' in end.action.observation
        assert '[Ignored argument "q"' in end.action.observation

    @pytest.mark.asyncio
    async def test_a_call_that_fits_says_nothing(self) -> None:
        (end,) = await _results(FunctionTool(func=search), {"query": "x", "limit": 2})

        assert end.action.observation == "found x (2)"
        assert IGNORED_ARGUMENTS_METADATA_KEY not in end.metadata

    @pytest.mark.asyncio
    async def test_an_alias_is_taken_and_not_named(self) -> None:
        tool = FunctionTool(func=search, argument_aliases={"query": ["q"]})

        (end,) = await _results(tool, {"q": "x"})

        assert end.action.observation == "found x (5)"
        assert IGNORED_ARGUMENTS_METADATA_KEY not in end.metadata
