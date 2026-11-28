"""Tests for the two guards: a run that repeats itself, and a call that never ran."""

from datetime import datetime
from typing import Any

import pytest

from domyn.agents.completion import loop_guard, tool_leak_guard
from domyn.agents.core import (
    BaseEvent,
    ExecutionEventType,
    InteractionContext,
    Part,
    ToolAction,
)


def _call(name: str, **parameters: Any) -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.TOOL_START,
        author="agent",
        action=ToolAction(name=name, parameters=parameters),
    )


def _text(text: str) -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.AGENT_END, author="agent", content=[Part(text=text)]
    )


def _context(history: list[BaseEvent]) -> InteractionContext:
    return InteractionContext(
        conversation_id="c1",
        user_id="u1",
        interaction_id="i1",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
        agent_input=BaseEvent(
            event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="go")]
        ),
        interaction_history=history,
    )


async def _run(hook: Any, **kwargs: Any) -> list[Any]:
    return [result async for result in hook.run(**kwargs)]


@pytest.mark.asyncio
async def test_the_same_call_three_times_stops_the_run() -> None:
    calls = [_call("grep", pattern="TODO") for _ in range(3)]
    result = (await _run(loop_guard(), event=calls[-1], context=_context(calls)))[0]
    assert result.break_execution is True
    assert "3 times in a row" in " ".join(part.text or "" for part in result.emitted_content)


@pytest.mark.asyncio
async def test_two_identical_calls_are_not_a_loop() -> None:
    calls = [_call("grep", pattern="TODO") for _ in range(2)]
    result = (await _run(loop_guard(), event=calls[-1], context=_context(calls)))[0]
    assert result.break_execution is False


@pytest.mark.asyncio
async def test_the_same_call_with_different_arguments_is_not_a_loop() -> None:
    calls = [_call("grep", pattern=word) for word in ("a", "b", "c")]
    result = (await _run(loop_guard(), event=calls[-1], context=_context(calls)))[0]
    assert result.break_execution is False


@pytest.mark.asyncio
async def test_a_short_cycle_stops_the_run() -> None:
    calls = [_call("read_file", path="a"), _call("read_file", path="b")] * 2
    result = (await _run(loop_guard(), event=calls[-1], context=_context(calls)))[0]
    assert result.break_execution is True
    assert "repeated" in " ".join(part.text or "" for part in result.emitted_content)


@pytest.mark.asyncio
async def test_a_non_tool_event_is_ignored() -> None:
    history = [_call("grep", pattern="x")]
    result = (await _run(loop_guard(), event=_text("thinking"), context=_context(history)))[0]
    assert result.break_execution is False


@pytest.mark.asyncio
async def test_a_leaked_tool_call_is_corrected() -> None:
    leaked = _text('I will read the file now <\uff5cDSML\uff5ctool_calls> {"name": "read_file"}')
    result = (await _run(tool_leak_guard(), context=_context([leaked])))[0]
    assert result.continue_with is not None
    text = " ".join(part.text or "" for part in result.continue_with.content)
    assert "no tool ran" in text


@pytest.mark.asyncio
async def test_a_clean_answer_is_left_alone() -> None:
    clean = _text("Done: answer.txt contains the result.")
    result = (await _run(tool_leak_guard(), context=_context([clean])))[0]
    assert result.continue_with is None


@pytest.mark.asyncio
async def test_the_correction_is_offered_at_most_twice() -> None:
    hook = tool_leak_guard(max_corrections=2)
    leaked = _text("<|DSML|> tool call")
    context = _context([leaked])
    first = (await _run(hook, context=context))[0]
    second = (await _run(hook, context=context))[0]
    third = (await _run(hook, context=context))[0]
    assert first.continue_with is not None
    assert second.continue_with is not None
    assert third.continue_with is None
