"""Tests for the completion gate: the ending a run cannot skip."""

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from domyn.agents.completion import CompletionState, completion_gate
from domyn.agents.core import BaseEvent, ExecutionEventType, InteractionContext, Part


def _context() -> InteractionContext:
    return InteractionContext(
        conversation_id="c1",
        user_id="u1",
        interaction_id="i1",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
        agent_input=BaseEvent(
            event_type=ExecutionEventType.USER_INPUT,
            author="user",
            content=[Part(text="write answer.txt")],
        ),
    )


async def _run(hook: Any, context: InteractionContext) -> list[Any]:
    return [result async for result in hook.run(context=context, agent=None)]


@pytest.fixture
def state(tmp_path: Path) -> CompletionState:
    subprocess.run(["git", "-C", str(tmp_path), "init"], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            "commit",
            "--allow-empty",
            "-m",
            "start",
        ],
        check=True,
        capture_output=True,
    )
    return CompletionState(tmp_path)


def _submitted(state: CompletionState) -> None:
    (state.directory / "answer.txt").write_text("done\n")
    state.checklist_path.parent.mkdir(parents=True, exist_ok=True)
    state.checklist_path.write_text("- [x] the file exists\n")
    state.submit("wrote answer.txt", "cat answer.txt -> done")


@pytest.mark.asyncio
async def test_an_unsubmitted_run_is_sent_back_to_work(state: CompletionState) -> None:
    context = _context()
    results = await _run(completion_gate(state), context)

    assert len(results) == 1
    result = results[0]
    assert result.new_context is context
    assert result.continue_with is not None
    text = " ".join(part.text or "" for part in result.continue_with.content)
    assert "unchanged" in text
    assert "no checklist" in text
    assert "ends when submit is accepted" in text


@pytest.mark.asyncio
async def test_a_submitted_run_is_allowed_to_end(state: CompletionState) -> None:
    _submitted(state)
    results = await _run(completion_gate(state), _context())
    assert results[0].continue_with is None
    assert results[0].new_context is not None


@pytest.mark.asyncio
async def test_the_gate_bounds_itself(state: CompletionState) -> None:
    hook = completion_gate(state, max_nudges=2)
    context = _context()
    first = (await _run(hook, context))[0]
    second = (await _run(hook, context))[0]
    third = (await _run(hook, context))[0]
    assert first.continue_with is not None
    assert second.continue_with is not None
    assert third.continue_with is None
    assert state.nudges == 2


@pytest.mark.asyncio
async def test_the_last_continuation_says_it_is_the_last(state: CompletionState) -> None:
    hook = completion_gate(state, max_nudges=1)
    result = (await _run(hook, _context()))[0]
    text = " ".join(part.text or "" for part in result.continue_with.content)
    assert "last continuation" in text


@pytest.mark.asyncio
async def test_the_gate_does_not_fire_after_a_submission_mid_run(state: CompletionState) -> None:
    hook = completion_gate(state)
    context = _context()
    assert (await _run(hook, context))[0].continue_with is not None
    _submitted(state)
    assert (await _run(hook, context))[0].continue_with is None
