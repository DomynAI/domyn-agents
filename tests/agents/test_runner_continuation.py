"""A post_agent_call hook can keep the root agent working instead of ending the turn.

``HookResult.continue_with`` is documented as the way a "you are not done, keep
going" policy is expressed as a hook. It worked for a sub-agent's AGENT_END and
not for the root agent's final response, which is the case every completion
verifier has: the agent answers, and the answer is the end of the turn.
"""

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
import yaml

from domyn.agents import BaseEvent, ExecutionEventType, Part, Runner
from domyn.agents.cli.commands.run_headless.command import run_headless_config
from domyn.agents.core import InteractionContext
from domyn.agents.hooks import FunctionHook, HookPhase, HookResult, HookType
from domyn.agents.hooks.base import InputFields
from domyn.agents.loader import load_application_from_file

ENDPOINT = "http://127.0.0.1:8787/v1"


def _answer() -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"completion_tokens": 1},
    }


def _hook(times: int, *, break_too: bool = False) -> FunctionHook:
    """A hook that asks to continue the turn *times* times."""
    seen = {"count": 0}

    def keep_going(interaction_context: InteractionContext) -> HookResult:
        if seen["count"] >= times:
            return HookResult(new_context=interaction_context)
        seen["count"] += 1
        return HookResult(
            new_context=interaction_context,
            break_execution=break_too,
            continue_with=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT,
                author="keep_going",
                content=[Part(text="not done yet")],
            ),
        )

    return FunctionHook(
        name="keep_going",
        fun=keep_going,
        trigger=HookPhase.POST_AGENT_CALL,
        type=HookType.UPDATER,
        input_fields=[InputFields.INTERACTION_CONTEXT],
    )


async def _run(tmp_path: Path, hook: FunctionHook, **runner: Any) -> list[BaseEvent]:
    workspace = tmp_path / "work"
    workspace.mkdir()
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            run_headless_config(
                model="the-model",
                url=ENDPOINT,
                api_key_env=None,
                context_window=None,
                max_tokens=None,
                temperature=None,
                reasoning_effort=None,
                max_iterations=1000,
                instructions=None,
                workspace=str(workspace),
            )
        )
    )
    agent = await load_application_from_file(str(path))
    agent.hooks.append(hook)
    user_input = BaseEvent(
        event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="go")]
    )
    with respx.mock:
        respx.post(f"{ENDPOINT}/chat/completions").mock(
            return_value=httpx.Response(200, json=_answer())
        )
        return [
            event
            async for event in Runner(**runner).run(
                application_name="test",
                user_id="u",
                user_input=user_input,
                root=agent,
                conversation_id="c1",
            )
        ]


@pytest.mark.asyncio
async def test_the_root_turn_continues_when_a_hook_asks(tmp_path: Path) -> None:
    events = await _run(tmp_path, _hook(1))
    calls = [e for e in events if e.event_type == ExecutionEventType.LLM_START]
    assert len(calls) == 2
    continued = [e for e in events if e.event_type == ExecutionEventType.USER_INPUT]
    assert [e.author for e in continued] == ["keep_going"]
    assert continued[0].metadata["continuation"] is True
    assert continued[0].metadata["requested_by"] == "keep_going"


@pytest.mark.asyncio
async def test_the_runner_caps_the_continuations(tmp_path: Path) -> None:
    events = await _run(tmp_path, _hook(99), max_turn_continuations=2)
    calls = [e for e in events if e.event_type == ExecutionEventType.LLM_START]
    assert len(calls) == 3
    capped = [e for e in events if e.error_code == "ContinuationCapReached"]
    assert len(capped) == 1


@pytest.mark.asyncio
async def test_break_execution_wins_over_continue(tmp_path: Path) -> None:
    events = await _run(tmp_path, _hook(1, break_too=True))
    calls = [e for e in events if e.event_type == ExecutionEventType.LLM_START]
    assert len(calls) == 1
