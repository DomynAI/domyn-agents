"""The gate through a real runner: a model that stops talking is sent back to work."""

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
import yaml

from domyn.agents import BaseEvent, ExecutionEventType, Part, Runner
from domyn.agents.cli.commands.run_headless.command import (
    COMPLETION_INSTRUCTIONS,
    run_headless_config,
)
from domyn.agents.completion import CompletionState, completion_gate, submit_tool
from domyn.agents.loader import load_application_from_file

ENDPOINT = "http://127.0.0.1:8787/v1"


def _answer(text: str = "done") -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"completion_tokens": 1},
    }


async def _run(
    tmp_path: Path, *, gate: bool, answer: dict[str, Any] | None = None
) -> list[BaseEvent]:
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
                instructions=COMPLETION_INSTRUCTIONS,
                workspace=str(workspace),
            )
        )
    )
    agent = await load_application_from_file(str(path))
    if gate:
        state = CompletionState(workspace)
        agent.tools.append(submit_tool(state))
        agent.hooks.append(completion_gate(state))

    user_input = BaseEvent(
        event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="write it")]
    )
    with respx.mock:
        respx.post(f"{ENDPOINT}/chat/completions").mock(
            return_value=httpx.Response(200, json=answer or _answer())
        )
        return [
            event
            async for event in Runner().run(
                application_name="test",
                user_id="u",
                user_input=user_input,
                root=agent,
                conversation_id="c1",
            )
        ]


@pytest.mark.asyncio
async def test_without_the_gate_one_answer_ends_the_turn(tmp_path: Path) -> None:
    events = await _run(tmp_path, gate=False)
    calls = [e for e in events if e.event_type == ExecutionEventType.LLM_START]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_with_the_gate_the_model_is_sent_back_to_work(tmp_path: Path) -> None:
    events = await _run(tmp_path, gate=True)
    calls = [e for e in events if e.event_type == ExecutionEventType.LLM_START]
    # The first answer, then one continuation per nudge, then the gate lets it end.
    assert len(calls) == 3
    nudges = [
        e
        for e in events
        if e.event_type == ExecutionEventType.USER_INPUT and e.author == "completion_gate"
    ]
    assert len(nudges) == 2
    text = " ".join(part.text or "" for part in nudges[0].content)
    assert "unchanged" in text
    assert "ends when submit is accepted" in text
