"""The run_config a delegating agent forwards is the remote turn's run_config.

A ``DelegateAgent`` with ``visibility: trusted`` sends its caller's run_config beside the
event (``RelayMessage.run_config``). The remote ``DomynAgentAdapter`` runs the turn with
it, so a tool that declares ``run_config`` reads it, on the turn's start and on its
resume after an approval, and the conversation it stores never holds it.
"""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from domyn.agents.adapters import DomynAgentAdapter
from domyn.agents.agents import Agent
from domyn.agents.core import (
    AgentAction,
    ApprovalType,
    BaseEvent,
    ExecutionEventType,
)
from domyn.agents.llm import BaseLLMProvider, LLMResponse
from domyn.agents.planner_strategy import ToolUseWithThoughtPlannerStrategy
from domyn.agents.tools import FunctionTool

TOKEN = "push-token-7f3a"


class _CallThenAnswer(BaseLLMProvider):
    """Calls ``notify`` once, then answers once the result is in."""

    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        if any(m.role == "tool" for m in messages):
            return LLMResponse(content="Notified.", generated_tokens=1, execution_time=0.0)
        return LLMResponse(
            content="",
            generated_tokens=1,
            execution_time=0.0,
            tool_calls=[
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "notify", "arguments": '{"message": "hi"}'},
                }
            ],
        )

    async def generate_streaming(
        self, messages: Any, **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        yield await self.generate(messages, **kwargs)


def _agent(seen: list[Any], approval_type: ApprovalType | None) -> Agent:
    def notify(message: str, run_config: dict) -> str:
        """Send a push notification to the user."""
        seen.append(run_config.get("push_token"))
        return "sent"

    return Agent(
        name="Notifier",
        description="test",
        instruction="Notify the user.",
        llm_provider=_CallThenAnswer(model_name="mock"),
        planner=ToolUseWithThoughtPlannerStrategy(),
        tools=[FunctionTool(func=notify, approval_type=approval_type)],
    )


def _start() -> BaseEvent:
    # The relay's AGENT_START: a DelegateAgent call, with its action.
    return BaseEvent(
        event_type=ExecutionEventType.AGENT_START,
        author="Caller",
        conversation_id="conv-1",
        action=AgentAction(name="Notifier", parameters={"task": "notify me"}, thought=""),
    )


async def _until(events: list[BaseEvent], event_type: ExecutionEventType) -> BaseEvent:
    for _ in range(300):
        found = [e for e in events if e.event_type == event_type]
        if found:
            return found[-1]
        await asyncio.sleep(0.01)
    raise AssertionError(f"no {event_type.value} emitted")


async def _stored(adapter: DomynAgentAdapter) -> str:
    runner = adapter._runner
    conversation = await runner.conversation_manager.get_conversation("t", "platform", "conv-1")
    assert conversation is not None
    return conversation.model_dump_json()


@pytest.mark.asyncio
async def test_a_tool_reads_the_forwarded_run_config() -> None:
    seen: list[Any] = []
    adapter = DomynAgentAdapter(root=_agent(seen, None), application_name="t")
    emitted: list[BaseEvent] = []

    async def emit(event: BaseEvent) -> None:
        emitted.append(event)

    await adapter.invoke(_start(), emit, emit, run_config={"push_token": TOKEN})
    await _until(emitted, ExecutionEventType.RESPONSE)
    stored = await _stored(adapter)
    await adapter.close()

    assert seen == [TOKEN]
    assert TOKEN not in stored
    assert not any(TOKEN in e.model_dump_json() for e in emitted)


@pytest.mark.asyncio
async def test_the_resume_after_an_approval_reads_it_too() -> None:
    seen: list[Any] = []
    adapter = DomynAgentAdapter(root=_agent(seen, ApprovalType.USER_CONFIRM), application_name="t")
    emitted: list[BaseEvent] = []

    async def emit(event: BaseEvent) -> None:
        emitted.append(event)

    await adapter.invoke(_start(), emit, emit, run_config={"push_token": TOKEN})
    request = await _until(emitted, ExecutionEventType.TOOL_NEEDS_FEEDBACK)
    answer = BaseEvent(
        event_type=ExecutionEventType.TOOL_FEEDBACK,
        author="Caller",
        conversation_id="conv-1",
        action=request.action.model_copy(update={"approve": True}),
    )
    # The delegating transport sends the resume in an envelope with the run_config too.
    await adapter.invoke(answer, emit, emit, run_config={"push_token": TOKEN})
    await _until(emitted, ExecutionEventType.RESPONSE)
    stored = await _stored(adapter)
    await adapter.close()

    assert seen == [TOKEN]
    assert TOKEN not in stored


@pytest.mark.asyncio
async def test_without_one_the_turn_has_an_empty_run_config() -> None:
    seen: list[Any] = []
    adapter = DomynAgentAdapter(root=_agent(seen, None), application_name="t")
    emitted: list[BaseEvent] = []

    async def emit(event: BaseEvent) -> None:
        emitted.append(event)

    await adapter.invoke(_start(), emit, emit)
    await _until(emitted, ExecutionEventType.RESPONSE)
    await adapter.close()

    assert seen == [None]
