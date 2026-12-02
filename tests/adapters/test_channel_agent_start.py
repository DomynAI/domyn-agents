"""A turn started by a channel's AGENT_START (Telegram, Kafka…), which names no agent.

The adapter gives it to the runner as the USER_INPUT it is. Resumed after an approval,
the model must read the task, its call and the call's result, in that order: given as an
AGENT_START, the start was hidden from the history, read back after the result, and the
runner failed on its missing action.
"""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from domyn.agents.adapters import DomynAgentAdapter
from domyn.agents.adapters.domyn_agent import _as_runner_input
from domyn.agents.agents import Agent
from domyn.agents.core import (
    AgentAction,
    ApprovalType,
    BaseEvent,
    ExecutionEventType,
    Part,
)
from domyn.agents.llm import BaseLLMProvider, LLMResponse
from domyn.agents.planner_strategy import ToolUseWithThoughtPlannerStrategy
from domyn.agents.tools import DelegateTool


class _BlockThenAnswer(BaseLLMProvider):
    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None

    def __init__(self) -> None:
        super().__init__(model_name="mock")
        object.__setattr__(self, "requests", [])

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        self.requests.append(list(messages))
        if any(m.role == "tool" for m in messages):
            return LLMResponse(content="Blocked.", generated_tokens=1, execution_time=0.0)
        return LLMResponse(
            content="",
            generated_tokens=1,
            execution_time=0.0,
            tool_calls=[
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "block_card", "arguments": '{"card_id": "K-1"}'},
                }
            ],
        )

    async def generate_streaming(
        self, messages: Any, **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        yield await self.generate(messages, **kwargs)


async def _until(events: list[BaseEvent], event_type: ExecutionEventType) -> BaseEvent:
    for _ in range(200):
        found = [e for e in events if e.event_type == event_type]
        if found:
            return found[-1]
        await asyncio.sleep(0.01)
    raise AssertionError(f"no {event_type.value} emitted")


@pytest.mark.asyncio
async def test_a_resumed_turn_reads_its_task_before_the_result() -> None:
    llm = _BlockThenAnswer()
    tool = DelegateTool(
        tool_name="block_card",
        tool_description="Block a card.",
        tool_parameters={"card_id": {"type": "string"}},
        required_params=["card_id"],
        approval_type=ApprovalType.USER_CONFIRM,
        wrapped=lambda card_id: "blocked",
    )
    agent = Agent(
        name="Analyst",
        description="test",
        instruction="Block cards.",
        llm_provider=llm,
        planner=ToolUseWithThoughtPlannerStrategy(),
        tools=[tool],
    )
    adapter = DomynAgentAdapter(root=agent, application_name="t")
    emitted: list[BaseEvent] = []

    async def emit(event: BaseEvent) -> None:
        emitted.append(event)

    start = BaseEvent(
        event_type=ExecutionEventType.AGENT_START,
        author="fraud.alerts",
        content=[Part(text='{"alert_id": "A-1"}')],
        conversation_id="A-1",
    )
    await adapter.invoke(start, emit, emit)
    request = await _until(emitted, ExecutionEventType.TOOL_NEEDS_FEEDBACK)

    answer = BaseEvent(
        event_type=ExecutionEventType.TOOL_FEEDBACK,
        author="analyst",
        conversation_id="A-1",
        action=request.action.model_copy(update={"approve": True}),
    )
    await adapter.invoke(answer, emit, emit)
    await _until(emitted, ExecutionEventType.RESPONSE)
    await adapter.close()

    assert not [e for e in emitted if e.event_type == ExecutionEventType.ERROR_OCCURRED]
    resumed = [m for m in llm.requests[-1] if m.role != "system"]
    assert [m.role for m in resumed] == ["user", "assistant", "tool"]
    assert "A-1" in resumed[0].content


def test_only_a_start_that_names_no_agent_becomes_a_user_input() -> None:
    from_a_channel = BaseEvent(
        event_type=ExecutionEventType.AGENT_START, author="user", content=[Part(text="hi")]
    )
    as_input = _as_runner_input(from_a_channel)
    assert as_input.event_type == ExecutionEventType.USER_INPUT
    assert as_input.event_id == from_a_channel.event_id
    assert as_input.content == from_a_channel.content

    # The relay's AGENT_START is a DelegateAgent call: it is the turn's start as it is.
    from_the_relay = BaseEvent(
        event_type=ExecutionEventType.AGENT_START,
        author="Caller",
        action=AgentAction(name="Analyst", parameters={"task": "hi"}, thought=""),
    )
    assert _as_runner_input(from_the_relay) is from_the_relay
