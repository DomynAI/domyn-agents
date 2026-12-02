"""An answer cut because the request filled a window the provider does not report:
LLM_END carries the window, prompt plus answer, for both tool-use planners."""

from typing import Any

import pytest
from pydantic import Field

from domyn.agents import Agent, BaseEvent, ExecutionEventType, Part, Runner
from domyn.agents.core import WINDOW_FILLED_METADATA_KEY
from domyn.agents.llm import BaseLLMProvider, LLMResponse
from domyn.agents.llm.context_window import assume_context_window
from domyn.agents.planner_strategy import PlannerStrategyFactory

PLANNERS = ["tool_use", "tool_use_thought"]
CUT = {"prompt_tokens": 1_000, "completion_tokens": 500}


class _Provider(BaseLLMProvider):
    """Answers once, ending as `finish_reason` says."""

    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None
    finish_reason: str = "length"
    generation_params: dict[str, Any] = Field(default_factory=dict)

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="Half an answ",
            usage=CUT,
            generated_tokens=1,
            execution_time=0.0,
            finish_reason=self.finish_reason,
        )

    async def generate_streaming(self, messages: Any, **kwargs: Any) -> Any:
        """Like the real providers: text first, usage and finish reason on a closing chunk."""
        yield LLMResponse(content="Half an answ", generated_tokens=0, execution_time=0.0)
        yield LLMResponse(
            content="",
            usage=CUT,
            generated_tokens=0,
            execution_time=0.0,
            finish_reason=self.finish_reason,
        )


async def _llm_end(provider: BaseLLMProvider, planner: str, stream: bool) -> BaseEvent:
    agent = Agent(
        name="A",
        description="d",
        instruction="i",
        llm_provider=provider,
        planner=PlannerStrategyFactory.from_config({"type": planner}, save_in_registry=False),
        stream=stream,
    )
    async for event in Runner().run(
        application_name="app",
        user_id="u",
        root=agent,
        user_input=BaseEvent(
            event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="go")]
        ),
        conversation_id="c1",
    ):
        if event.event_type == ExecutionEventType.LLM_END:
            return event
    raise AssertionError("no LLM_END")


def _assumed(**fields: Any) -> _Provider:
    provider = _Provider(**fields)
    assume_context_window(provider, 150_000)
    return provider


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_a_cut_answer_on_an_assumed_window_names_the_window(
    planner: str, stream: bool
) -> None:
    end = await _llm_end(_assumed(), planner, stream)
    assert end.metadata[WINDOW_FILLED_METADATA_KEY] == 1_500


@pytest.mark.asyncio
async def test_an_answer_cut_by_max_tokens_says_nothing() -> None:
    """As long as `max_tokens`: the ceiling cut it, not the window."""
    provider = _assumed(generation_params={"max_tokens": 500})
    end = await _llm_end(provider, "tool_use_thought", True)
    assert WINDOW_FILLED_METADATA_KEY not in end.metadata


@pytest.mark.asyncio
async def test_an_answer_shorter_than_max_tokens_still_names_it() -> None:
    provider = _assumed(generation_params={"max_tokens": 4_000})
    end = await _llm_end(provider, "tool_use_thought", True)
    assert end.metadata[WINDOW_FILLED_METADATA_KEY] == 1_500


@pytest.mark.asyncio
async def test_a_declared_window_says_nothing() -> None:
    end = await _llm_end(_Provider(context_window=150_000), "tool_use_thought", True)
    assert WINDOW_FILLED_METADATA_KEY not in end.metadata


@pytest.mark.asyncio
async def test_a_finished_answer_says_nothing() -> None:
    end = await _llm_end(_assumed(finish_reason="stop"), "tool_use_thought", True)
    assert WINDOW_FILLED_METADATA_KEY not in end.metadata
