"""react ends the turn on a provider error, after a few waits for a transient one.

It used to send the same request again at once on every iteration, up to
``max_iterations``: a prompt too long cost 25 rejected requests, and the turn ended
on ``Reached maximum iterations`` rather than on an error a channel reports.
"""

import json
import logging
from collections.abc import Callable

import httpx
import pytest
import respx

from domyn.agents import Agent, BaseEvent, ExecutionEventType, Part, Runner
from domyn.agents.channels._approvals import is_failure
from domyn.agents.llm import VLLMProvider
from domyn.agents.planner_strategy import ReactPlannerStrategy

_URL = "http://vllm.test/v1/chat/completions"
_ANSWER = (
    "<thought>Nothing to look up.</thought>"
    '<action>{"name": "RESPOND", "arguments": {"text": "hello"}}</action>'
)
_TOO_LONG = {
    "error": {
        "message": "This model's maximum context length is 262144 tokens. However, your "
        "prompt contains at least 262145 input tokens.",
        "code": 400,
    }
}


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ReactPlannerStrategy, "transient_retry_delays", (0.0, 0.0, 0.0))


def _server(
    failures: list[httpx.Response | Exception], sent: list[bool]
) -> Callable[[httpx.Request], httpx.Response]:
    """Fails with ``failures`` in order, then answers; records each request."""

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(True)
        if failures:
            failure = failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": _ANSWER}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    return handle


async def _turn() -> list[BaseEvent]:
    agent = Agent(
        name="A",
        description="d",
        instruction="i",
        stream=False,
        llm_provider=VLLMProvider(url=_URL, model_name="m"),
        planner=ReactPlannerStrategy(),
    )
    return [
        event
        async for event in Runner().run(
            application_name="a",
            user_id="u",
            root=agent,
            user_input=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="hi")]
            ),
            conversation_id="c",
        )
    ]


def _of(events: list[BaseEvent], kind: ExecutionEventType) -> list[BaseEvent]:
    return [event for event in events if event.event_type == kind]


def _texts(events: list[BaseEvent]) -> list[str]:
    return [
        p.text for e in _of(events, ExecutionEventType.RESPONSE) for p in e.content or [] if p.text
    ]


@pytest.mark.asyncio
@respx.mock
async def test_a_prompt_too_long_ends_the_turn_after_one_request() -> None:
    sent: list[bool] = []
    respx.post(_URL).mock(
        side_effect=_server([httpx.Response(400, json=_TOO_LONG) for _ in range(30)], sent)
    )

    events = await _turn()

    assert len(sent) == 1
    assert [e.error_code for e in _of(events, ExecutionEventType.LLM_PROVIDER_ERROR)] == ["400"]
    (error,) = _of(events, ExecutionEventType.ERROR_OCCURRED)
    assert error.error_code == "400"
    assert is_failure(error)
    assert not any("maximum iterations" in text for text in _texts(events))


@pytest.mark.asyncio
@respx.mock
async def test_a_transient_error_is_retried_and_the_answer_arrives(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sent: list[bool] = []
    failures: list[httpx.Response | Exception] = [
        httpx.Response(503, text="busy"),
        httpx.ReadTimeout("slow"),
    ]
    respx.post(_URL).mock(side_effect=_server(failures, sent))

    with caplog.at_level(logging.WARNING, logger="domyn.agents"):
        events = await _turn()

    assert len(sent) == 3
    assert _texts(events) == ["hello"]
    assert not _of(events, ExecutionEventType.LLM_PROVIDER_ERROR)
    assert not _of(events, ExecutionEventType.ERROR_OCCURRED)
    assert caplog.text.count("retrying in 0s") == 2


@pytest.mark.asyncio
@respx.mock
async def test_a_transient_error_that_lasts_ends_the_turn() -> None:
    sent: list[bool] = []
    respx.post(_URL).mock(
        side_effect=_server([httpx.Response(503, text="busy") for _ in range(30)], sent)
    )

    events = await _turn()

    assert len(sent) == 1 + len(ReactPlannerStrategy.transient_retry_delays)
    assert [e.error_code for e in _of(events, ExecutionEventType.LLM_PROVIDER_ERROR)] == ["503"]
    assert len(_of(events, ExecutionEventType.ERROR_OCCURRED)) == 1
    assert not _texts(events)


@pytest.mark.asyncio
@respx.mock
async def test_a_request_that_times_out_every_time_is_reported_as_such() -> None:
    sent: list[bool] = []
    failures: list[httpx.Response | Exception] = [httpx.ReadTimeout("slow")] * 30
    respx.post(_URL).mock(side_effect=_server(failures, sent))

    events = await _turn()

    assert len(sent) == 1 + len(ReactPlannerStrategy.transient_retry_delays)
    (failure,) = _of(events, ExecutionEventType.LLM_PROVIDER_ERROR)
    assert failure.error_message == "Request timed out"
    (error,) = _of(events, ExecutionEventType.ERROR_OCCURRED)
    assert error.error_message == "LLM error: Request timed out"
