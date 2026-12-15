"""react drops its grammar only when the provider refuses it, and only for that agent
on that model.

A 5xx or a prompt too long is not a refusal of the grammar: retried without it, the
request fails again, and the grammar used to be lost for the rest of the process.
"""

import json
import logging
from collections.abc import Callable

import httpx
import pytest
import respx

from domyn.agents import Agent, BaseEvent, ExecutionEventType, Part, Runner
from domyn.agents.llm import VLLMProvider
from domyn.agents.loader import load_application_from_config_new
from domyn.agents.planner_strategy import ReactPlannerStrategy

_URL = "http://vllm.test/v1/chat/completions"
_OTHER_URL = "http://other.test/v1/chat/completions"
_ANSWER = (
    "<thought>Nothing to look up.</thought>"
    '<action>{"name": "RESPOND", "arguments": {"text": "hello"}}</action>'
)
# Bodies as vLLM words them, behind a LiteLLM gateway.
_GRAMMAR_ERROR = {"error": {"message": "Grammar error: 1(8): lexer error", "code": 400}}
_TOO_LONG = {
    "error": {
        "message": "This model's maximum context length is 262144 tokens. However, your "
        "prompt contains at least 262145 input tokens.",
        "code": 400,
    }
}


def _answer(stream: bool) -> httpx.Response:
    if not stream:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": _ANSWER}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
    chunk = {"choices": [{"delta": {"content": _ANSWER}, "finish_reason": "stop"}]}
    return httpx.Response(200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


def _server(
    failures: list[httpx.Response], grammar: list[bool], stream: bool = False
) -> Callable[[httpx.Request], httpx.Response]:
    """Answers with ``failures`` in order, then with an answer; records whether each
    request carried a grammar."""

    def handle(request: httpx.Request) -> httpx.Response:
        grammar.append("structured_outputs" in json.loads(request.content))
        return failures.pop(0) if failures else _answer(stream)

    return handle


def _agent(stream: bool = False) -> Agent:
    return Agent(
        name="A",
        description="d",
        instruction="i",
        stream=stream,
        llm_provider=VLLMProvider(url=_URL, model_name="m"),
        planner=ReactPlannerStrategy(max_iterations=2),
    )


async def _turn(runner: Runner, agent: Agent, conversation_id: str = "c") -> list[str]:
    answers: list[str] = []
    async for event in runner.run(
        application_name="a",
        user_id="u",
        root=agent,
        user_input=BaseEvent(
            event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="hi")]
        ),
        conversation_id=conversation_id,
    ):
        if event.event_type in (ExecutionEventType.RESPONSE, ExecutionEventType.RESPONSE_TOKEN):
            answers.extend(p.text for p in event.content or [] if p.text)
    return answers


@pytest.mark.asyncio
@respx.mock
async def test_a_server_error_keeps_the_grammar(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ReactPlannerStrategy, "transient_retry_delays", (0.0, 0.0, 0.0))
    grammar: list[bool] = []
    respx.post(_URL).mock(side_effect=_server([httpx.Response(500, text="hiccup")], grammar))
    agent, runner = _agent(), Runner()

    await _turn(runner, agent)
    await _turn(runner, agent)

    assert grammar and all(grammar)


@pytest.mark.asyncio
@respx.mock
async def test_a_prompt_too_long_is_not_sent_again_without_grammar() -> None:
    grammar: list[bool] = []
    too_long = [httpx.Response(400, json=_TOO_LONG) for _ in range(10)]
    respx.post(_URL).mock(side_effect=_server(too_long, grammar))

    await _turn(Runner(), _agent())

    assert grammar and all(grammar)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@respx.mock
async def test_a_refused_grammar_is_no_longer_sent_to_that_model(
    stream: bool, caplog: pytest.LogCaptureFixture
) -> None:
    grammar: list[bool] = []
    refused = [httpx.Response(400, json=_GRAMMAR_ERROR)]
    respx.post(_URL).mock(side_effect=_server(refused, grammar, stream))
    agent, runner = _agent(stream), Runner()

    with caplog.at_level(logging.WARNING, logger="domyn.agents"):
        first = await _turn(runner, agent)
    assert "".join(first) == "hello"
    assert grammar == [True, False]
    assert "retrying without it" in caplog.text
    assert "Grammar off for A on m" in caplog.text

    grammar.clear()
    await _turn(runner, agent)
    assert grammar == [False]

    # Another model (after `/model`, say) is sent the grammar again.
    other: list[bool] = []
    respx.post(_OTHER_URL).mock(side_effect=_server([], other, stream))
    agent.llm_provider = VLLMProvider(url=_OTHER_URL, model_name="m")
    await _turn(runner, agent)
    assert other == [True]


@pytest.mark.asyncio
@respx.mock
async def test_a_request_refused_without_grammar_too_keeps_it() -> None:
    grammar: list[bool] = []
    refused = [httpx.Response(400, json=_GRAMMAR_ERROR) for _ in range(2)]
    respx.post(_URL).mock(side_effect=_server(refused, grammar))
    agent, runner = _agent(), Runner()

    await _turn(runner, agent)
    assert grammar[:2] == [True, False]

    grammar.clear()
    await _turn(runner, agent)
    assert grammar == [True]


@pytest.mark.asyncio
@respx.mock
async def test_one_agent_refused_leaves_the_others_their_grammar() -> None:
    """A grammar holds the agent's tools: the same server may refuse one agent's and
    take another's, and the loader gives both agents one planner."""
    config = {
        "version": "1.0",
        "entrypoint": "A",
        "llm_providers": [{"name": "p", "type": "vllm", "model_name": "m", "url": _URL}],
        "planner_strategies": [{"name": "react", "type": "react"}],
        "agents": [
            {
                "name": "A",
                "description": "d",
                "instruction": "i",
                "llm_provider": "p",
                "planner_strategy": "react",
                "stream": False,
                "sub_agents": ["B"],
            },
            {
                "name": "B",
                "description": "d",
                "instruction": "i",
                "llm_provider": "p",
                "planner_strategy": "react",
                "stream": False,
            },
        ],
    }
    a = await load_application_from_config_new(config, mcp_init=False)
    b = a.sub_agents[0]
    assert a.planner is b.planner
    grammar: list[bool] = []
    respx.post(_URL).mock(side_effect=_server([httpx.Response(400, json=_GRAMMAR_ERROR)], grammar))
    runner = Runner()

    await _turn(runner, a, "ca")
    assert grammar == [True, False]
    await _turn(runner, b, "cb")
    assert grammar == [True, False, True]
