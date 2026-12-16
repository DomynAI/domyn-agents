"""OpenCode Go uses the custom transport with a session scoped to the conversation."""

import asyncio
import json
from contextlib import aclosing

import httpx
import pytest
import respx

from domyn.agents.agents import Agent
from domyn.agents.conversation_manager import SqliteConversationManager
from domyn.agents.core import BaseEvent, ExecutionEventType, Part
from domyn.agents.hooks import FunctionHook
from domyn.agents.hooks.base import HookPhase, HookType
from domyn.agents.llm import CustomLLMProvider, LLMMessage, LLMProviderFactory
from domyn.agents.llm.opencode_go import session_id
from domyn.agents.runner import Runner

ENDPOINT = "https://opencode.ai/inference/go/openai/v1/chat/completions"


def provider(**kwargs):
    return LLMProviderFactory.from_config(
        {
            "type": "opencode_go",
            "model_name": "kimi-k3",
            "api_key": "secret",
            "context_window": 200_000,
            **kwargs,
        }
    )


def reply(request):
    payload = json.loads(request.content)
    if payload.get("stream"):
        data = {"choices": [{"delta": {"content": "Done"}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n")
    return httpx.Response(
        200, json={"choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}]}
    )


def run_turn(runner, llm, conversation_id=None, *, stream=False):
    agent = Agent(
        name="Coder",
        description="Coding assistant",
        instruction="Help with code.",
        llm_provider=llm,
        stream=stream,
    )
    return runner.run(
        application_name="test",
        user_id="user",
        root=agent,
        conversation_id=conversation_id,
        user_input=BaseEvent(
            event_type=ExecutionEventType.USER_INPUT,
            author="user",
            content=[Part(text="Explain this code.")],
        ),
    )


async def turn(runner, llm, conversation_id=None, *, stream=False):
    events = [event async for event in run_turn(runner, llm, conversation_id, stream=stream)]
    assert not [event for event in events if event.event_type == ExecutionEventType.ERROR_OCCURRED]
    response_type = ExecutionEventType.RESPONSE_TOKEN if stream else ExecutionEventType.RESPONSE
    assert any(event.event_type == response_type for event in events)


@pytest.mark.asyncio
@respx.mock
async def test_custom_endpoint_receives_conversation_id_only_when_passed_directly():
    url = "https://custom.example.com/v1/chat/completions"
    seen = []

    def observe(request, run_config):
        seen.append(getattr(request, "conversation_id", None))

    hook = FunctionHook(fun=observe, trigger=HookPhase.PRE_LLM_CALL, type=HookType.LISTENER)
    llm = CustomLLMProvider(url=url, model_name="custom", context_window=200_000, hooks=[hook])
    route = respx.post(url).mock(side_effect=reply)

    await turn(Runner(), llm, "runner-conversation")
    await llm.generate([LLMMessage(role="user", content="Hi")], conversation_id="body-option")

    planned, direct = [json.loads(call.request.content) for call in route.calls]
    assert "conversation_id" not in planned
    assert direct["conversation_id"] == "body-option"
    assert seen == ["runner-conversation", None]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@respx.mock
async def test_generated_conversation_id_is_reused_after_sqlite_resume(tmp_path, stream):
    route = respx.post(ENDPOINT).mock(side_effect=reply)
    path = str(tmp_path / "conversations.db")
    store = SqliteConversationManager(path)
    llm = provider(headers={"X-OpenCode-Session": "stale", "authorization": "Bearer stale"})
    await turn(Runner(conversation_manager=store), llm, stream=stream)
    conversations = await store.get_user_conversations("test", "user")
    conversation_id = conversations[0].conversation_id
    await turn(
        Runner(conversation_manager=SqliteConversationManager(path)),
        provider(),
        conversation_id,
        stream=stream,
    )
    assert len(route.calls) == 2
    for call in route.calls:
        assert call.request.headers.get_list("x-opencode-session") == [session_id(conversation_id)]
        assert call.request.headers["Authorization"] == "Bearer secret"
        assert "conversation_id" not in json.loads(call.request.content)


@pytest.mark.asyncio
@respx.mock
async def test_concurrent_turns_share_a_provider_without_sharing_sessions():
    arrived = asyncio.Event()
    sessions = []

    async def overlapping_reply(request):
        sessions.append(request.headers["x-opencode-session"])
        if len(sessions) == 2:
            arrived.set()
        await asyncio.wait_for(arrived.wait(), 3)
        return reply(request)

    respx.post(ENDPOINT).mock(side_effect=overlapping_reply)
    llm = provider()
    await asyncio.gather(
        turn(Runner(), llm, "conversation-a"), turn(Runner(), llm, "conversation-b")
    )
    assert sorted(sessions) == sorted([session_id("conversation-a"), session_id("conversation-b")])


@pytest.mark.asyncio
@respx.mock
async def test_event_consumer_does_not_inherit_the_conversation_session():
    llm = provider()
    route = respx.post(ENDPOINT).mock(side_effect=reply)
    async with aclosing(run_turn(Runner(), llm, "runner-conversation")) as events:
        await asyncio.create_task(anext(events))
        await llm.generate([LLMMessage(role="user", content="Hi")])
        while await asyncio.create_task(anext(events, None)) is not None:
            pass
    direct, turn_request = [call.request.headers["x-opencode-session"] for call in route.calls]
    assert direct and direct != session_id("runner-conversation")
    assert turn_request == session_id("runner-conversation")


@pytest.mark.asyncio
@respx.mock
async def test_key_is_read_at_construction_and_used_for_model_discovery(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", "env-key")
    llm = LLMProviderFactory.from_config({"type": "opencode_go", "model_name": "kimi-k3"})
    route = respx.get("https://opencode.ai/inference/go/openai/v1/models").respond(
        200, json={"data": [{"id": "kimi-k3", "context_window": 200_000}]}
    )
    await llm.fetch_context_window()
    assert route.calls.last.request.headers["Authorization"] == "Bearer env-key"


def test_the_session_is_stable_and_does_not_reveal_the_conversation():
    assert session_id("conv-1") == session_id("conv-1")
    assert session_id("conv-1") != session_id("conv-2")
    assert "conv-1" not in session_id("conv-1")
    # Pin the derivation so the same conversation keeps its session across versions.
    assert session_id("conv-1") == "36524fd8-f674-8fc2-b125-06d01fee0e18"
    assert session_id(None) != session_id(None)
