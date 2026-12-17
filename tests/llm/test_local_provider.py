"""``type: local``: Domyn Edge on this machine, behind the vLLM wire format.

The configuration names the quant and the window, which ``prepare()`` asks the engine
for; the URL comes from the server the engine found or started, and no key is needed. The engine is a stand-in here (its own tests drive a
real process); what is checked is what the provider does with its answer.
"""

import httpx
import pytest
import respx
from pydantic import ValidationError

from domyn.agents.llm import LLMMessage, LLMProviderFactory, LocalProvider, VLLMProvider
from domyn.agents.llm.base import hoist_system_messages
from domyn.agents.llm.engines import ENGINE_NAME, LocalEngineError, RunningServer

URL = "http://127.0.0.1:19007/v1/chat/completions"


def _running(context: int = 65536, **changes: object) -> RunningServer:
    values: dict[str, object] = {
        "url": URL, "port": 19007, "alias": ENGINE_NAME, "context": context,
        "quant": "q8_0", "started_here": False, "pid": 1,
    }  # fmt: skip
    values.update(changes)
    return RunningServer(**values)  # type: ignore[arg-type]


class _FakeEngine:
    def __init__(self, running: RunningServer) -> None:
        self.running = running
        self.asked: dict[str, object] = {}

    def ensure_running(self, **kwargs: object) -> RunningServer:
        self.asked = kwargs
        return self.running


def _wizard_entry(context: int = 65536, quant: str = "q8_0") -> dict:
    """The provider as `domyn setup` writes it: a quant and a window, no url or key."""
    return {
        "name": "default_provider",
        "type": "local",
        "model_name": "domyn-edge",
        "quant": quant,
        "context_window": context,
        "generation_params": {"max_tokens": 16000},
        "body": {"max_tokens": 16000},
    }


def _provider(context: int = 65536) -> LocalProvider:
    return LocalProvider(quant="q8_0", context_window=context)


class TestBuildingIt:
    def test_the_configuration_the_wizard_writes_builds_one_that_costs_nothing(self) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry())

        assert isinstance(provider, LocalProvider) and isinstance(provider, VLLMProvider)
        assert provider.model_name == ENGINE_NAME
        assert provider.url == "" and provider.api_key is None
        assert (provider.quant, provider.context_window) == ("q8_0", 65536)
        assert provider.server is None and provider.vision is False

    def test_the_model_name_defaults_to_the_alias(self) -> None:
        assert _provider().model_name == ENGINE_NAME
        chosen = {"quant": "q8_0", "context_window": 16384}
        assert LocalProvider.from_config(chosen).name == ENGINE_NAME

    @pytest.mark.parametrize("missing", ["quant", "context_window"])
    def test_a_configuration_naming_no_quant_or_window_does_not_load(self, missing: str) -> None:
        entry = _wizard_entry()
        del entry[missing]
        with pytest.raises(ValidationError, match=missing):
            LLMProviderFactory.from_config(entry)
        with pytest.raises(ValidationError, match=missing):
            LocalProvider.from_config(entry)

    def test_an_unknown_quant_is_refused_naming_the_ones_there_are(self) -> None:
        with pytest.raises(ValidationError, match=r"no 'q2' quant \(it has: bf16, q8_0, q4_k_m\)"):
            LLMProviderFactory.from_config(_wizard_entry(quant="q2"))

    @pytest.mark.parametrize("context", [8192, 524288])
    def test_a_window_the_model_does_not_take_is_refused(self, context: int) -> None:
        with pytest.raises(ValidationError, match="from 16384 to 262144 tokens"):
            LLMProviderFactory.from_config(_wizard_entry(context))

    def test_it_asks_the_server_for_its_window_like_any_llama_cpp_endpoint(self) -> None:
        assert LocalProvider.reads_server_props is True

    def test_a_request_before_prepare_is_refused_with_the_reason(self) -> None:
        provider = _provider()
        message = [LLMMessage(role="user", content="hi")]

        with pytest.raises(LocalEngineError, match="prepare"):
            import asyncio

            asyncio.run(provider.generate(message))

        async def stream() -> None:
            async for _ in provider.generate_streaming(message):
                pass

        with pytest.raises(LocalEngineError, match="prepare"):
            import asyncio

            asyncio.run(stream())


class TestPreparing:
    @pytest.mark.asyncio
    async def test_the_url_comes_from_the_server_and_the_window_from_the_configuration(
        self,
    ) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry(65536))
        assert isinstance(provider, LocalProvider)

        # A shared server started with a larger context by another configuration.
        running = await provider.prepare(engine=_FakeEngine(_running(262144)))  # type: ignore[arg-type]

        assert provider.server == running
        assert provider.url == URL
        assert provider.context_window == 65536

    def test_max_tokens_is_lowered_to_its_share_of_a_small_window(self) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry(16384))

        # 16000 is more than half of a 16k window: the share the prompt keeps is not given up.
        assert provider.generation_params["max_tokens"] == 8192

    def test_a_large_window_leaves_max_tokens_as_written(self) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry(262144))

        assert provider.generation_params["max_tokens"] == 16000

    @pytest.mark.asyncio
    async def test_what_the_configuration_and_the_caller_decided_reaches_the_engine(
        self,
    ) -> None:
        provider = _provider(32768)
        engine = _FakeEngine(_running())
        notices: list[str] = []
        warnings: list[str] = []

        await provider.prepare(
            allow_download=True,
            on_notice=notices.append,
            on_warning=warnings.append,
            engine=engine,  # type: ignore[arg-type]
        )

        assert (engine.asked["quant"], engine.asked["context"]) == ("q8_0", 32768)
        assert engine.asked["allow_download"] is True
        assert engine.asked["on_notice"] == notices.append
        assert engine.asked["on_warning"] == warnings.append

    @pytest.mark.asyncio
    async def test_a_failure_is_the_engines_message_unchanged(self) -> None:
        class Refusing:
            def ensure_running(self, **_: object) -> RunningServer:
                raise LocalEngineError("Domyn Edge needs about 8.0 GiB")

        provider = _provider()

        with pytest.raises(LocalEngineError, match=r"8\.0 GiB"):
            await provider.prepare(engine=Refusing())  # type: ignore[arg-type]
        assert provider.url == ""

    @pytest.mark.asyncio
    async def test_the_engine_runs_off_the_event_loop(self) -> None:
        import threading

        seen: list[int] = []

        class Spy:
            def ensure_running(self, **_: object) -> RunningServer:
                seen.append(threading.get_ident())
                return _running()

        await _provider().prepare(engine=Spy())  # type: ignore[arg-type]

        assert seen and seen[0] != threading.get_ident()


class TestAskingTheModel:
    @pytest.mark.asyncio
    @respx.mock
    async def test_a_request_goes_to_the_server_with_no_credentials(self) -> None:
        route = respx.post(URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": "Eternal city wonder"},
                         "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                },
            )
        )  # fmt: skip
        provider = _provider()
        await provider.prepare(engine=_FakeEngine(_running()))  # type: ignore[arg-type]

        reply = await provider.generate([LLMMessage(role="user", content="hi")])

        assert reply.content == "Eternal city wonder"
        request = route.calls.last.request
        assert "authorization" not in request.headers
        assert request.headers["user-agent"].startswith("DomynAgents/")


def _msg(role: str, content: str | None = "x", **kwargs: object) -> LLMMessage:
    return LLMMessage(role=role, content=content, **kwargs)  # type: ignore[arg-type]


class TestSystemMessagesGoFirst:
    """Domyn-Edge's chat template accepts a system message only at the start ("System
    message must be at the beginning", HTTP 500). The planners add a nudge or a notice as
    a system message mid-conversation, so the provider merges them to the top: the
    strategy is not touched."""

    def test_a_system_message_in_the_middle_joins_the_one_at_the_top(self) -> None:
        sent = hoist_system_messages(
            [
                _msg("system", "Be brief."),
                _msg("user", "hi"),
                _msg("assistant", "hello"),
                _msg("system", "Your last response contained neither text nor a tool call."),
                _msg("user", "again"),
            ]
        )

        assert [m.role for m in sent] == ["system", "user", "assistant", "user"]
        assert sent[0].content == (
            "Be brief.\n\nYour last response contained neither text nor a tool call."
        )
        assert [m.content for m in sent[1:]] == ["hi", "hello", "again"]

    def test_with_none_at_the_top_the_merged_one_is_put_there(self) -> None:
        sent = hoist_system_messages([_msg("user", "hi"), _msg("system", "Note.")])
        assert [(m.role, m.content) for m in sent] == [("system", "Note."), ("user", "hi")]

    def test_several_in_a_row_become_one_in_order(self) -> None:
        sent = hoist_system_messages(
            [_msg("system", "a"), _msg("system", "b"), _msg("user", "u"), _msg("system", "c")]
        )
        assert [(m.role, m.content) for m in sent] == [("system", "a\n\nb\n\nc"), ("user", "u")]

    def test_a_conversation_that_needs_nothing_is_returned_as_it_came(self) -> None:
        plain = [_msg("system", "s"), _msg("user", "u")]
        assert hoist_system_messages(plain) is plain
        no_system = [_msg("user", "u")]
        assert hoist_system_messages(no_system) is no_system
        assert hoist_system_messages([]) == []

    def test_tool_calls_and_results_keep_their_order_and_their_fields(self) -> None:
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        messages = [
            _msg("system", "s"),
            _msg("user", "u"),
            LLMMessage.model_validate({"role": "assistant", "content": None, "tool_calls": [call]}),
            _msg("tool", "result", tool_call_id="c1", name="f"),
            _msg("system", "late notice"),
        ]

        sent = hoist_system_messages(messages)

        assert [m.role for m in sent] == ["system", "user", "assistant", "tool"]
        assert sent[2].tool_calls is not None and sent[3].tool_call_id == "c1"
        assert sent[0].content == "s\n\nlate notice"

    def test_the_callers_list_is_not_changed(self) -> None:
        messages = [_msg("user", "u"), _msg("system", "late")]
        hoist_system_messages(messages)
        assert [m.role for m in messages] == ["user", "system"]

    def test_a_system_message_that_is_not_plain_text_is_left_alone(self) -> None:
        parts = LLMMessage(role="system", content=[{"type": "text", "text": "t"}])
        messages = [_msg("user", "u"), parts]
        assert hoist_system_messages(messages) is messages

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_local_provider_sends_one_system_message_first(self) -> None:
        route = respx.post(URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
        )  # fmt: skip
        provider = _provider()
        await provider.prepare(engine=_FakeEngine(_running()))  # type: ignore[arg-type]

        await provider.generate(
            [_msg("system", "Be brief."), _msg("user", "hi"), _msg("system", "nudge")]
        )

        import json

        sent = json.loads(route.calls.last.request.content)["messages"]
        assert [m["role"] for m in sent] == ["system", "user"]
        assert sent[0]["content"] == "Be brief.\n\nnudge"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_plain_vllm_provider_still_sends_them_where_they_are(self) -> None:
        """Only the local provider adapts to Domyn-Edge's template: others are unchanged."""
        route = respx.post(URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
        )  # fmt: skip

        await VLLMProvider(model_name="m", url=URL).generate(
            [_msg("user", "hi"), _msg("system", "nudge")]
        )

        import json

        roles = [m["role"] for m in json.loads(route.calls.last.request.content)["messages"]]
        assert roles == ["user", "system"]
