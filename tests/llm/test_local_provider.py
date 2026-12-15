"""``type: local``: Domyn Edge on this machine, behind the vLLM wire format.

The provider holds no URL, key or window of its own: ``prepare()`` takes them from the
server the engine found or started. The engine is a stand-in here (its own tests drive a
real process); what is checked is what the provider does with its answer.
"""

import httpx
import pytest
import respx

from domyn.agents.llm import LLMMessage, LLMProviderFactory, LocalProvider, VLLMProvider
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


def _wizard_entry() -> dict:
    """The provider as `domyn setup` writes it: no url, key or window."""
    return {
        "name": "default_provider",
        "type": "local",
        "model_name": "domyn-edge",
        "generation_params": {"max_tokens": 16000},
        "body": {"max_tokens": 16000},
    }


class TestBuildingIt:
    def test_the_configuration_the_wizard_writes_builds_one_that_costs_nothing(self) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry())

        assert isinstance(provider, LocalProvider) and isinstance(provider, VLLMProvider)
        assert provider.model_name == ENGINE_NAME
        assert provider.url == "" and provider.api_key is None
        assert provider.context_window is None and provider.server is None
        assert provider.vision is False

    def test_the_model_name_defaults_to_the_alias(self) -> None:
        assert LocalProvider().model_name == ENGINE_NAME
        assert LocalProvider.from_config({}).name == ENGINE_NAME

    def test_it_asks_the_server_for_its_window_like_any_llama_cpp_endpoint(self) -> None:
        assert LocalProvider.reads_server_props is True

    def test_a_request_before_prepare_is_refused_with_the_reason(self) -> None:
        provider = LocalProvider()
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
    async def test_the_url_and_the_window_come_from_the_server(self) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry())
        assert isinstance(provider, LocalProvider)

        running = await provider.prepare(engine=_FakeEngine(_running(65536)))  # type: ignore[arg-type]

        assert provider.server == running
        assert provider.url == URL
        assert provider.context_window == 65536

    @pytest.mark.asyncio
    async def test_max_tokens_is_lowered_to_its_share_of_a_small_window(self) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry())
        assert isinstance(provider, LocalProvider)

        await provider.prepare(engine=_FakeEngine(_running(16384)))  # type: ignore[arg-type]

        # 16000 is more than half of a 16k window: the share the prompt keeps is not given up.
        assert provider.generation_params["max_tokens"] == 8192

    @pytest.mark.asyncio
    async def test_a_large_window_leaves_max_tokens_as_written(self) -> None:
        provider = LLMProviderFactory.from_config(_wizard_entry())
        assert isinstance(provider, LocalProvider)

        await provider.prepare(engine=_FakeEngine(_running(262144)))  # type: ignore[arg-type]

        assert provider.generation_params["max_tokens"] == 16000

    @pytest.mark.asyncio
    async def test_what_the_caller_decided_reaches_the_engine(self) -> None:
        provider = LocalProvider()
        engine = _FakeEngine(_running())
        notices: list[str] = []

        await provider.prepare(
            allow_download=True,
            on_notice=notices.append,
            engine=engine,  # type: ignore[arg-type]
        )

        assert engine.asked["allow_download"] is True
        assert engine.asked["on_notice"] == notices.append

    @pytest.mark.asyncio
    async def test_a_failure_is_the_engines_message_unchanged(self) -> None:
        class Refusing:
            def ensure_running(self, **_: object) -> RunningServer:
                raise LocalEngineError("Domyn Edge needs about 8.0 GiB")

        provider = LocalProvider()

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

        await LocalProvider().prepare(engine=Spy())  # type: ignore[arg-type]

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
        provider = LocalProvider()
        await provider.prepare(engine=_FakeEngine(_running()))  # type: ignore[arg-type]

        reply = await provider.generate([LLMMessage(role="user", content="hi")])

        assert reply.content == "Eternal city wonder"
        request = route.calls.last.request
        assert "authorization" not in request.headers
        assert request.headers["user-agent"].startswith("DomynAgents/")
