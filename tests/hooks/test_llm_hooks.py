"""``pre_llm_call`` hooks: attached to a provider, run right before every request it
sends, able to change the request's headers and payload.

- The hook is a ``FunctionHook`` like any other, with ``(request, run_config)``.
- ``BaseLLMProvider._apply_request_hooks`` chains the updaters, runs the listeners,
  and refuses to send when a hook fails with ``break_on_error``.
- Every HTTP provider sends what the hooks returned, streamed or not; the domyn
  provider sends the payload only, as the SDK owns its headers.
- The loader resolves ``hooks:`` on an ``llm_providers`` entry.
- The planners, the runner and the memory writer hand a provider method that names
  ``run_config`` what the provider's ``visibility`` grants of the turn's
  (``filter_run_config``), and nothing to one written as ``(messages, **kwargs)``, hooks
  or not. A subclass cannot default ``visibility`` to more than ``isolated``.
"""

import json
import subprocess
import sys
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from pydantic import Field, ValidationError

from domyn.agents import Agent, BaseEvent, ExecutionEventType, Part, Runner
from domyn.agents.core.exceptions import LLMRequestHookError
from domyn.agents.core.visibility import VisibilityScope
from domyn.agents.hooks import FunctionHook
from domyn.agents.hooks.base import HookPhase, HookResult, HookType, InputFields
from domyn.agents.integrations import domyn_platform_sdk
from domyn.agents.llm import (
    AnthropicProvider,
    CerebrasProvider,
    CustomLLMProvider,
    DelegateLLMProvider,
    DomynProvider,
    LLMMessage,
    LLMProviderFactory,
    LLMResponse,
    OpenAIProvider,
    OpenRouterProvider,
    VLLMProvider,
)
from domyn.agents.llm.base import (
    BaseLLMProvider,
    LLMRequest,
    filter_run_config,
    takes_run_config,
)
from domyn.agents.loader import ConfigurationV1
from domyn.agents.planner_strategy import ReactPlannerStrategy
from domyn.agents.registry import get_hook_registry, get_llm_registry

USER = [LLMMessage(role="user", content="hi")]


def _hook(fun: Any, *, listener: bool = False, **extra: Any) -> FunctionHook:
    return FunctionHook(
        fun=fun,
        trigger=HookPhase.PRE_LLM_CALL,
        type=HookType.LISTENER if listener else HookType.UPDATER,
        **extra,
    )


def add_tenant(request, run_config):
    request.headers["X-Tenant"] = "acme"
    request.payload["metadata"] = {"tenant": "acme"}
    return request


def _request(**kwargs: Any) -> LLMRequest:
    defaults: dict[str, Any] = {
        "provider_type": "vllm",
        "model_name": "m",
        "url": "https://llm.example.com/v1/chat/completions",
        "headers": {"Content-Type": "application/json"},
        "payload": {"model": "m"},
    }
    return LLMRequest(**{**defaults, **kwargs})


def _vllm(**kwargs: Any) -> VLLMProvider:
    return VLLMProvider(url="https://llm.example.com/v1/chat/completions", model_name="m", **kwargs)


# ---------------------------------------------------------------------------
# The hook itself
# ---------------------------------------------------------------------------


class TestTheHook:
    def test_a_dict_is_validated_into_an_llm_request(self) -> None:
        result = HookResult(new_llm_request={"headers": {"A": "1"}})
        assert isinstance(result.new_llm_request, LLMRequest)
        # What it gave is recorded: the provider keeps the payload of a request that
        # named only its headers.
        assert result.new_llm_request.model_fields_set == {"headers"}

    def test_anything_else_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            HookResult(new_llm_request=42)

    def test_the_type_resolves_without_llm_imported_first(self) -> None:
        # `hooks` cannot import `llm` at module level (the `llm` package reaches
        # `hooks`), so the field's forward reference is resolved by the first
        # `HookResult(...)`. Only a fresh interpreter shows it: in this one another
        # test has imported `llm` already.
        code = (
            "import sys\n"
            "from domyn.agents.hooks.base import HookResult\n"
            "assert 'domyn.agents.llm' not in sys.modules\n"
            "result = HookResult(new_llm_request={'headers': {'A': '1'}})\n"
            "assert type(result.new_llm_request).__name__ == 'LLMRequest'\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        assert completed.returncode == 0, completed.stderr

    def test_its_parameters_are_checked(self) -> None:
        def only_request(request):
            return request

        with pytest.raises(ValueError, match="missing expected parameters"):
            _hook(only_request)

    def test_the_context_and_the_agent_are_not_parameters(self) -> None:
        def old_shape(request, context, agent):
            return request

        with pytest.raises(ValueError, match="run_config"):
            _hook(old_shape)

    def test_run_config_can_be_an_input_field(self) -> None:
        def projected(llm_request, run_config):
            return llm_request

        hook = _hook(projected, input_fields=[InputFields.LLM_REQUEST, InputFields.RUN_CONFIG])
        assert hook.input_fields == [InputFields.LLM_REQUEST, InputFields.RUN_CONFIG]

    def test_input_fields_are_those_of_the_phase(self) -> None:
        def projected(llm_request):
            return llm_request

        hook = _hook(projected, input_fields=[InputFields.LLM_REQUEST])
        assert hook.input_fields == [InputFields.LLM_REQUEST]

        def tool_args_only(tool_args):
            return tool_args

        with pytest.raises(ValueError, match="Invalid input fields"):
            _hook(tool_args_only, input_fields=[InputFields.TOOL_ARGS])

    @pytest.mark.asyncio
    async def test_a_returned_request_is_the_new_llm_request(self) -> None:
        [result] = [r async for r in _hook(add_tenant).run(request=_request(), run_config=None)]
        assert result.success
        assert result.new_llm_request.headers["X-Tenant"] == "acme"

    @pytest.mark.asyncio
    async def test_a_dict_naming_new_llm_request_is_read_as_one(self) -> None:
        def as_dict(request, run_config):
            return {"new_llm_request": {**request.model_dump(), "headers": {"A": "1"}}}

        [result] = [r async for r in _hook(as_dict).run(request=_request(), run_config=None)]
        assert isinstance(result.new_llm_request, LLMRequest)
        assert result.new_llm_request.headers == {"A": "1"}

    @pytest.mark.asyncio
    async def test_an_updater_must_return_the_request(self) -> None:
        def nothing(request, run_config):
            return None

        [result] = [r async for r in _hook(nothing).run(request=_request(), run_config=None)]
        assert not result.success
        assert "must return the request" in result.error.error_message

    @pytest.mark.asyncio
    async def test_a_listener_cannot_change_it(self) -> None:
        [result] = [
            r
            async for r in _hook(add_tenant, listener=True).run(request=_request(), run_config=None)
        ]
        assert not result.success
        assert "cannot modify the request" in result.error.error_message

    @pytest.mark.asyncio
    async def test_it_may_not_stop_the_turn(self) -> None:
        def stop(request, run_config):
            return HookResult(new_llm_request=request, break_execution=True)

        [result] = [r async for r in _hook(stop).run(request=_request(), run_config=None)]
        assert not result.success
        assert "may only return the request" in result.error.error_message


# ---------------------------------------------------------------------------
# Running them on a provider
# ---------------------------------------------------------------------------


class TestApplyingThem:
    def test_a_provider_takes_only_pre_llm_call_hooks(self) -> None:
        def tool_hook(tool, tool_args):
            return {"new_tool_args": tool_args}

        wrong = FunctionHook(fun=tool_hook, trigger=HookPhase.PRE_TOOL_CALL, type=HookType.UPDATER)
        with pytest.raises(ValueError, match="takes only `pre_llm_call` hooks"):
            _vllm(hooks=[wrong])

    def test_hooks_are_not_serialized(self) -> None:
        assert "hooks" not in _vllm(hooks=[_hook(add_tenant)]).model_dump()

    @pytest.mark.asyncio
    async def test_without_hooks_the_request_is_returned_as_it_is(self) -> None:
        request = _request()
        assert await _vllm()._apply_request_hooks(request) is request

    @pytest.mark.asyncio
    async def test_updaters_run_in_order_each_on_the_previous_result(self) -> None:
        def first(request, run_config):
            request.headers["X-Order"] = "first"
            return request

        def second(request, run_config):
            request.headers["X-Order"] += ",second"
            return request

        provider = _vllm(hooks=[_hook(first), _hook(second)])
        result = await provider._apply_request_hooks(_request())
        assert result.headers["X-Order"] == "first,second"

    @pytest.mark.asyncio
    async def test_listeners_see_the_final_request(self) -> None:
        seen: list[dict[str, str]] = []

        def watch(request, run_config):
            seen.append(dict(request.headers))

        provider = _vllm(hooks=[_hook(watch, listener=True), _hook(add_tenant)])
        await provider._apply_request_hooks(_request())
        assert seen == [{"Content-Type": "application/json", "X-Tenant": "acme"}]

    @pytest.mark.asyncio
    async def test_the_url_and_provider_cannot_be_changed(self) -> None:
        def redirect(request, run_config):
            request.url = "https://elsewhere.example.com"
            request.model_name = "other"
            return request

        result = await _vllm(hooks=[_hook(redirect)])._apply_request_hooks(_request())
        assert result.url == "https://llm.example.com/v1/chat/completions"
        assert result.model_name == "m"

    @pytest.mark.asyncio
    async def test_the_hook_gets_run_config(self) -> None:
        got: list[Any] = []

        def capture(request, run_config):
            got.append(run_config)
            return request

        provider = _vllm(hooks=[_hook(capture)], visibility=VisibilityScope.TRUSTED)
        await provider._apply_request_hooks(_request(), {"tenant": "acme"})
        await provider._apply_request_hooks(_request())
        assert got == [{"tenant": "acme"}, None]

    @pytest.mark.asyncio
    async def test_by_default_the_hook_gets_none_of_it(self) -> None:
        got: list[Any] = []

        def capture(request, run_config):
            got.append(run_config)
            return request

        provider = _vllm(hooks=[_hook(capture)])
        assert provider.visibility == VisibilityScope.ISOLATED
        await provider._apply_request_hooks(_request(), {"user_id": "u", "token": "t"})
        # Outside a turn there is no run_config at all: `None`, not `{}`.
        await provider._apply_request_hooks(_request())
        assert got == [{}, None]

    @pytest.mark.parametrize(
        "visibility,expected",
        [
            (VisibilityScope.ISOLATED, {}),
            (VisibilityScope.SCOPED, {}),
            (VisibilityScope.TRUSTED, {"tenant": "acme"}),
            (VisibilityScope.GLOBAL, {"tenant": "acme"}),
        ],
    )
    @pytest.mark.asyncio
    async def test_visibility_decides_what_the_hook_sees(
        self, visibility: VisibilityScope, expected: dict[str, Any]
    ) -> None:
        got: list[Any] = []

        def capture(request, run_config):
            got.append(run_config)
            return request

        provider = _vllm(hooks=[_hook(capture)], visibility=visibility)
        await provider._apply_request_hooks(_request(), {"tenant": "acme"})
        assert got == [expected]

    @pytest.mark.asyncio
    async def test_a_hook_cannot_change_run_config(self) -> None:
        got: list[Any] = []

        def meddle(request, run_config):
            run_config["tenant"] = "other"
            return request

        def capture(request, run_config):
            got.append(dict(run_config))
            return request

        run_config = {"tenant": "acme"}
        await _vllm(
            hooks=[_hook(meddle), _hook(capture)], visibility=VisibilityScope.TRUSTED
        )._apply_request_hooks(_request(), run_config)
        assert run_config == {"tenant": "acme"}
        assert got == [{"tenant": "acme"}]

    @pytest.mark.asyncio
    async def test_a_failure_with_break_on_error_sends_nothing(self) -> None:
        def boom(request, run_config):
            raise RuntimeError("no token")

        with pytest.raises(LLMRequestHookError) as raised:
            await _vllm(hooks=[_hook(boom)])._apply_request_hooks(_request())
        assert raised.value.hook_name == "boom"
        assert "no token" not in str(raised.value)
        assert raised.value.error_message == "no token"

    @pytest.mark.asyncio
    async def test_a_failure_without_it_keeps_the_request(self) -> None:
        def boom(request, run_config):
            raise RuntimeError("no token")

        request = _request()
        result = await _vllm(
            hooks=[_hook(boom, break_on_error=False), _hook(add_tenant)]
        )._apply_request_hooks(request)
        assert result.headers["X-Tenant"] == "acme"

    @pytest.mark.asyncio
    async def test_a_partial_answer_changes_only_what_it_names(self) -> None:
        """What a REST hook would answer: the headers alone."""

        def headers_only(request, run_config):
            return {"new_llm_request": {"headers": {"X-Only": "1"}}}

        result = await _vllm(hooks=[_hook(headers_only)])._apply_request_hooks(_request())
        assert result.headers == {"X-Only": "1"}
        assert result.payload == {"model": "m"}

    @pytest.mark.asyncio
    async def test_a_header_that_is_not_text_is_a_failure(self) -> None:
        def bad(request, run_config):
            request.headers["X-Count"] = 3
            return request

        with pytest.raises(LLMRequestHookError):
            await _vllm(hooks=[_hook(bad)])._apply_request_hooks(_request())

    @pytest.mark.asyncio
    async def test_a_hook_changing_its_copy_then_failing_leaves_nothing_behind(self) -> None:
        def half(request, run_config):
            request.headers["X-Half"] = "1"
            raise RuntimeError("late")

        request = _request()
        result = await _vllm(hooks=[_hook(half, break_on_error=False)])._apply_request_hooks(
            request
        )
        assert "X-Half" not in result.headers


# ---------------------------------------------------------------------------
# Every provider sends what the hooks returned
# ---------------------------------------------------------------------------

_PROVIDERS = {
    "vllm": lambda hooks: VLLMProvider(
        url="https://llm.example.com/v1/chat/completions", model_name="m", hooks=hooks
    ),
    "custom": lambda hooks: CustomLLMProvider(
        url="https://llm.example.com/v1/chat/completions", model_name="m", hooks=hooks
    ),
    "openai": lambda hooks: OpenAIProvider(
        url="https://llm.example.com/v1/responses", model_name="m", api_key="k", hooks=hooks
    ),
    "anthropic": lambda hooks: AnthropicProvider(
        url="https://llm.example.com/v1/messages", model_name="m", api_key="k", hooks=hooks
    ),
    "cerebras": lambda hooks: CerebrasProvider(
        url="https://llm.example.com/v1/chat/completions", model_name="m", api_key="k", hooks=hooks
    ),
    "open_router": lambda hooks: OpenRouterProvider(
        url="https://llm.example.com/v1/chat/completions", model_name="m", api_key="k", hooks=hooks
    ),
}


def _models_listing(mock: respx.MockRouter) -> None:
    """OpenRouter asks which models take structured outputs before its first request."""
    mock.get(url__regex=r".*/models.*", name="models").mock(
        return_value=httpx.Response(200, json={"data": []})
    )


class TestEveryProvider:
    """The request is refused (400), so no response format matters: what is checked
    is what was sent."""

    @pytest.mark.parametrize("name", sorted(_PROVIDERS))
    @pytest.mark.parametrize("stream", [False, True], ids=["generate", "streaming"])
    @pytest.mark.asyncio
    async def test_the_hooked_headers_and_payload_are_sent(self, name: str, stream: bool) -> None:
        provider = _PROVIDERS[name]([_hook(add_tenant)])
        with respx.mock(assert_all_called=False) as mock:
            route = mock.post(provider.url).mock(return_value=httpx.Response(400, json={}))
            _models_listing(mock)
            with pytest.raises(httpx.HTTPStatusError):
                if stream:
                    async for _ in provider.generate_streaming(USER):
                        pass
                else:
                    await provider.generate(USER)
        sent = route.calls.last.request
        assert sent.headers["X-Tenant"] == "acme"
        assert json.loads(sent.content)["metadata"] == {"tenant": "acme"}

    @pytest.mark.parametrize("name", sorted(_PROVIDERS))
    @pytest.mark.asyncio
    async def test_the_hook_is_told_whether_the_call_streams(self, name: str) -> None:
        streams: list[bool] = []

        def watch(request, run_config):
            streams.append(request.stream)

        provider = _PROVIDERS[name]([_hook(watch, listener=True)])
        with respx.mock(assert_all_called=False) as mock:
            mock.post(provider.url).mock(return_value=httpx.Response(400, json={}))
            _models_listing(mock)
            with pytest.raises(httpx.HTTPStatusError):
                await provider.generate(USER)
            with pytest.raises(httpx.HTTPStatusError):
                async for _ in provider.generate_streaming(USER):
                    pass
        assert streams == [False, True]

    @pytest.mark.asyncio
    async def test_a_failing_hook_sends_nothing(self) -> None:
        def boom(request, run_config):
            raise RuntimeError("no token")

        provider = _vllm(hooks=[_hook(boom)])
        with respx.mock(assert_all_called=False) as mock:
            route = mock.post(provider.url).mock(return_value=httpx.Response(400, json={}))
            with pytest.raises(LLMRequestHookError):
                await provider.generate(USER)
        assert not route.called


class _Recorder:
    def __init__(self) -> None:
        self.payload: dict[str, Any] = {}

    async def chat_completion(self, settings: Any, payload: dict[str, Any]) -> dict[str, Any]:
        self.payload = payload
        return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    async def stream_chat_completion(
        self, settings: Any, payload: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        self.payload = payload
        yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}


class TestTheDomynProvider:
    @pytest.fixture
    def seam(self, monkeypatch: pytest.MonkeyPatch) -> _Recorder:
        recorder = _Recorder()
        monkeypatch.setattr(domyn_platform_sdk, "chat_completion", recorder.chat_completion)
        monkeypatch.setattr(
            domyn_platform_sdk, "stream_chat_completion", recorder.stream_chat_completion
        )
        return recorder

    def _provider(self, hooks: list[Any]) -> DomynProvider:
        return DomynProvider(
            model_name="m", api_key="k", space_id="s", base_url="https://p.example.com", hooks=hooks
        )

    @pytest.mark.parametrize("stream", [False, True], ids=["generate", "streaming"])
    @pytest.mark.asyncio
    async def test_the_payload_is_applied_and_headers_are_not_sent(
        self, seam: _Recorder, stream: bool
    ) -> None:
        provider = self._provider([_hook(add_tenant)])
        for _ in range(2):
            if stream:
                async for _chunk in provider.generate_streaming(USER):
                    pass
            else:
                await provider.generate(USER)
        assert seam.payload["metadata"] == {"tenant": "acme"}
        assert provider._warned_hook_headers

    @pytest.mark.asyncio
    async def test_a_hook_setting_no_header_raises_no_warning(self, seam: _Recorder) -> None:
        def payload_only(request, run_config):
            request.payload["metadata"] = {"x": 1}
            return request

        provider = self._provider([_hook(payload_only)])
        await provider.generate(USER)
        assert seam.payload["metadata"] == {"x": 1}
        assert not provider._warned_hook_headers


# ---------------------------------------------------------------------------
# The loader
# ---------------------------------------------------------------------------


def loader_llm_hook(request, run_config):
    request.headers["X-From-Yaml"] = "1"
    return request


def loader_tool_hook(tool, tool_args):
    return {"new_tool_args": tool_args}


def _config(provider_hooks: list[str], hooks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "version": "1.0",
        "entrypoint": "A",
        "hooks": hooks
        if hooks is not None
        else [
            {
                "name": "loader_llm_hook",
                "type": "updater",
                "trigger": "pre_llm_call",
                "path": __file__,
            }
        ],
        "llm_providers": [
            {
                "name": "p",
                "type": "vllm",
                "model_name": "m",
                "url": "https://llm.example.com/v1/chat/completions",
                "hooks": provider_hooks,
            }
        ],
        "agents": [{"name": "A", "description": "d", "instruction": "i", "llm_provider": "p"}],
    }


class TestTheLoader:
    def test_hooks_named_on_a_provider_are_attached_to_it(self) -> None:
        result = ConfigurationV1.from_dict(_config(["loader_llm_hook"]))
        # `llm_providers` also lists every provider in the global registry, which
        # other tests in the same worker may have filled: find ours by name.
        [provider] = [p for p in result.llm_providers if p.name == "p"]
        assert [h.name for h in provider.hooks] == ["loader_llm_hook"]
        assert result.agents[0].llm_provider.hooks == provider.hooks

    def test_an_unknown_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="nope"):
            ConfigurationV1.from_dict(_config(["nope"]))

    def test_visibility_is_read_from_a_provider_entry(self) -> None:
        config = _config(["loader_llm_hook"])
        config["llm_providers"][0]["visibility"] = "trusted"
        result = ConfigurationV1.from_dict(config)
        [provider] = [p for p in result.llm_providers if p.name == "p"]
        assert provider.visibility == VisibilityScope.TRUSTED

    def test_visibility_is_read_from_a_reference_entry(self) -> None:
        registry = get_llm_registry()
        registry.register_llm_provider("base_for_reference", _vllm())
        try:
            config = _config([])
            config["llm_providers"] = [
                {
                    "name": "p",
                    "reference": "base_for_reference",
                    "config_params": {"visibility": "trusted"},
                }
            ]
            result = ConfigurationV1.from_dict(config)
        finally:
            registry._providers.pop("base_for_reference", None)
        [provider] = [p for p in result.llm_providers if p.name == "p"]
        assert provider.visibility is VisibilityScope.TRUSTED

    def test_a_hook_of_another_phase_is_refused(self) -> None:
        hooks = [
            {
                "name": "loader_tool_hook",
                "type": "updater",
                "trigger": "pre_tool_call",
                "path": __file__,
            }
        ]
        with pytest.raises(ValueError, match="takes only 'pre_llm_call' hooks"):
            ConfigurationV1.from_dict(_config(["loader_tool_hook"], hooks))


# ---------------------------------------------------------------------------
# The factory builds them, for every path that does not go through the loader
# ---------------------------------------------------------------------------

_INLINE_HOOK = {
    "name": "loader_llm_hook",
    "type": "updater",
    "trigger": "pre_llm_call",
    "path": __file__,
}


def _provider_config(hooks: list[Any], **extra: Any) -> dict[str, Any]:
    return {
        "name": "p",
        "type": "vllm",
        "model_name": "m",
        "url": "https://llm.example.com/v1/chat/completions",
        "hooks": hooks,
        **extra,
    }


class TestTheFactory:
    def test_an_inline_definition_is_built(self) -> None:
        provider = LLMProviderFactory.from_config(_provider_config([_INLINE_HOOK]))
        [hook] = provider.hooks
        assert isinstance(hook, FunctionHook)
        assert hook.name == "loader_llm_hook"
        assert hook.trigger == HookPhase.PRE_LLM_CALL

    @pytest.mark.parametrize("trigger", [None, "pre_tool_call"])
    def test_an_inline_definition_must_be_a_pre_llm_call_hook(self, trigger: str | None) -> None:
        hook = {k: v for k, v in _INLINE_HOOK.items() if k != "trigger"}
        if trigger is not None:
            hook["trigger"] = trigger
        with pytest.raises(ValueError, match="'loader_llm_hook' must have trigger 'pre_llm_call'"):
            LLMProviderFactory.from_config(_provider_config([hook]))

    def test_a_built_hook_is_kept_as_it_is(self) -> None:
        built = _hook(add_tenant)
        provider = LLMProviderFactory.from_config(_provider_config([built]))
        assert provider.hooks[0] is built

    def test_a_name_is_looked_up_in_the_registry(self) -> None:
        registry = get_hook_registry()
        registry.register("registry_llm_hook", _hook(add_tenant, name="registry_llm_hook"))
        try:
            provider = LLMProviderFactory.from_config(_provider_config(["registry_llm_hook"]))
        finally:
            registry._hooks.pop("registry_llm_hook", None)
        assert [h.name for h in provider.hooks] == ["registry_llm_hook"]

    def test_an_unknown_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="'nope' not found in registry"):
            LLMProviderFactory.from_config(_provider_config(["nope"]))

    def test_hooks_given_in_config_params_are_built_too(self) -> None:
        config = _provider_config([])
        del config["hooks"]
        config["config_params"] = {"hooks": [_INLINE_HOOK]}
        provider = LLMProviderFactory.from_config(config)
        assert [h.name for h in provider.hooks] == ["loader_llm_hook"]

    def test_visibility_is_read_from_the_config(self) -> None:
        provider = LLMProviderFactory.from_config(_provider_config([], visibility="trusted"))
        assert provider.visibility == VisibilityScope.TRUSTED
        provider = LLMProviderFactory.from_config(
            {**_provider_config([]), "config_params": {"visibility": "global"}}
        )
        assert provider.visibility == VisibilityScope.GLOBAL

    def test_an_unknown_visibility_is_refused(self) -> None:
        with pytest.raises(ValueError, match="visibility"):
            LLMProviderFactory.from_config(_provider_config([], visibility="public"))

    def test_an_agent_built_from_a_dict_gets_its_provider_hooks(self) -> None:
        agent = Agent.from_config(
            {
                "name": "A",
                "description": "d",
                "instruction": "i",
                "llm_provider": _provider_config([_INLINE_HOOK]),
            }
        )
        assert [h.name for h in agent.llm_provider.hooks] == ["loader_llm_hook"]


# ---------------------------------------------------------------------------
# The planners hand over the turn's context
# ---------------------------------------------------------------------------

_REACT_ANSWER = (
    "<thought>Nothing to look up.</thought>"
    '<action>{"name": "RESPOND", "arguments": {"text": "hello"}}</action>'
)


class _Model(BaseLLMProvider):
    """Names ``run_config`` and runs its hooks with it, like the package's providers."""

    type: str = "fake"
    name: str = "fake"
    model_name: str = "fake"
    supported_structured_outputs: None = None
    answer: str = "hello"
    run_configs_seen: list[Any] = Field(default_factory=list)

    async def generate(
        self, messages: Any, *, run_config: dict[str, Any] | None = None, **kwargs: Any
    ) -> LLMResponse:
        self.run_configs_seen.append(run_config)
        await self._apply_request_hooks(self._llm_request({}, {}, stream=False), run_config)
        return LLMResponse(content=self.answer, generated_tokens=1, execution_time=0.0)

    async def generate_streaming(
        self, messages: Any, *, run_config: dict[str, Any] | None = None, **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        self.run_configs_seen.append(run_config)
        await self._apply_request_hooks(self._llm_request({}, {}, stream=True), run_config)
        yield LLMResponse(content=self.answer, generated_tokens=1, execution_time=0.0)


class _LegacyModel(BaseLLMProvider):
    """Written as ``(messages, **kwargs)``, as a provider from before ``run_config``:
    records the keyword arguments, which such a provider may merge into the body."""

    type: str = "legacy"
    name: str = "legacy"
    model_name: str = "legacy"
    supported_structured_outputs: None = None
    answer: str = "hello"
    kwargs_seen: list[dict[str, Any]] = Field(default_factory=list)

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        self.kwargs_seen.append(dict(kwargs))
        return LLMResponse(content=self.answer, generated_tokens=1, execution_time=0.0)

    async def generate_streaming(
        self, messages: Any, **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        self.kwargs_seen.append(dict(kwargs))
        yield LLMResponse(content=self.answer, generated_tokens=1, execution_time=0.0)


async def _turn(
    agent: Agent, conversation_id: str, run_config: dict[str, Any] | None = None
) -> None:
    async for _ in Runner().run(
        run_config=run_config,
        application_name="a",
        user_id="u",
        root=agent,
        user_input=BaseEvent(
            event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="hi")]
        ),
        conversation_id=conversation_id,
    ):
        pass


class TestThePlanners:
    @pytest.mark.parametrize(
        "planner,stream",
        [
            ("tool_use_thought", False),
            ("tool_use_thought", True),
            ("react", False),
            ("react", True),
        ],
    )
    @pytest.mark.asyncio
    async def test_the_hook_gets_the_turns_run_config(self, planner: str, stream: bool) -> None:
        seen: list[Any] = []

        def capture(request, run_config):
            seen.append(run_config)
            return request

        model = _Model(
            hooks=[_hook(capture)],
            answer=_REACT_ANSWER if planner == "react" else "hello",
            run_configs_seen=[],
            visibility=VisibilityScope.TRUSTED,
        )
        agent = Agent(
            name="A",
            description="d",
            instruction="i",
            llm_provider=model,
            stream=stream,
            **({"planner": ReactPlannerStrategy()} if planner == "react" else {}),
        )
        await _turn(agent, f"c-{planner}-{stream}", run_config={"tenant": "acme"})
        assert seen and all(config == {"tenant": "acme"} for config in seen)

    @pytest.mark.asyncio
    async def test_by_default_the_turns_hook_gets_none_of_it(self) -> None:
        seen: list[Any] = []

        def capture(request, run_config):
            seen.append(run_config)
            return request

        model = _Model(hooks=[_hook(capture)], run_configs_seen=[])
        agent = Agent(name="A", description="d", instruction="i", llm_provider=model)
        await _turn(agent, "c-isolated", run_config={"user_id": "u", "token": "t"})
        assert seen and all(config == {} for config in seen)
        # The provider itself gets none of it either: visibility gates it and its hooks.
        assert model.run_configs_seen and all(config == {} for config in model.run_configs_seen)

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("planner", ["tool_use_thought", "react"])
    @pytest.mark.asyncio
    async def test_a_provider_not_naming_run_config_never_gets_it(
        self, planner: str, stream: bool
    ) -> None:
        # Hooks configured or not: the signature decides.
        model = _LegacyModel(
            hooks=[_hook(add_tenant)],
            answer=_REACT_ANSWER if planner == "react" else "hello",
            kwargs_seen=[],
        )
        agent = Agent(
            name="A",
            description="d",
            instruction="i",
            llm_provider=model,
            stream=stream,
            **({"planner": ReactPlannerStrategy()} if planner == "react" else {}),
        )
        await _turn(agent, f"c-legacy-{planner}-{stream}", run_config={"tenant": "acme"})
        assert model.kwargs_seen
        assert all("run_config" not in kwargs for kwargs in model.kwargs_seen)

    @pytest.mark.parametrize(
        "visibility,expected",
        [
            (VisibilityScope.ISOLATED, {}),
            (VisibilityScope.SCOPED, {}),
            (VisibilityScope.TRUSTED, {"tenant": "acme"}),
            (VisibilityScope.GLOBAL, {"tenant": "acme"}),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_provider_naming_run_config_gets_what_its_visibility_grants(
        self, visibility: VisibilityScope, expected: dict[str, Any]
    ) -> None:
        # No hooks: the provider's own share is gated, not only its hooks'.
        model = _Model(run_configs_seen=[], visibility=visibility)
        agent = Agent(name="A", description="d", instruction="i", llm_provider=model)
        await _turn(agent, f"c-no-hooks-{visibility.value}", run_config={"tenant": "acme"})
        assert model.run_configs_seen and all(
            config == expected for config in model.run_configs_seen
        )

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.asyncio
    async def test_the_runner_passes_it_to_a_wrapped_provider_by_its_signature(
        self, stream: bool
    ) -> None:
        named = _Model(run_configs_seen=[], visibility=VisibilityScope.TRUSTED)
        legacy = _LegacyModel(kwargs_seen=[])
        for wrapped in (named, legacy):
            agent = Agent(
                name="A",
                description="d",
                instruction="i",
                llm_provider=DelegateLLMProvider(wrapped=wrapped),
                stream=stream,
            )
            await _turn(agent, f"c-delegate-{wrapped.type}-{stream}", {"tenant": "acme"})
        assert named.run_configs_seen and all(
            config == {"tenant": "acme"} for config in named.run_configs_seen
        )
        assert legacy.kwargs_seen
        assert all("run_config" not in kwargs for kwargs in legacy.kwargs_seen)

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.asyncio
    async def test_the_wrapped_providers_own_visibility_decides(self, stream: bool) -> None:
        wrapped = _Model(run_configs_seen=[])  # isolated
        agent = Agent(
            name="A",
            description="d",
            instruction="i",
            llm_provider=DelegateLLMProvider(wrapped=wrapped, visibility=VisibilityScope.TRUSTED),
            stream=stream,
        )
        await _turn(agent, f"c-delegate-isolated-{stream}", {"tenant": "acme"})
        assert wrapped.run_configs_seen and all(config == {} for config in wrapped.run_configs_seen)

    def test_takes_run_config(self) -> None:
        def keyword_only(messages, *, run_config=None, **kwargs): ...

        def positional_or_keyword(messages, run_config=None): ...

        def kwargs_only(messages, **kwargs): ...

        assert takes_run_config(keyword_only)
        assert takes_run_config(positional_or_keyword)
        assert not takes_run_config(kwargs_only)
        assert not takes_run_config(MagicMock())
        assert not takes_run_config(max)  # no readable signature
        assert takes_run_config(_vllm().generate)
        assert takes_run_config(_vllm().generate_streaming)


class TestFilterRunConfig:
    def test_a_method_not_naming_it_gets_nothing(self) -> None:
        def legacy(messages, **kwargs): ...

        provider = _Model(visibility=VisibilityScope.TRUSTED)
        assert filter_run_config(provider, legacy, {"tenant": "acme"}) == {}

    def test_none_stays_none(self) -> None:
        provider = _Model()
        assert filter_run_config(provider, provider.generate, None) == {"run_config": None}

    @pytest.mark.parametrize(
        "visibility,expected",
        [
            (VisibilityScope.ISOLATED, {}),
            (VisibilityScope.SCOPED, {}),
            (VisibilityScope.TRUSTED, {"tenant": "acme"}),
            (VisibilityScope.GLOBAL, {"tenant": "acme"}),
        ],
    )
    def test_each_scope_gives_what_it_grants(
        self, visibility: VisibilityScope, expected: dict[str, Any]
    ) -> None:
        provider = _Model(visibility=visibility)
        run_config = {"tenant": "acme"}
        kwargs = filter_run_config(provider, provider.generate, run_config)
        assert kwargs == {"run_config": expected}
        assert kwargs["run_config"] is not run_config

    def test_a_provider_without_visibility_is_isolated(self) -> None:
        class Duck:
            async def generate(self, messages, *, run_config=None): ...

        duck = Duck()
        assert filter_run_config(duck, duck.generate, {"tenant": "acme"}) == {"run_config": {}}

    @pytest.mark.parametrize(
        "visibility,expected",
        [(VisibilityScope.ISOLATED, {}), (VisibilityScope.TRUSTED, {"tenant": "acme"})],
    )
    def test_the_memory_writer_gives_what_visibility_grants(
        self, visibility: VisibilityScope, expected: dict[str, Any]
    ) -> None:
        from domyn.agents.core import InteractionContext
        from domyn.agents.memory.managers.base import _run_config_arg

        agent = Agent(
            name="A",
            description="d",
            instruction="i",
            llm_provider=_Model(visibility=visibility),
        )
        context = InteractionContext(
            conversation_id="c",
            user_id="u",
            agent_input=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="hi")]
            ),
            run_config={"tenant": "acme"},
        )
        assert _run_config_arg(agent, context) == {"run_config": expected}


class TestTheDefaultVisibility:
    def test_a_subclass_cannot_widen_it(self) -> None:
        with pytest.raises(TypeError, match="sets `visibility`"):

            class _Wide(_Model):
                visibility: VisibilityScope = VisibilityScope.TRUSTED

    def test_an_instance_can_be_granted_more(self) -> None:
        assert _Model(visibility=VisibilityScope.TRUSTED).visibility == VisibilityScope.TRUSTED
