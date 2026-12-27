"""LLM provider system for domyn agents framework."""

import asyncio
import base64
import copy
import inspect
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from enum import StrEnum, auto
from typing import Any, ClassVar

import httpx
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from domyn.agents.core import TOKEN_USAGE_METADATA_KEY
from domyn.agents.core.exceptions import LLMRequestHookError
from domyn.agents.core.visibility import VisibilityScope

# `llm` may import `hooks`, never the reverse: `hooks` imports nothing of `llm`,
# while the `llm` package reaches `hooks` anyway (`anthropic` → `tools.base`).
from domyn.agents.hooks.base import HookError, HookPhase, HookResult, HookType
from domyn.agents.hooks.function_hook import FunctionHook
from domyn.agents.llm.context_window import (
    deployment_key,
    models_url,
    props_url,
    window_from_models_listing,
    window_from_server_props,
)
from domyn.agents.logger import get_logger, url_origin

DEFAULT_MAX_TOKENS_SHARE = 0.5
"""``BaseLLMProvider.max_tokens_share`` when nothing sets it: the reply's ceiling
claims at most half the window, and the prompt keeps the other half."""

MAX_TOKENS_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
"""Every spelling of the reply's ceiling, lowered by ``max_tokens_share`` whatever the
provider: OpenAI's provider takes ``max_tokens`` and renames it to
``max_output_tokens`` only when it builds the request."""

_lowered_max_tokens: set[tuple[Any, ...]] = set()
"""Deployments, windows and ceilings already logged as lowered: once each per process,
as a provider may be built for every request."""


class StructuredOutputType(StrEnum):
    JSON_SCHEMA = auto()
    LARK = auto()
    GBNF = auto()
    LLGUIDANCE = auto()


class StructuredOutput(BaseModel):
    type: StructuredOutputType
    rules: dict | str


class ToolCallFunction(BaseModel):
    """Function details within a tool call."""

    name: str = Field(..., description="Name of the function to call")
    arguments: str = Field(..., description="JSON-encoded arguments for the function")


class LLMToolCall(BaseModel):
    """A tool call request from the LLM."""

    id: str = Field(..., description="Unique identifier for this tool call")
    type: str = Field(default="function", description="Type of tool call")
    function: ToolCallFunction = Field(..., description="Function to call")


class LLMMessage(BaseModel):
    """Message structure for LLM communication."""

    role: str = Field(..., description="Role of the message sender (system, user, assistant, tool)")
    content: str | list[dict[str, Any]] | None = Field(
        default=None, description="Content of the message"
    )
    tool_calls: list[LLMToolCall] | None = Field(
        default=None, description="Tool calls made by the assistant"
    )
    tool_call_id: str | None = Field(
        default=None, description="ID of the tool call this message is a result for"
    )
    name: str | None = Field(default=None, description="Tool name for tool result messages")
    reasoning_content: str | None = Field(
        default=None,
        description=(
            "The model's own reasoning behind an assistant message, sent back to it "
            "with the message. Serialized only when asked, under the key the provider's "
            "API takes it in (`to_dict(reasoning_key=...)`, "
            "`BaseLLMProvider.reasoning_content_key`)."
        ),
    )

    source_event_id: str | None = Field(
        default=None,
        exclude=True,
        description=(
            "Event this message was rendered from, when the renderer knows it. "
            "Excluded from serialization: it is our bookkeeping, not part of the "
            "wire protocol, and a provider receiving an unknown field rejects it. "
            "Needed because a context policy that shortens the rendered history "
            "has to record *where* it cut, and a message otherwise carries no "
            "link back to the event that produced it. `None` is fine — a "
            "renderer that does not set it simply cannot be cut precisely."
        ),
    )
    part: str | None = Field(
        default=None,
        exclude=True,
        description=(
            "Which part of the turn's injected context this message is, when it is one "
            "(`memory`): what lets a measurement count it apart from the conversation it "
            "sits in. Excluded from serialization, like `source_event_id`: our "
            "bookkeeping, not part of the wire protocol. `None` on every other message."
        ),
    )
    read_back: str | None = Field(
        default=None,
        exclude=True,
        description=(
            "The call that reads this message's tool result back, set by the "
            "context manager when the agent can make it: what compaction offers "
            "in place of a result it drops. Excluded from serialization, like "
            "`source_event_id`. `None` on every other message, including the "
            "tool-role messages that carry a sub-agent's task or report: no call "
            "reads those."
        ),
    )

    def to_dict(self, *, reasoning_key: str | None = None) -> dict[str, Any]:
        """Convert message to a dictionary format suitable for LLM input.

        ``reasoning_key`` adds the message's reasoning, when it has one, under that
        key: the one the API takes it in. ``None`` leaves it out, as an API that
        does not accept it may reject it."""
        result: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            result["content"] = self.content
        if reasoning_key and self.reasoning_content:
            result[reasoning_key] = self.reasoning_content
        if self.tool_calls:
            result["tool_calls"] = [call.model_dump() for call in self.tool_calls]
        if self.tool_call_id is not None:
            result["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            result["name"] = self.name
        return result


def image_message(text: str, image: bytes, media_type: str) -> LLMMessage:
    """A user message asking ``text`` about one image.

    The one shape an image is given to a provider in: OpenAI's chat format, a
    ``data:`` URL in an ``image_url`` part, which the OpenAI-compatible
    endpoints take as it is and the others convert at their boundary
    (Anthropic to an ``image`` block, OpenAI's Responses API to ``input_image``).
    """
    encoded = base64.b64encode(image).decode("ascii")
    return LLMMessage(
        role="user",
        content=[
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}},
        ],
    )


class LLMResponse(BaseModel):
    """Response from LLM provider."""

    content: str = Field(..., description="Generated content")
    usage: dict[str, Any] = Field(default_factory=dict, description="Usage statistics")
    generated_tokens: int
    execution_time: float  # in seconds
    tool_calls: list[LLMToolCall] = Field(
        default_factory=list, description="Tool calls requested by the LLM"
    )
    reasoning_content: str | None = Field(
        default=None, description="Reasoning content (DeepSeek R1, Kimi)"
    )
    thinking_blocks: list[dict[str, Any]] | None = Field(
        default=None, description="Thinking blocks (Anthropic extended thinking)"
    )
    logprobs: dict[str, Any] | None = Field(
        default=None, description="Token log-probabilities, when requested"
    )
    finish_reason: str | None = Field(
        default=None,
        description=(
            "Why generation stopped, as the provider reported it: 'stop', "
            "'length', 'tool_calls'. Worth carrying because 'length' is the "
            "difference between a model that made a mistake and a model that "
            "was cut off mid-sentence — and those need opposite responses."
        ),
    )

    @property
    def truncated(self) -> bool:
        """Generation hit a limit rather than finishing.

        Anything built from a truncated response is incomplete by definition: a
        half-written JSON argument, a sentence that stops. Reading it as a
        malformed answer sends the caller looking for a mistake that was never
        made.
        """
        return self.finish_reason == "length"


def log_inference_request(
    logger: Any, url: str, payload: dict[str, Any], *, stream: bool = False
) -> None:
    """Log an outbound LLM API request.

    Request metadata goes to info; the full payload (messages, system prompt,
    tool schemas) only to debug so conversation content never lands in
    default-level logs.
    """
    marker = "[Inference Stream Request]" if stream else "[Inference Request]"
    messages = payload.get("messages") or payload.get("input") or []
    logger.info(
        f"{marker}: {url_origin(url)}",
        payload={
            "model": payload.get("model"),
            "messages_count": len(messages),
            "tools_count": len(payload.get("tools") or []),
            "stream": stream,
        },
    )
    logger.debug(f"{marker} full payload: {url_origin(url)}", payload=payload)


def log_inference_response(logger: Any, url: str, payload: dict[str, Any]) -> None:
    """Log an LLM API response.

    Usage metadata — the provider's own token counts included — goes to info;
    the full payload (response text, reasoning, tool-call arguments) only to
    debug so generated content never lands in default-level logs.
    """
    tool_calls = payload.get("tool_calls") or []
    logger.info(
        f"[Inference Response]: {url_origin(url)}",
        payload={
            "generated_tokens": payload.get("generated_tokens"),
            "execution_time": payload.get("execution_time"),
            "response_length": len(payload.get("response") or ""),
            "tool_call_names": [
                (tc.get("function") or {}).get("name") for tc in tool_calls if isinstance(tc, dict)
            ],
            "usage": payload.get("usage") or {},
        },
    )
    logger.debug(f"[Inference Response] full payload: {url_origin(url)}", payload=payload)


async def raise_for_status(logger: Any, response: httpx.Response, provider: str) -> None:
    """``response.raise_for_status()`` for a provider's call, with the lines every provider logs.

    A failure logs its status at error and its body at debug. The endpoint is named by its origin
    (`url_origin`), in the raised error's message too: httpx quotes the whole URL there, a
    credential can sit in it, and callers log that message and copy it into events. The error
    keeps its class, ``request`` and ``response``.
    """
    if response.is_success:
        return
    origin = url_origin(response.request.url)
    if response.is_error:
        body = (await response.aread()).decode("utf-8", "ignore")
        logger.error(f"{provider} API {response.status_code} on {origin}")
        logger.debug(f"{provider} API error body", payload={"body": body[:2000]})
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        message = str(error).replace(str(error.request.url), origin)
        raise httpx.HTTPStatusError(
            message, request=error.request, response=error.response
        ) from None


def hoist_system_messages(messages: list[LLMMessage]) -> list[LLMMessage]:
    """``messages`` with every system message merged into one at the top.

    For a provider whose chat template accepts a system message only first (Domyn-Edge's
    raises ``System message must be at the beginning``): the planners append a nudge or
    a notice as a ``system`` message in the middle of a conversation, which most servers
    take and some templates refuse. The texts are joined in the order they appeared with a
    blank line between; everything else keeps its order. Returned as it came when there is
    nothing to move (no system message, or only one and it is first), and untouched
    (whole) when a system message carries something other than text, which cannot be
    joined without losing it.
    """
    system = [m for m in messages if m.role == "system"]
    if not system or (len(system) == 1 and messages[0].role == "system"):
        return messages
    if any(not isinstance(m.content, str) for m in system):
        return messages
    merged = LLMMessage(
        role="system",
        content="\n\n".join(str(m.content) for m in system if m.content),
        source_event_id=system[0].source_event_id,
        part=system[0].part,
    )
    return [merged, *(m for m in messages if m.role != "system")]


_VLLM_ENGINE_TOO_LONG = r"decoder prompt \(length \d+\)[^.]*maximum model length"
"""vLLM's engine, for a prompt that got past the "maximum context length" check —
multimodal tokens, or exactly the window's length: "The decoder prompt (length M) …
maximum model length of N". The gateway passes it on as a plain ``BadRequestError``.
Its encoder twin is left out: the number there is the encoder's own budget
(``mm_encoder_cache_size``), not the window, and its input is not the conversation
compaction shortens."""

_CONTEXT_OVERFLOW = re.compile(
    r"maximum context length|context_length_exceeded|contextwindowexceeded"
    rf"|exceeds the context window|prompt is too long|{_VLLM_ENGINE_TOO_LONG}"
    r"|exceeds the available context size|exceed_context_size_error",
    re.IGNORECASE,
)
"""How providers word "the prompt does not fit": vLLM and OpenRouter ("maximum
context length is N tokens"), vLLM's engine (`_VLLM_ENGINE_TOO_LONG`), the LiteLLM
gateway (``ContextWindowExceededError``), OpenAI (``context_length_exceeded``,
"exceeds the context window"), Anthropic ("prompt is too long"), llama.cpp's server
("request (M tokens) exceeds the available context size (N tokens)")."""


def _rejection_body(error: BaseException) -> str | None:
    """The body of a provider's 400 or 413, or `None` when there is none to read."""
    response = getattr(error, "response", None)
    if response is None or getattr(response, "status_code", None) not in (400, 413):
        return None
    try:
        return str(response.text)
    except Exception:
        # A streamed body nobody read: there is nothing to go on.
        return None


_TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504, 529})
"""Statuses a provider answers with when the request itself was fine: a timeout, too
many requests, an overloaded or restarting backend, a gateway that lost its upstream."""


class ProviderStreamError(Exception):
    """An ``error`` object a provider sent inside a 200 response body.

    A stream can start with 200 and then send an error in place of the next chunk
    (an overloaded backend, a proxy that lost its upstream). There is no HTTP error
    to raise, so the server's ``code`` and ``message`` travel on this exception
    instead, and ``is_transient`` retries it only when ``code`` is one of the
    statuses in ``_TRANSIENT_STATUS``: a 400 or 401 in the stream is not retried.
    """

    def __init__(
        self,
        message: str,
        *,
        code: int | str | None = None,
        provider: str | None = None,
    ) -> None:
        self.message = message
        self.code = code
        self.provider = provider
        label = f"{provider} stream error" if provider else "Provider stream error"
        if code is not None and code != "":
            label = f"{label} ({code})"
        super().__init__(f"{label}: {message}")


def _is_transient_code(code: int | str | None) -> bool:
    """Whether a stream error's ``code`` is a status worth sending the request again."""
    try:
        return int(code) in _TRANSIENT_STATUS  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def is_transient(error: BaseException) -> bool:
    """Whether a provider call failed in a way the same request may not fail again.

    A stream the server or a proxy broke off midway (``RemoteProtocolError``: "peer
    closed connection without sending complete message body"), a timeout, a dropped or
    refused connection, or one of the statuses in ``_TRANSIENT_STATUS``. An error
    event inside a 200 stream (``ProviderStreamError``) is transient only when its
    code is one of those statuses. A rejection of the request itself (400, 401, 413,
    a context overflow) is not: sending it again gets the same answer.
    """
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in _TRANSIENT_STATUS
    if isinstance(error, ProviderStreamError):
        return _is_transient_code(error.code)
    return isinstance(
        error, httpx.TimeoutException | httpx.NetworkError | httpx.RemoteProtocolError
    )


def is_context_overflow(error: BaseException) -> bool:
    """Whether the provider rejected a request because the prompt did not fit.

    Read off the HTTP error every provider raises: a 400 or 413 whose body says
    so. A request for more output than the model allows is a different error,
    and no compaction can fix it.
    """
    body = _rejection_body(error)
    return body is not None and bool(_CONTEXT_OVERFLOW.search(body))


_SIZE_WORDS = re.compile(
    r"token|length|context|exceed|too long|too large|limit|size", re.IGNORECASE
)
"""Words a "too long" in any wording uses, and an invalid argument does not."""


def may_be_context_overflow(error: BaseException) -> bool:
    """Whether a rejection may be a prompt too long in words `is_context_overflow` does
    not read: a 413, or a 400 whose body speaks of size."""
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 413:
        return True
    body = _rejection_body(error)
    return body is not None and bool(_SIZE_WORDS.search(body))


_CONTEXT_LIMIT = (
    re.compile(r"maximum context length is (\d+) tokens", re.IGNORECASE),
    re.compile(r"maximum context length \((\d+)\)", re.IGNORECASE),
    re.compile(r"prompt is too long: \d+ tokens > (\d+) maximum", re.IGNORECASE),
    re.compile(rf"{_VLLM_ENGINE_TOO_LONG} of (\d+)", re.IGNORECASE),
    re.compile(r"Max Input Tokens=(\d+)", re.IGNORECASE),
    re.compile(r"exceeds the available context size \((\d+) tokens\)", re.IGNORECASE),
)
"""Where a rejection states the window: vLLM, OpenAI and the OpenAI-compatible
family ("maximum context length is N tokens", also through the LiteLLM gateway;
OpenRouter says "This endpoint's" where vLLM says "This model's"), vLLM's later
check ("Input length (M) exceeds model's maximum context length (N)": the only one a
gpt-oss prompt meets, since vLLM renders Harmony without the first), Anthropic
("prompt is too long: M tokens > N maximum"), vLLM's engine ("… maximum model length
of N"), and the LiteLLM gateway's own pre-call check ("Max Input Tokens=N", once for
each deployment of the group it ruled out)."""


def context_limit_from_error(error: BaseException) -> int | None:
    """The model's window, when a rejection as too long states it.

    The last source of a window, for one nobody declared and the provider did not
    report (`llm/context_window.py`): a gateway that drops the server's
    `max_model_len`, an endpoint with no models listing.

    The widest one the body states: LiteLLM's pre-call check lists every deployment
    of the group it ruled out, and a request that fits the widest is routed there.
    Adoption only ever lowers a window, so one read too wide is corrected by the
    next rejection; one read too narrow never is.
    """
    body = _rejection_body(error)
    if body is None or not _CONTEXT_OVERFLOW.search(body):
        return None
    for pattern in _CONTEXT_LIMIT:
        if windows := pattern.findall(body):
            return max(int(window) for window in windows)
    return None


def reported_prompt_tokens(usage: dict[str, Any] | None) -> int | None:
    """The whole prompt as the provider counted it, or `None` when it did not say.

    `prompt_tokens` (chat completions: vLLM, OpenAI, Cerebras, OpenRouter) already
    includes cached tokens, and so does `input_tokens` on OpenAI's Responses API.
    Anthropic's `input_tokens` does not: with a cache in play it is only the
    uncached tail — measured, 4 tokens of a prompt of 8,561 — and the two cache
    counts are the rest. The rule itself is `TokenUsage.from_provider`'s.

    A count of 0 is `None` here: a prompt has tokens, so 0 says nothing about its
    size, and the context-window anchor (`ContextMeter.observe`) must not be set from it.
    """
    tokens = TokenUsage.from_provider(usage)
    return (tokens.input_tokens or None) if tokens is not None else None


def _reported_count(usage: dict[str, Any], *paths: tuple[str, ...]) -> int | None:
    """The first count one of `paths` leads to in `usage`, `None` when none does.

    A path is a key, or keys into nested dicts (`prompt_tokens_details.cached_tokens`).
    Zero is a count: a provider saying "no cached tokens" said something. Anything
    that is not a non-negative `int` (a `bool`, a string, a dict) is not one.
    """
    for path in paths:
        value: Any = usage
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


_PROMPT_PART_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
"""The prompt's parts, when a provider reports no `prompt_tokens`; summed, the whole prompt.

Anthropic sends all three: its `input_tokens` is only the uncached part. OpenAI's
Responses API sends `input_tokens` alone, which already includes the cache, and keeps
its cache count under `input_tokens_details`, which this sum does not read.
"""


def _add_counts(a: int | None, b: int | None) -> int | None:
    """A sum in which a count nobody reported is absent rather than zero."""
    if a is None:
        return b
    if b is None:
        return a
    return a + b


class TokenUsage(BaseModel):
    """What one or more LLM calls cost, in one shape whatever the provider.

    Carried on `LLM_END` under `metadata["token_usage"]` (`as_metadata`). Every
    provider reports usage in its own format: chat completions (vLLM, OpenAI,
    Cerebras, OpenRouter, Domyn) as `prompt_tokens` / `completion_tokens` with
    `*_tokens_details`, OpenAI's Responses API as `input_tokens` / `output_tokens`
    with `*_tokens_details`, Anthropic as `input_tokens` — the uncached part only —
    beside its two cache counts. A field is `None` when the provider did not report
    it, never a guessed zero.
    """

    input_tokens: int | None = Field(
        default=None, description="The whole prompt, cached tokens included"
    )
    output_tokens: int | None = Field(
        default=None, description="The whole completion, reasoning tokens included"
    )
    total_tokens: int | None = Field(
        default=None, description="As the provider reported it, else input + output"
    )
    cache_read_tokens: int | None = Field(
        default=None, description="Prompt tokens read from the provider's cache"
    )
    cache_write_tokens: int | None = Field(
        default=None, description="Prompt tokens written to the provider's cache"
    )
    reasoning_tokens: int | None = Field(
        default=None, description="Completion tokens spent on reasoning"
    )
    requests: int = Field(default=1, description="LLM calls these counts add up")

    @classmethod
    def from_provider(cls, usage: dict[str, Any] | None) -> "TokenUsage | None":
        """Normalize a provider's `usage`; `None` when it reports no count at all."""
        if not isinstance(usage, dict) or not usage:
            return None
        # `prompt_tokens` (chat completions) is already the whole prompt, cache
        # included, so it comes first: a gateway fronting Claude (LiteLLM) sends it
        # beside Anthropic's cache counts, and adding those would count the cache twice.
        input_tokens = _reported_count(usage, ("prompt_tokens",))
        if input_tokens is None:
            parts = [
                count
                for key in _PROMPT_PART_KEYS
                if (count := _reported_count(usage, (key,))) is not None
            ]
            input_tokens = sum(parts) if parts else None
        output_tokens = _reported_count(usage, ("completion_tokens",), ("output_tokens",))
        total_tokens = _reported_count(usage, ("total_tokens",))
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        tokens = cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cache_read_tokens=_reported_count(
                usage,
                ("cache_read_input_tokens",),
                ("prompt_tokens_details", "cached_tokens"),
                ("input_tokens_details", "cached_tokens"),
            ),
            cache_write_tokens=_reported_count(
                usage,
                ("cache_creation_input_tokens",),
                ("prompt_tokens_details", "cache_write_tokens"),
                ("input_tokens_details", "cache_write_tokens"),
            ),
            reasoning_tokens=_reported_count(
                usage,
                ("completion_tokens_details", "reasoning_tokens"),
                ("output_tokens_details", "reasoning_tokens"),
                ("reasoning_tokens",),
            ),
        )
        counts = tokens.model_dump(exclude={"requests"}, exclude_none=True)
        return tokens if counts else None

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=_add_counts(self.input_tokens, other.input_tokens),
            output_tokens=_add_counts(self.output_tokens, other.output_tokens),
            total_tokens=_add_counts(self.total_tokens, other.total_tokens),
            cache_read_tokens=_add_counts(self.cache_read_tokens, other.cache_read_tokens),
            cache_write_tokens=_add_counts(self.cache_write_tokens, other.cache_write_tokens),
            reasoning_tokens=_add_counts(self.reasoning_tokens, other.reasoning_tokens),
            requests=self.requests + other.requests,
        )

    def as_metadata(self) -> dict[str, int]:
        """The fields the provider reported, for an event's metadata."""
        return self.model_dump(exclude_none=True)


def add_token_usage(total: TokenUsage | None, response: "LLMResponse | None") -> TokenUsage | None:
    """`total` plus what `response` reports; unchanged when it reports nothing."""
    usage = TokenUsage.from_provider(response.usage if response is not None else None)
    if usage is None:
        return total
    return usage if total is None else total + usage


def token_usage_metadata(usage: TokenUsage | None) -> dict[str, Any]:
    """`LLM_END` metadata for `usage`, empty when nothing was reported."""
    if usage is None:
        return {}
    return {TOKEN_USAGE_METADATA_KEY: usage.as_metadata()}


class LLMRequest(BaseModel):
    """The HTTP request a provider is about to send, as ``pre_llm_call`` hooks see it.

    ``headers`` and ``payload`` are what a hook may change; the other fields say which
    provider and endpoint it is for, and are restored if a hook changes them. The
    payload is in the provider's own wire format: the Responses API for ``openai``,
    the Messages API for ``anthropic``, chat completions for the others.
    """

    provider_type: str = ""
    provider_name: str | None = None
    model_name: str = ""
    url: str | None = None
    stream: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)


def takes_run_config(method: Callable[..., Any]) -> bool:
    """Whether ``method`` (a provider's ``generate`` or ``generate_streaming``) names ``run_config``.

    ``run_config`` is passed only to a method that declares it: a provider written as
    ``generate(self, messages, **kwargs)`` merges its keyword arguments into the request
    body, so it gets the call it always got. ``**kwargs`` does not count as declaring it.
    """
    try:
        parameter = inspect.signature(method).parameters.get("run_config")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )


def filter_run_config(
    provider: Any, method: Callable[..., Any], run_config: dict[str, Any] | None
) -> dict[str, Any]:
    """The keyword arguments that hand ``run_config`` to ``method``, a provider's
    ``generate`` or ``generate_streaming``: ``{"run_config": ...}`` holding what the
    provider's ``visibility`` grants, or ``{}`` when ``method`` does not name the parameter
    (``takes_run_config``).

    Not ``VisibilityScope.filter_run_config``, which this calls: that one returns the
    filtered dict, this one the arguments to splat into the call. ``None`` stays ``None``,
    so the provider's hooks can tell "no turn" from "not granted". A provider without a
    ``visibility`` of its own is treated as ``isolated``.
    """
    if not takes_run_config(method):
        return {}
    if run_config is None:
        return {"run_config": None}
    scope = getattr(provider, "visibility", None)
    if not isinstance(scope, VisibilityScope):
        scope = VisibilityScope.ISOLATED
    return {"run_config": scope.filter_run_config(run_config)}


class BaseLLMProvider(BaseModel, ABC):
    """Abstract base class for LLM providers."""

    type: str = "base"
    name: str | None = Field(default=None, description="Unique name of the LLM provider instance")
    model_name: str = Field(..., description="Name of the LLM model")

    # Subclasses should define this as a class variable with default generation params
    default_generation_params: ClassVar[dict[str, Any]] = {}
    supported_structured_outputs: list[StructuredOutputType] | None

    context_window: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Total token window of the model. `None` means not declared: the runner "
            "then asks the provider (`fetch_context_window`) and, for hosted APIs that "
            "report nothing, the models.dev catalogue (`context_window_catalog`); a "
            "rejection stating the window teaches it too. Unknown stays usable — every "
            "context-window policy is inert without it."
        ),
    )
    _assumed_window: int | None = PrivateAttr(default=None)
    """The window a host assumed for it (`assume_context_window`): assumed while
    ``context_window`` is still that."""
    _window_is_lower_bound: bool = PrivateAttr(default=False)
    """The assumed window was raised to a request the model took (`raise_assumed_window`):
    the real one is at least that."""

    max_reply_keys: ClassVar[tuple[str, ...]] = ("max_tokens", "max_completion_tokens")
    """The request keys that carry the reply's ceiling (``max_reply_tokens``): the
    chat-completions spellings, ``max_completion_tokens`` being OpenAI's newer one. A
    provider whose API names it otherwise declares its own."""

    reasoning_content_key: ClassVar[str | None] = None
    """The key under which this provider's API takes the model's reasoning back on
    an assistant message, or ``None`` when it does not take it. With a key, and
    ``send_reasoning`` on, the context manager puts the model's whole reasoning on
    the assistant messages of every turn, and the provider sends it
    under that key (`LLMMessage.to_dict(reasoning_key=...)`); otherwise those
    messages carry only their calls, whose `reasoning` argument holds the short
    thought."""

    send_reasoning: bool = Field(
        default=True,
        description=(
            "Send the model's reasoning back to it with its assistant messages, on a "
            "provider whose API takes it (`reasoning_content_key`). Off for a model "
            "that ignores it (a vLLM chat template that does not read "
            "`reasoning_content`), which then sees only the short thought in each "
            "call's `reasoning` argument."
        ),
    )

    @property
    def reasoning_key_in_use(self) -> str | None:
        """The key the reasoning is sent back under, or ``None`` when it is not
        sent: the API does not take it, or ``send_reasoning`` is off."""
        return self.reasoning_content_key if self.send_reasoning else None

    reads_server_props: ClassVar[bool] = False
    """Whether a window the ``/models`` listing does not state is asked of the server's
    ``/props`` (llama.cpp's). Only for endpoints someone runs themselves: a hosted API
    has no such route, and asking would send it a request for nothing."""

    context_window_catalog: ClassVar[str | None] = None
    """The models.dev provider whose catalogue knows this provider's windows by model
    id. Only for hosted APIs: on a self-hosted endpoint the window is how the server was
    started, and the name of the weights says nothing about it."""

    vision: bool = Field(
        default=False,
        description=(
            "Whether the model reads images. Off unless declared: nothing asks the "
            "model at run time. `domyn setup` finds it out by sending the provider a "
            "small image and writes the answer here. An agent whose provider has it "
            "gets `read_image` with the `files` bundle (`tools/builtin/images.py`)."
        ),
    )

    max_sensitivity: str | None = Field(
        default=None,
        description=(
            "Highest data-sensitivity level this provider may be sent: "
            "`public`, `internal`, `confidential` or `regulated`. `None` — the "
            "default — means no ceiling and no check, so an existing config is "
            "unaffected. Declaring one opts this provider into the sensitivity "
            "gate (`decisions/sensitivity.py`), which refuses a turn rated "
            "above it. It is a deployment's data boundary expressed as "
            "configuration rather than as discipline."
        ),
    )

    hooks: list[FunctionHook] = Field(
        default_factory=list,
        exclude=True,
        description=(
            "`pre_llm_call` hooks run right before every request this provider sends: "
            "an updater may change its headers and payload (`LLMRequest`)."
        ),
    )

    visibility: VisibilityScope = Field(
        default=VisibilityScope.ISOLATED,
        description=(
            "How much of the turn's `run_config` (PII, credentials) this provider and its "
            "`pre_llm_call` hooks receive: `isolated` and `scoped` none (`{}`), `trusted` "
            "and `global` all of it. The default is `isolated`, as for MCP tools and "
            "delegates; a subclass cannot change it, only the configuration can grant more."
        ),
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Refuse a subclass whose ``visibility`` defaults to more than ``isolated``.

        A provider class written outside the package would otherwise get the turn's
        whole ``run_config`` without its configuration saying so. Granting it stays
        possible, explicitly: ``visibility:`` in YAML, ``@llm_provider(visibility=...)``
        or the constructor argument. Not a sandbox: provider code runs in-process.
        """
        super().__pydantic_init_subclass__(**kwargs)
        default = cls.model_fields["visibility"].default
        if default != VisibilityScope.ISOLATED:
            raise TypeError(
                f"{cls.__name__} sets `visibility` to {default!r} by default: a provider "
                "gets run_config only when its configuration grants it (`visibility:` in "
                "YAML, or the constructor argument)"
            )

    @field_validator("hooks")
    @classmethod
    def _only_llm_call_hooks(cls, hooks: list[FunctionHook]) -> list[FunctionHook]:
        for hook in hooks:
            if hook.trigger != HookPhase.PRE_LLM_CALL:
                raise ValueError(
                    f"Hook {hook.name!r} has trigger {hook.trigger.value!r}: "
                    f"an LLM provider takes only `{HookPhase.PRE_LLM_CALL.value}` hooks"
                )
        return hooks

    async def _apply_request_hooks(
        self, request: LLMRequest, run_config: dict[str, Any] | None = None
    ) -> LLMRequest:
        """Run this provider's ``pre_llm_call`` hooks on ``request`` and return the one to send.

        Updaters run one after the other, each given the previous one's request;
        listeners then run together on the result. Only ``headers`` and ``payload``
        are taken from what an updater returns. A failed hook with ``break_on_error``
        raises ``LLMRequestHookError`` and nothing is sent; without it the failure is
        logged and the request goes on as it was.
        """
        if not self.hooks:
            return request

        logger = get_logger()

        def config() -> dict[str, Any] | None:
            # What `visibility` grants: `{}` unless trusted. `None` outside a turn,
            # so a hook can tell "no turn" from "not granted". The callers already
            # filtered it (`filter_run_config`); filtering again covers a direct
            # `generate(run_config=...)`. A fresh copy of the top-level dict per hook:
            # one hook cannot add or replace keys for the next one or the turn, but a
            # nested value is shared.
            if run_config is None:
                return None
            return self.visibility.filter_run_config(run_config)

        def failed(result: HookResult) -> None:
            error = result.error
            code = error.error_code if error else "unknown"
            message = error.error_message if error else ""
            if result.break_execution:
                logger.error(f"pre_llm_call hook {result.name!r} failed ({code}): request not sent")
                logger.debug(f"pre_llm_call hook {result.name!r} detail: {message}")
                raise LLMRequestHookError(result.name, code, message)
            logger.warning(f"pre_llm_call hook {result.name!r} failed ({code}): ignored")
            logger.debug(f"pre_llm_call hook {result.name!r} detail: {message}")

        for hook in self.hooks:
            if hook.type != HookType.UPDATER:
                continue
            async for result in hook.run(
                request=request.model_copy(deep=True), run_config=config()
            ):
                if result.is_update:
                    continue
                if not result.success:
                    failed(result)
                elif result.new_llm_request is not None:
                    # Validated again: a hook mutating the object in place is not
                    # checked by pydantic, and a header that is not a string would
                    # only fail inside httpx.
                    # Only what the hook gave: a REST hook answering
                    # {"new_llm_request": {"headers": {...}}} keeps the payload.
                    returned = result.new_llm_request
                    given = returned.model_fields_set & {"headers", "payload"}
                    try:
                        request = LLMRequest.model_validate(
                            {
                                **request.model_dump(),
                                **{field: getattr(returned, field) for field in given},
                            }
                        )
                    except ValidationError as e:
                        failed(
                            result.model_copy(
                                update={
                                    "success": False,
                                    "break_execution": hook.break_on_error,
                                    "error": HookError.from_exception(e),
                                }
                            )
                        )

        listeners = [hook for hook in self.hooks if hook.type == HookType.LISTENER]

        async def listen(hook: FunctionHook) -> list[HookResult]:
            return [
                result
                async for result in hook.run(request=copy.deepcopy(request), run_config=config())
                if not result.is_update
            ]

        for results in await asyncio.gather(*(listen(hook) for hook in listeners)):
            for result in results:
                if not result.success:
                    failed(result)
        logger.debug(f"Applied {len(self.hooks)} pre_llm_call hook(s) for {self.model_name}")
        return request

    def _llm_request(
        self, headers: dict[str, str], payload: dict[str, Any], stream: bool
    ) -> LLMRequest:
        """The ``LLMRequest`` hooks see for a request of this provider."""
        return LLMRequest(
            provider_type=self.type,
            provider_name=self.name,
            model_name=self.model_name,
            url=getattr(self, "url", None),
            stream=stream,
            headers=headers,
            payload=payload,
        )

    @property
    def max_reply_tokens(self) -> int | None:
        """The ceiling on the reply this provider asks for, or `None` if it sets none.

        Read from what the request is built from: ``generation_params``, then ``body``,
        which is merged into the payload after it and so wins, under the provider's
        ``max_reply_keys``. Only a positive integer counts (``bool`` is an ``int``).
        Compaction reserves this much room under the window, so a request leaves the
        reply the room it asks for.
        """
        limit: int | None = None
        for source in (getattr(self, "generation_params", None), getattr(self, "body", None)):
            if not isinstance(source, dict):
                continue
            for key in self.max_reply_keys:
                value = source.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    limit = value
        return limit

    max_tokens_share: float = Field(
        default=DEFAULT_MAX_TOKENS_SHARE,
        gt=0,
        le=1,
        description=(
            "Largest share of `context_window` the reply's ceiling may claim. A "
            "`max_tokens` above it is lowered to it, so the prompt keeps the rest: a "
            "model whose longest reply is its whole window is declared with "
            "`max_tokens` equal to the window, and sent as it is every request asks for "
            "the prompt plus the whole window, which a server checking prompt plus "
            "output refuses whatever the prompt, while compaction, which reserves "
            "`max_reply_tokens`, would leave the prompt only its tenth floor."
        ),
    )

    @model_validator(mode="after")
    def _clamp_max_tokens_at_construction(self) -> "BaseLLMProvider":
        """Lower the reply's ceiling when the window is declared with the provider."""
        self._clamp_max_tokens()
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        """Lower the reply's ceiling again when the window arrives after construction:
        reported by the endpoint or the catalogue (`resolve_context_window`), assumed
        by the CLI, or stated by a rejection (`adopt_stated_window`), which every one of them
        assigns to ``context_window``."""
        super().__setattr__(name, value)
        if name == "context_window":
            self._clamp_max_tokens()

    def _clamp_max_tokens(self) -> None:
        """Lower the reply's ceiling to ``max_tokens_share`` of the window, where it is
        read: ``generation_params`` and ``body``, under every spelling (`MAX_TOKENS_KEYS`).

        Does nothing without a window. Changes this object only: a configuration file
        keeps the ``max_tokens`` written in it, and the dicts given to the constructor
        were copied by validation."""
        window = self.context_window
        if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
            return
        cap = max(1, int(window * self.max_tokens_share))
        for source in (getattr(self, "generation_params", None), getattr(self, "body", None)):
            if not isinstance(source, dict):
                continue
            for key in MAX_TOKENS_KEYS:
                value = source.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > cap:
                    source[key] = cap
                    self._log_lowered(key, value, cap)

    def _log_lowered(self, key: str, value: int, cap: int) -> None:
        marker = (deployment_key(self), self.context_window, key, value, cap)
        if marker in _lowered_max_tokens:
            return
        _lowered_max_tokens.add(marker)
        get_logger().info(
            f"`{key}` of {self.model_name} lowered from {value} to {cap}: "
            f"{self.max_tokens_share:g} of its {self.context_window}-token window "
            f"(`max_tokens_share`), so the prompt keeps the rest"
        )

    @model_validator(mode="before")
    @classmethod
    def merge_generation_params(cls, data: Any) -> Any:
        """Merge provided generation_params with default values from the class."""
        if isinstance(data, dict) and "generation_params" in data:
            # Get the default generation params from the class
            defaults = cls.default_generation_params.copy()
            # Merge with provided params (provided params take precedence)
            provided_params = data.get("generation_params")
            if provided_params is not None:
                defaults.update(provided_params)
            data["generation_params"] = defaults
        return data

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        structured_outputs: StructuredOutput | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        *,
        run_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse: ...

    @abstractmethod
    async def generate_streaming(
        self,
        messages: list[LLMMessage],
        *,
        run_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[LLMResponse, None]:
        """Asynchronously generate content from messages."""

    async def fetch_context_window(self) -> int | None:
        """The window this provider's endpoint reports for ``model_name``, or ``None``.

        By default the ``/models`` listing beside an OpenAI-style ``url``: what vLLM,
        LiteLLM proxies, OpenRouter and Cerebras serve. May raise on a failed request;
        ``resolve_context_window`` reads any failure as "not reported".
        """
        endpoint = getattr(self, "url", None)
        url = models_url(endpoint)
        if url is None:
            return None
        headers = self._context_window_headers()
        failure: Exception | None = None
        window: int | None = None
        try:
            window = await window_from_models_listing(url, headers, self.model_name)
        except Exception as exc:
            failure = exc
        if window is None and self.reads_server_props:
            # llama.cpp's server lists no window in `/models` (only the one the model was
            # trained for): the one it runs with is in `/props`.
            props = props_url(endpoint)
            if props is not None:
                try:
                    window = await window_from_server_props(props, headers)
                except Exception as exc:
                    # Best effort: most servers have no `/props` (vLLM answers 404), and
                    # that says nothing about the window. Only the listing's own
                    # failure makes the question a failed one, asked again sooner.
                    get_logger().debug(f"no /props window for {self.model_name}: {exc}")
        if window is None and failure is not None:
            raise failure
        return window

    def _context_window_headers(self) -> dict[str, str]:
        """Credentials for the ``/models`` request: the bearer key, when there is one."""
        api_key = getattr(self, "api_key", None)
        return (
            {"Authorization": f"Bearer {api_key}"} if isinstance(api_key, str) and api_key else {}
        )


def sends_reasoning_back(provider: Any) -> bool:
    """Whether ``provider`` sends the model's reasoning back to it
    (``reasoning_key_in_use``): ``False`` for anything that is not a provider."""
    return isinstance(getattr(provider, "reasoning_key_in_use", None), str)


__all__ = [
    "BaseLLMProvider",
    "LLMMessage",
    "LLMRequest",
    "LLMResponse",
    "LLMToolCall",
    "StructuredOutputType",
    "ToolCallFunction",
    "filter_run_config",
    "takes_run_config",
]
