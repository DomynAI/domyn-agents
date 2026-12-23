---
title: LLM providers
sidebar_label: LLM providers
description: "Connect an agent to the models of a Domyn platform space, OpenAI, Anthropic, vLLM, Cerebras, OpenRouter or any OpenAI-compatible endpoint, or to a model of your own"
---

# LLM providers

An LLM provider connects an agent to a model. Every `Agent` has one (`llm_provider`), and agents in a team can each use a different one. A provider sends the conversation and the agent's tools to the model's API and returns its reply: text, tool calls, or both. Every built-in provider supports native tool calling and streaming, and talks to its API directly over HTTP, without vendor SDKs.

## Built-in providers

| `type` | Class | API | Default URL | Key variable |
|---|---|---|---|---|
| `domyn` | `DomynProvider` | The models of a Domyn platform space, through the platform | the platform's address, `url` is required | `DOMYN_API_KEY` |
| `openai` | `OpenAIProvider` | OpenAI Responses API | `https://api.openai.com/v1/responses` | `OPENAI_API_KEY` |
| `anthropic` | `AnthropicProvider` | Anthropic Messages API | `https://api.anthropic.com/v1/messages` | `ANTHROPIC_API_KEY` |
| `vllm` | `VLLMProvider` | OpenAI Chat Completions, as served by vLLM | none, `url` is required | none |
| `cerebras` | `CerebrasProvider` | Cerebras Chat Completions | `https://api.cerebras.ai/v1/chat/completions` | `CEREBRAS_API_KEY` |
| `open_router` | `OpenRouterProvider` | OpenRouter Chat Completions | `https://openrouter.ai/api/v1/chat/completions` | `OPENROUTER_API_KEY` |
| `opencode_go` | `OpenCodeGoProvider` | OpenCode Go Chat Completions | `https://opencode.ai/inference/go/openai/v1/chat/completions` | `OPENCODE_API_KEY` |
| `custom` | `CustomLLMProvider` | Any OpenAI-compatible Chat Completions endpoint | none, `url` is required | none |

The key variable is read when `api_key` is not given. For `openai` and `cerebras` it is read once, when `domyn.agents.llm` is first imported, so set it before that import, or pass `api_key` explicitly. `cerebras` refuses to start without a key; `openai` starts and sends no key.

## Declaring a provider

In Python, create the provider and pass it to the agent:

```python
import os

from domyn.agents import Agent
from domyn.agents import AnthropicProvider

llm = AnthropicProvider(
    model_name="claude-sonnet-4-5",
    api_key=os.environ["ANTHROPIC_API_KEY"],
)

agent = Agent(name="Assistant", description="...", instruction="...", llm_provider=llm)
```

The classes are importable from `domyn.agents.llm`.

In a [YAML configuration](configuration.md), providers are declared under `llm_providers` and referenced by `name` from each agent. Use `${VAR}` for keys, so they stay out of the file:

```yaml
llm_providers:
  - name: claude
    type: anthropic
    model_name: claude-sonnet-4-5
    api_key: ${ANTHROPIC_API_KEY}

  - name: local
    type: vllm
    model_name: Qwen/Qwen3-8B
    url: http://localhost:8000/v1/chat/completions
    context_window: 32768
    generation_params:
      temperature: 0.2

agents:
  - name: Assistant
    llm_provider: claude
    ...
```

A provider without a `name` is named after its `model_name`.

The [interactive CLI](../cli/configuration.md) writes its provider to `~/.domyn/config.yaml` in this same form, from the answers to `domyn setup` or `/model`.

## Options

### All providers

| Option | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | the `model_name` | Name the provider is referenced by in YAML. |
| `model_name` | `str` | required | The model, as the API names it. |
| `context_window` | `int` | none | The model's context window, in tokens. When it is not set, it is asked of the provider before each turn (the `/models` listing of vLLM, of OpenRouter or of a gateway that publishes it, or Anthropic's model API), or, for a llama.cpp server (`vllm` and `custom`), the `n_ctx` it runs with, from its `/props`; or read from a catalogue shipped with the package for `openai` and `cerebras`; answers are kept for five minutes. A request the provider rejects as too long states it too, and lowers a window set too high. [Context compaction](context-compaction.md) compacts at a threshold only when a window is known; a rejected request is compacted and retried either way, and a message over twice a declared or reported window is refused before it is sent; an assumed one refuses nothing. |
| `max_tokens_share` | `float` | `0.5` | Largest share of `context_window` the reply's ceiling may claim. A `max_tokens` (or `max_completion_tokens`, `max_output_tokens`) above it is lowered to it, so the prompt keeps the rest: when the provider is built if `context_window` is set, else as soon as the window is known. Needed for a model whose longest reply is its whole window, declared with `max_tokens` equal to it, which a server checking prompt plus reply would otherwise refuse on every request. Above 0, at most 1. |
| `vision` | `bool` | `false` | Whether the model reads images. An agent whose provider has it gets `read_image` with the `files` [tool bundle](configuration.md): the tool sends an image and a question to this provider in a request of its own and returns the answer as text, so no image is kept in the conversation. Nothing checks it at run time: `domyn setup` sets it by sending the provider a small image, and in a file written by hand it is yours to declare. |

### `openai`, `anthropic`, `vllm`, `cerebras`, `open_router`

| Option | Type | Default | Description |
|---|---|---|---|
| `url` | `str` | see [Built-in providers](#built-in-providers) | API endpoint. |
| `api_key` | `str` | the key variable | Sent as `Authorization: Bearer <key>`, or as `x-api-key` for `anthropic`. For `vllm` it is sent only when set. |
| `generation_params` | `dict` | per provider, below | Request fields added to every call, such as `temperature` or `max_tokens`. The values you give are merged over the defaults, so you only list what you change. |

Default `generation_params`:

| `type` | Default |
|---|---|
| `openai` | `reasoning_effort: medium`, `service_tier: auto`, `store: false`, `temperature: 1`, `max_output_tokens: 4000` |
| `anthropic` | `max_tokens: 4096` |
| `vllm` | `temperature: 0.7`, `max_tokens: 2000` |
| `cerebras` | `temperature: 0.7`, `max_tokens: 8000` |
| `open_router` | `temperature: 0.7`, `max_tokens: 8000` |

`openai` sends `temperature` only for `gpt-4o`, `gpt-4o-mini`, `gpt-5`, `gpt-5-mini` and `gpt-5-nano`, and sends `reasoning_effort`, as the Responses API's `reasoning.effort`, only for `o1`, `o1-mini`, `o3-mini`, `gpt-5`, `gpt-5-mini` and `gpt-5-nano`. For any other model, both are left out of the request.

### Provider-specific options

| Provider | Option | Type | Default | Description |
|---|---|---|---|---|
| `vllm`, `custom`, `openai` | `timeout` | `float` | `300.0` (`openai`: `60.0`) | On a streamed call, seconds without a new chunk before the call fails: it catches a stalled server, not a long reply. |
| `vllm`, `custom`, `openai` | `non_stream_read_timeout` | `float` or `null` | `null` | On a call that is not streamed, seconds to wait for the whole reply. `null` waits however long the model takes. |
| `cerebras`, `open_router` | `max_retries` | `int` | `3` | Attempts when the API answers with an empty body. |
| `vllm`, `custom`, `domyn`, `cerebras`, `open_router` | `send_reasoning` | `bool` | `True` | Sends the model's reasoning back to it with its assistant messages (see [Planner strategies](planner-strategies.md)). Set it to `false` for a model that ignores it, such as one whose vLLM chat template does not read `reasoning_content`: it then sees only the short thought in each call's `reasoning` argument. |
| `open_router` | `reasoning_supported` | `bool` | `False` | Sends `reasoning: {effort: medium}`. Set it only for models that accept the parameter: others reject the request. |
| `open_router` | `attribution` | `dict` | Domyn Agents | Headers naming the app making the requests, for OpenRouter's [rankings and analytics](https://openrouter.ai/docs/app-attribution): `HTTP-Referer: https://github.com/domynai/domyn-agents` and `X-OpenRouter-Title: Domyn Agents` by default. Give your own to have your traffic counted as your app, or `{}` to send none. |

A call that is not streamed sends nothing until the reply is whole, so any limit on it is a limit on how long the model may think: by default there is none. Connecting fails after 10 seconds, so an address nobody answers is reported at once, and TCP keepalive probes every connection, so a host that went away or a broken link fails the call in about two minutes. Keepalive reaches the first hop only: behind a gateway that still answers, a model server that died is left to the gateway's own timeouts, and a gateway that cuts silent connections (often after 60 seconds to a few minutes) cuts a long reply that is not streamed.

A call that fails in a way the same request may not fail again is made again, up to three times, after 2, 8 and 30 seconds: a timeout, a dropped or refused connection, a stream the server or a proxy broke off midway, or a status of 408, 425, 429, 500, 502, 503, 504 or 529. Only then does the turn end with the error. A request the provider rejects (400, 401, 413, a prompt too long for the window) is not sent again as it is: a prompt too long is compacted and retried once (see [Context compaction](context-compaction.md)), anything else ends the turn at once. A streamed answer broken off midway is started again from the beginning, so the part already shown is followed by the whole answer. This applies to the `tool_use` and `tool_use_thought` planners (the default and the CLI's), not to `react`.

### The `User-Agent`

Every request an agent makes, to a provider and to anything else (MCP servers, hooks, REST tools, channels), sends `User-Agent: DomynAgents/<version>`, so a gateway or a provider can tell its traffic apart. The `DOMYN_USER_AGENT` environment variable replaces it for the whole process (printable ASCII; any other value stops the process). A `User-Agent` in a request's own headers, such as an MCP server's `headers`, is sent instead.

### `domyn`

The models a space of the Domyn platform offers. You authenticate with your own platform API key and name the space; the platform holds the credentials of the model's provider and forwards the request. It needs the platform SDK next to Domyn Agents, version 0.37.0 or later (see [Installation](../getting-started/installation.md#the-domyn-platform-sdk)): without it, or with an older one, the provider stops and gives the requirement.

| Option | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | required | The model, named as the space's configuration names it, not as its provider does. |
| `url` | `str` | `DOMYN_BASE_URL` | The platform's address, with or without `https://`. Also read as `base_url`. |
| `api_key` | `str` | `DOMYN_API_KEY` | Your platform API key. |
| `space_id` | `str` | `DOMYN_SPACE_ID` | The space whose configuration holds the model. |
| `configuration_id` | `str` | `DOMYN_CONFIGURATION_ID`, else the space's last released configuration | The configuration to take the model from. |
| `generation_params`, `body` | `dict` | `{}` | Request fields added to every call, such as `temperature` or `max_tokens`. |

`domyn setup` lists the space's models when it can reach the platform, so you can choose the name instead of typing it.

With the three variables set, a provider needs only the model:

```yaml
llm_providers:
  - name: platform
    type: domyn
    model_name: qwen3-32b
    context_window: 32768
```

### `custom`

For any endpoint that speaks OpenAI Chat Completions, with full control over the request. It has no `api_key` and no `generation_params`: credentials go in `headers`, in whatever scheme the endpoint expects (`Authorization: Bearer …`, `api-key`, `x-api-key`…), and request fields in `body`. `domyn setup` does not offer it: to use it in the CLI, see [A custom endpoint](../cli/configuration.md#a-custom-endpoint).

| Option | Type | Default | Description |
|---|---|---|---|
| `url` | `str` | required | The full chat completions URL, posted to as written. |
| `headers` | `dict[str, str]` | `{}` | HTTP headers sent with every request, credentials included, for example `Authorization: Bearer ${GATEWAY_API_KEY}`. |
| `body` | `dict` | `{}` | Fields added to every request body, for example `temperature` or `max_tokens`. |

```yaml
llm_providers:
  - name: gateway
    type: custom
    model_name: Qwen/Qwen3-32B
    url: https://llm.example.com/v1/chat/completions
    headers:
      Authorization: Bearer ${GATEWAY_API_KEY}
    body:
      temperature: 0.7
      max_tokens: 512
```

### `opencode_go`

Select OpenCode Go in `domyn setup` or `/model`, or declare it in YAML:

```yaml
llm_providers:
  - name: coding
    type: opencode_go
    model_name: kimi-k3
    api_key: ${OPENCODE_API_KEY}
```

This provider reuses `custom` for inference and streaming, including its `body`
and `headers` options. During a runner turn, it derives `x-opencode-session` from
the stored conversation ID as a UUID. The UUID stays the same for auxiliary
requests and resumed turns in that conversation. Calls outside the runner get
a random UUID per request.

See [OpenCode Go](https://opencode.ai/docs/console/go/) for models and use requirements.

## Your own provider

A provider is a subclass of `BaseLLMProvider` that implements `generate` and `generate_streaming`:

```python
import time
from collections.abc import AsyncGenerator
from typing import Any

from domyn.agents.core.decorators import llm_provider
from domyn.agents.llm import BaseLLMProvider, LLMMessage, LLMResponse


@llm_provider(name="echo", model_name="echo-1", generation_params={"prefix": "echo:"})
class EchoProvider(BaseLLMProvider):
    type: str = "echo"
    supported_structured_outputs: None = None
    generation_params: dict[str, Any] = {}

    async def generate(
        self, messages: list[LLMMessage], structured_outputs=None, tools=None, tool_choice=None, **kwargs: Any
    ) -> LLMResponse:
        start = time.monotonic()
        text = f"{self.generation_params['prefix']} {messages[-1].content}"
        return LLMResponse(
            content=text,
            generated_tokens=len(text.split()),
            execution_time=time.monotonic() - start,
        )

    async def generate_streaming(
        self, messages: list[LLMMessage], **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        yield await self.generate(messages, **kwargs)
```

What the methods receive and return:

- `messages` is the conversation, as `LLMMessage` objects with a `role` (`system`, `user`, `assistant`, `tool`), `content`, and, for tool use, `tool_calls` and `tool_call_id`.
- `tools`, when the agent has any, is a list of tool definitions in the OpenAI Chat Completions format: `{"type": "function", "function": {"name", "description", "parameters"}}`.
- The reply is an `LLMResponse`: `content`, `generated_tokens` and `execution_time` (seconds) are required. A tool call is returned in `tool_calls`, as `LLMToolCall(id=..., function=ToolCallFunction(name=..., arguments=<JSON string>))`.
- `usage` carries the provider's token counts. [Context compaction](context-compaction.md) measures the next request from the prompt count (`prompt_tokens`, or `input_tokens` with any cache counts), so return it when the API gives one. `reasoning_content` becomes the thought of a `tool_use_thought` agent when a call carries none (see [Planner strategies](planner-strategies.md)).
- `reasoning_content_key` (a class attribute, `None` by default) is the key under which the API takes the model's reasoning back on an assistant message. With a key, the tool-use planners put the model's reasoning on the assistant messages of every turn, and `message.to_dict(reasoning_key=self.reasoning_key_in_use)` writes it under that key (`reasoning_key_in_use` is the key, or `None` when the provider's `send_reasoning` is off). `vllm`, `custom` and `domyn` set it to `reasoning_content`, `cerebras` and `open_router` to `reasoning`.
- `fetch_context_window()` returns the model's window, or `None`. By default it reads the `/models` listing beside an OpenAI-style `url` (and, for a provider that sets `reads_server_props`, a llama.cpp server's `/props`); override it for an API that says the window elsewhere.
- `generate_streaming` yields the reply in pieces, each an `LLMResponse` whose `content` is the next piece. It is used when the agent has `stream` enabled.

Without the decorator, create an instance and pass it to the agent, as with the built-in providers. `@llm_provider` registers one instance instead, created on first use with the decorator's arguments, so that YAML can use it by name, either directly or through a `reference` that changes some of its options:

```yaml
llm_providers:
  - name: loud_echo
    reference: echo
    config_params:
      generation_params:
        prefix: "ECHO:"

agents:
  - name: Assistant
    llm_provider: loud_echo     # or: echo
    ...
```

The module that defines the provider must be imported before the configuration is loaded. The decorator replaces the class with a function that returns that one instance: once decorated, `EchoProvider(...)` returns the registered provider rather than a new one, and `EchoProvider` cannot be used with `isinstance`. `config_params` sets any option except `type`, `model_name`, `name`, `url` and `reference`, and is merged into options that are dictionaries, such as `generation_params`.

## Next steps

- [Planner strategies](planner-strategies.md): how an agent uses its provider on each step.
- [Context compaction](context-compaction.md): what `context_window` drives.
- [YAML configuration](configuration.md): the rest of a YAML configuration.
