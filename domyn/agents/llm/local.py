"""Domyn Edge on this machine, behind the same OpenAI-compatible API as any vLLM server.

``type: local`` in a configuration means "run the model yourself": the provider owns a
llama.cpp server that ``LocalEngine`` finds, installs or starts. The configuration holds
no URL, key, path or context: they belong to the machine it runs on, and are settled by
``prepare()`` when a session starts.

Building the object costs nothing, like ``LocalTranscriber``: nothing is downloaded and
nothing started until ``prepare()``. A request made before it fails with a message
saying so, rather than starting a process from inside a model call.
"""

import asyncio
from collections.abc import AsyncGenerator, Callable
from typing import Any, ClassVar

from pydantic import Field, PrivateAttr

from domyn.agents.llm.base import (
    LLMMessage,
    LLMResponse,
    StructuredOutput,
    hoist_system_messages,
)
from domyn.agents.llm.engines import (
    ENGINE_NAME,
    Download,
    LocalEngine,
    LocalEngineError,
    RunningServer,
)
from domyn.agents.llm.vllm import VLLMProvider


class LocalProvider(VLLMProvider):
    """Provider for Domyn Edge served by a llama.cpp server this machine runs."""

    type: str = "local"
    model_name: str = Field(default=ENGINE_NAME, description="The alias the server serves")
    url: str = Field(
        default="",
        description="Set by `prepare()` from the running server; not part of a configuration",
    )
    api_key: str | None = Field(default=None, description="The local server checks none")

    # llama.cpp's server speaks the vLLM wire format. What differs is the chat template:
    # Domyn-Edge's accepts a system message only at the start, so every system message is
    # merged into one at the top before a request (`hoist_system_messages`). The planners
    # are untouched: a provider adapts the conversation to its own template.
    reads_server_props: ClassVar[bool] = True

    _server: RunningServer | None = PrivateAttr(default=None)

    @property
    def server(self) -> RunningServer | None:
        """The server this provider is bound to, once ``prepare()`` has run."""
        return self._server

    async def prepare(
        self,
        *,
        allow_download: bool = False,
        confirm: Callable[[list[Download]], bool] | None = None,
        on_notice: Callable[[str], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        engine: LocalEngine | None = None,
    ) -> RunningServer:
        """Find or start the server and bind to it.

        Runs the engine in a thread: it downloads, waits on a process and takes a file
        lock. Raises ``LocalEngineError`` (``DoesNotFitError``, ``DownloadNotAllowedError``)
        with a message for the person."""
        engine = engine or LocalEngine()
        running = await asyncio.to_thread(
            engine.ensure_running,
            allow_download=allow_download,
            confirm=confirm,
            on_notice=on_notice,
            on_progress=on_progress,
        )
        self._server = running
        self.url = running.url
        if running.context > 0:
            # The window the server runs with: a declaration, never an assumption. Assigning
            # it also lowers `max_tokens` to its share of the window.
            self.context_window = running.context
        return running

    def _require_server(self) -> None:
        if not self.url:
            raise LocalEngineError(
                "Domyn Edge is not running: the session has to call prepare() first "
                "(domyn run does)."
            )

    async def generate(
        self,
        messages: list[LLMMessage],
        structured_outputs: StructuredOutput | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        *,
        run_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self._require_server()
        return await super().generate(
            hoist_system_messages(messages),
            structured_outputs,
            tools,
            tool_choice,
            logprobs,
            top_logprobs,
            run_config=run_config,
            **kwargs,
        )

    async def generate_streaming(  # type: ignore[override]
        self,
        messages: list[LLMMessage],
        *args: Any,
        **kwargs: Any,
    ) -> AsyncGenerator[LLMResponse, None]:
        self._require_server()
        async for chunk in super().generate_streaming(
            hoist_system_messages(messages), *args, **kwargs
        ):
            yield chunk

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LocalProvider":
        model_name = config.get("model_name") or ENGINE_NAME
        return cls(
            model_name=model_name,
            generation_params=config.get("generation_params")
            or {"temperature": 0.7, "max_tokens": 2000},
            name=config.get("name") or model_name,
        )
