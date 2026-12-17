"""Domyn Edge on this machine, behind the same OpenAI-compatible API as any vLLM server.

``type: local`` in a configuration means "run the model yourself": the provider owns a
llama.cpp server that ``LocalEngine`` finds, installs or starts. The configuration names
the quant and the context window (``domyn setup`` suggests them from the machine's
memory), so it runs the same model the same way on every machine; it holds no URL, key
or path, which belong to the machine and are settled by ``prepare()`` when a session
starts.

Building the object costs nothing, like ``LocalTranscriber``: nothing is downloaded and
nothing started until ``prepare()``. A request made before it fails with a message
saying so, rather than starting a process from inside a model call.
"""

import asyncio
from collections.abc import AsyncGenerator, Callable
from typing import Any, ClassVar

from pydantic import Field, PrivateAttr, field_validator

from domyn.agents.llm.base import (
    LLMMessage,
    LLMResponse,
    StructuredOutput,
    hoist_system_messages,
)
from domyn.agents.llm.engines import (
    ENGINE_NAME,
    LocalEngine,
    LocalEngineError,
    RunningServer,
)
from domyn.agents.llm.engines.manifest import load_model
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
    quant: str = Field(..., description="Which file of the model to run (`q8_0`, `bf16`)")
    context_window: int = Field(
        ...,
        gt=0,
        description=(
            "The context the server runs with: chosen in `domyn setup`, never fitted at "
            "start, so the configuration runs the same everywhere"
        ),
    )
    default_generation_params: ClassVar[dict[str, Any]] = {
        "max_tokens": 16000,
    }
    generation_params: dict[str, Any] = Field(
        default={"max_tokens": 16000},
        description="Parameters for text generation (e.g., max_tokens)",
    )

    # llama.cpp's server speaks the vLLM wire format. What differs is the chat template:
    # Domyn-Edge's accepts a system message only at the start, so every system message is
    # merged into one at the top before a request (`hoist_system_messages`). The planners
    # are untouched: a provider adapts the conversation to its own template.
    reads_server_props: ClassVar[bool] = True

    _server: RunningServer | None = PrivateAttr(default=None)

    @field_validator("quant")
    @classmethod
    def _known_quant(cls, quant: str) -> str:
        model = load_model()
        if model.file_for(quant) is None:
            known = ", ".join(file.quant for file in model.files)
            raise ValueError(f"Domyn Edge has no {quant!r} quant (it has: {known})")
        return quant

    @field_validator("context_window")
    @classmethod
    def _context_in_range(cls, context: int) -> int:
        model = load_model()
        if not model.min_context <= context <= model.max_context:
            raise ValueError(
                f"Domyn Edge takes a context window from {model.min_context} to "
                f"{model.max_context} tokens, not {context}"
            )
        return context

    @property
    def server(self) -> RunningServer | None:
        """The server this provider is bound to, once ``prepare()`` has run."""
        return self._server

    async def prepare(
        self,
        *,
        engine: LocalEngine,
        allow_download: bool = False,
        on_notice: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> RunningServer:
        """Find or start the server running ``quant`` with ``context_window``, and bind to it.

        Runs the engine in a thread: it downloads, waits on a process and takes a file
        lock. Raises ``LocalEngineError`` (``ServerMismatchError``,
        ``DownloadNotAllowedError``, a ``ServerError`` that failed to start) with a message
        for the person. A running server with a larger context is used, and the window
        stays the configuration's: the session compacts as it would anywhere else."""
        running = await asyncio.to_thread(
            engine.ensure_running,
            quant=self.quant,
            context=self.context_window,
            allow_download=allow_download,
            on_notice=on_notice,
            on_warning=on_warning,
            on_progress=on_progress,
        )
        self._server = running
        self.url = running.url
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
        # Left out when missing, so the error is pydantic's "field required" naming it.
        chosen = {key: config[key] for key in ("quant", "context_window") if key in config}
        return cls(
            model_name=model_name,
            **chosen,
            generation_params=config.get("generation_params") or {"max_tokens": 16000},
            name=config.get("name") or model_name,
        )
