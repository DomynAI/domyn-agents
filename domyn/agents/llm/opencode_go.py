"""OpenCode Go authentication and sessions over the custom OpenAI-compatible provider."""

import os
import uuid
from typing import Any

from pydantic import Field

from domyn.agents.llm.custom import CustomLLMProvider
from domyn.agents.llm.session import inference_session


class OpenCodeGoProvider(CustomLLMProvider):
    type: str = "opencode_go"
    url: str = "https://opencode.ai/inference/go/openai/v1/chat/completions"
    api_key: str | None = Field(default_factory=lambda: os.getenv("OPENCODE_API_KEY"))

    def _request_headers(self, request_options: dict[str, Any]) -> dict[str, str]:
        conversation_id = request_options.pop("conversation_id", None)
        session = inference_session.get()
        if session is not None and session.conversation_id:
            conversation_id = session.conversation_id
        headers = super()._request_headers(request_options)
        # A configured header cannot pin every runner conversation to one session.
        headers = {k: v for k, v in headers.items() if k.lower() != "x-opencode-session"}
        if self.api_key:
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers["x-opencode-session"] = conversation_id or str(uuid.uuid4())
        return headers

    def _context_window_headers(self) -> dict[str, str]:
        return self._request_headers({})
