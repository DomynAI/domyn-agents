"""OpenCode Go over the existing Chat Completions transport."""

import os
from hashlib import sha256
from typing import Any
from uuid import UUID, uuid4

from pydantic import Field

from domyn.agents.llm.base import LLMRequest
from domyn.agents.llm.custom import CustomLLMProvider


def session_id(conversation_id: str | None) -> str:
    """The ``x-opencode-session`` of a conversation, a new one for a request outside any."""
    if conversation_id is None:
        return str(uuid4())
    digest = bytearray(sha256(conversation_id.encode()).digest()[:16])
    # Set the version and variant bits for a custom UUIDv8.
    digest[6] = (digest[6] & 0x0F) | 0x80
    digest[8] = (digest[8] & 0x3F) | 0x80
    return str(UUID(bytes=bytes(digest)))


class OpenCodeGoProvider(CustomLLMProvider):
    type: str = "opencode_go"
    url: str = "https://opencode.ai/inference/go/openai/v1/chat/completions"
    api_key: str | None = Field(default_factory=lambda: os.getenv("OPENCODE_API_KEY"))

    def _with_auth(self, headers: dict[str, str]) -> dict[str, str]:
        if not self.api_key:
            return headers
        return {
            **{name: value for name, value in headers.items() if name.lower() != "authorization"},
            "Authorization": f"Bearer {self.api_key}",
        }

    def _llm_request(
        self, headers: dict[str, str], payload: dict[str, Any], stream: bool
    ) -> LLMRequest:
        headers = {
            name: value for name, value in headers.items() if name.lower() != "x-opencode-session"
        }
        request = super()._llm_request(self._with_auth(headers), payload, stream)
        request.headers["x-opencode-session"] = session_id(request.conversation_id)
        return request

    def _context_window_headers(self) -> dict[str, str]:
        return self._with_auth(super()._context_window_headers())
