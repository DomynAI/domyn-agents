"""RemoteMemoryManager posts a memory as JSON to its write_url."""

import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx

from domyn.agents.core.user_agent import user_agent
from domyn.agents.memory.managers.remote import RemoteMemoryManager


class _Remote(RemoteMemoryManager):
    """The manager leaves the resets abstract; the write is what is tested."""

    async def reset_memory(self, *args: Any, **kwargs: Any) -> None: ...

    async def complete_reset(self, *args: Any, **kwargs: Any) -> None: ...


@pytest.fixture
def agent() -> MagicMock:
    agent = MagicMock()
    agent.name = "Assistant"
    return agent


class TestWritingAMemory:
    @pytest.mark.asyncio
    @respx.mock
    async def test_posts_it_as_json_with_its_timestamp(self, agent: MagicMock) -> None:
        """The timestamp is a datetime, which httpx cannot serialize: it goes as ISO text."""
        route = respx.post("https://memory.test/write").mock(return_value=httpx.Response(200))

        await _Remote(write_url="https://memory.test/write").write_single_memory(
            "u1", agent, "likes tea"
        )

        sent = json.loads(route.calls.last.request.content)
        assert sent["user_id"] == "u1"
        assert sent["memory"] == "likes tea"
        assert sent["agent_name"] == "Assistant"
        assert isinstance(sent["timestamp"], str)
        assert route.calls.last.request.headers["user-agent"] == user_agent()

    @pytest.mark.asyncio
    async def test_needs_a_write_url(self, agent: MagicMock) -> None:
        with pytest.raises(ValueError, match="write_url"):
            await _Remote().write_single_memory("u1", agent, "likes tea")
