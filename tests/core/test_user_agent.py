"""Every request domyn makes says it is domyn: ``DomynAgents/<version>``, or DOMYN_USER_AGENT."""

import ast
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import ValidationError

import domyn
import domyn.agents.settings as settings_module
from domyn.agents.core.user_agent import http_client, user_agent, with_user_agent
from domyn.agents.llm.http_client import llm_client
from domyn.agents.settings import HostSettings
from domyn.agents.tools.mcp.mcp_config import MCPServerStreamableHTTPConfig

PACKAGE = Path(domyn.__file__).parent / "agents"


@pytest.fixture
def custom_agent(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DOMYN_USER_AGENT", "Acme/2.0 (domyn)")
    monkeypatch.setattr(settings_module, "settings", HostSettings())
    return "Acme/2.0 (domyn)"


class TestTheSetting:
    def test_defaults_to_the_installed_version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DOMYN_USER_AGENT", raising=False)
        assert HostSettings().user_agent == f"DomynAgents/{domyn.__version__}"

    def test_is_replaced_by_the_environment(self, custom_agent: str) -> None:
        assert user_agent() == custom_agent

    @pytest.mark.parametrize("value", ["", " Acme/1", "Acme/1 ", "Acme/1\r\nX-Evil: 1", "Acmé/1"])
    def test_refuses_what_a_header_cannot_hold(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("DOMYN_USER_AGENT", value)
        with pytest.raises(ValidationError):
            HostSettings()


class TestTheHeaders:
    def test_are_added(self) -> None:
        assert with_user_agent({"Authorization": "x"}) == {
            "Authorization": "x",
            "User-Agent": user_agent(),
        }

    def test_keep_one_the_caller_set_in_any_case(self) -> None:
        assert with_user_agent({"user-agent": "Mine/1"}) == {"user-agent": "Mine/1"}


class TestTheRequests:
    @pytest.mark.asyncio
    @respx.mock
    async def test_of_a_client_carry_it(self, custom_agent: str) -> None:
        route = respx.get("https://example.test/").mock(return_value=httpx.Response(200))
        async with http_client() as client:
            await client.get("https://example.test/")
        assert route.calls.last.request.headers["user-agent"] == custom_agent

    @pytest.mark.asyncio
    @respx.mock
    async def test_of_a_model_carry_it(self) -> None:
        route = respx.post("https://llm.test/v1").mock(return_value=httpx.Response(200))
        async with llm_client(None) as client:
            await client.post("https://llm.test/v1", json={})
        assert route.calls.last.request.headers["user-agent"] == user_agent()

    @pytest.mark.asyncio
    @respx.mock
    async def test_keep_a_user_agent_given_to_one_request(self) -> None:
        """A provider configured with its own User-Agent sends it per request."""
        route = respx.post("https://llm.test/v1").mock(return_value=httpx.Response(200))
        async with llm_client(None) as client:
            await client.post("https://llm.test/v1", headers={"User-Agent": "Mine/1"})
        assert route.calls.last.request.headers.get_list("user-agent") == ["Mine/1"]


class TestMcpServers:
    @pytest.mark.parametrize("headers", [None, {"Authorization": "Bearer x"}])
    @pytest.mark.asyncio
    async def test_carry_it(self, headers: dict[str, str] | None) -> None:
        config = MCPServerStreamableHTTPConfig(
            name="s", url="https://mcp.test/mcp", headers=headers or {}
        )
        client = await config.create_client()
        assert client.transport.headers["User-Agent"] == user_agent()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_keep_the_transport_of_an_sse_url(self) -> None:
        from fastmcp.client.transports import SSETransport

        client = await MCPServerStreamableHTTPConfig(
            name="s", url="https://mcp.test/sse"
        ).create_client()
        assert isinstance(client.transport, SSETransport)
        assert client.transport.headers["User-Agent"] == user_agent()


# Calls that open a connection, by the module they come from.
_HTTPX_CALLS = {
    "AsyncClient",
    "Client",
    "get",
    "post",
    "put",
    "patch",
    "delete",
    "request",
    "stream",
}
_HTTPX_MODULES = {"httpx", "httpx2"}
_WEBSOCKET_MODULES = {"websockets", "ws_client"}
_MCP_TRANSPORTS = {"StreamableHttpTransport", "SSETransport"}


def _calls_with_user_agent(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg in {"headers", "additional_headers"}:
            value = keyword.value
            return (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "with_user_agent"
            )
    return False


def _offenders(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        owner = (
            func.value.id
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            else None
        )
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if (owner in _HTTPX_MODULES and name in _HTTPX_CALLS) or (
            owner is None and name == "AsyncClient"
        ):
            ok = _calls_with_user_agent(node)
        elif owner in _WEBSOCKET_MODULES and name == "connect":
            ok = _calls_with_user_agent(node) and any(
                k.arg == "user_agent_header" for k in node.keywords
            )
        elif name in _MCP_TRANSPORTS:
            ok = _calls_with_user_agent(node)
        else:
            continue
        if not ok:
            found.append(f"{path.relative_to(PACKAGE)}:{node.lineno}: {ast.unparse(func)}(...)")
    return found


def test_no_request_is_built_without_it() -> None:
    """A client is ``http_client(...)``; anything else names ``headers=with_user_agent(...)``
    (a WebSocket also ``user_agent_header=None``, or the library sends its own too)."""
    offenders = [
        line
        for path in sorted(PACKAGE.rglob("*.py"))
        if path.name != "user_agent.py"
        for line in _offenders(path)
    ]
    assert offenders == []
