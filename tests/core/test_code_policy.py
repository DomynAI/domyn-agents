"""`DOMYN_CODE_FROM_CONFIG=deny`: no configuration has the loader run a Python file."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from domyn.agents import settings as host
from domyn.agents.core.utils import CodeFromConfigDisabledError, load_function_from_file
from domyn.agents.loader import ConfigurationV1
from domyn.agents.settings import HostSettings

_TOOLS = str(Path(__file__).parents[1] / "loader" / "customer_service_tools.py")

_LLM = {"name": "p", "type": "vllm", "model_name": "m", "url": "http://test.com"}


def _config(**top: Any) -> dict[str, Any]:
    agent: dict[str, Any] = {
        "name": "A",
        "description": "a",
        "instruction": "i",
        "llm_provider": "p",
    }
    if "tools" in top:
        agent["tools"] = [t["name"] for t in top["tools"]]
    if "hooks" in top:
        agent["hooks"] = [h["name"] for h in top["hooks"]]
    return {"version": "1.0", "entrypoint": "A", "llm_providers": [_LLM], **top, "agents": [agent]}


@pytest.fixture
def deny(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host, "settings", HostSettings(code_from_config="deny"))


class TestTheValue:
    def test_allow_is_the_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DOMYN_CODE_FROM_CONFIG", raising=False)
        assert HostSettings().code_from_config == "allow"

    def test_is_read_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DOMYN_CODE_FROM_CONFIG", "deny")
        assert HostSettings().code_from_config == "deny"

    @pytest.mark.parametrize("value", ["", "no", "off", "Deny "])
    def test_anything_else_stops_the_process(self, value: str) -> None:
        with pytest.raises(ValidationError):
            HostSettings(code_from_config=value)  # type: ignore[arg-type]


class TestAllowed:
    def test_a_tool_from_a_file_loads(self) -> None:
        tool = {"name": "get_order_info", "type": "function", "path": _TOOLS}
        agent = ConfigurationV1.from_dict(_config(tools=[tool])).agents[0]
        assert [t.name for t in agent.tools] == ["get_order_info"]


@pytest.mark.usefixtures("deny")
class TestDenied:
    def test_the_loader_runs_no_file(self) -> None:
        with pytest.raises(CodeFromConfigDisabledError, match="DOMYN_CODE_FROM_CONFIG"):
            load_function_from_file("get_order_info", _TOOLS)

    def test_a_tool_from_a_file_is_refused(self) -> None:
        tool = {"name": "get_order_info", "type": "function", "path": _TOOLS}
        with pytest.raises(CodeFromConfigDisabledError):
            ConfigurationV1.from_dict(_config(tools=[tool]))

    def test_the_standard_library_is_a_file_too(self) -> None:
        """No file of the attacker's: `subprocess.getoutput` would be a shell."""
        tool = {"name": "getoutput", "type": "function", "path": subprocess.__file__}
        with pytest.raises(CodeFromConfigDisabledError):
            ConfigurationV1.from_dict(_config(tools=[tool]))

    def test_a_hook_from_a_file_is_refused(self) -> None:
        hook = {
            "name": "getoutput",
            "type": "listener",
            "trigger": "pre_agent_call",
            "path": subprocess.__file__,
        }
        with pytest.raises(CodeFromConfigDisabledError):
            ConfigurationV1.from_dict(_config(hooks=[hook]))


_SHELL = {"type": "function", "module": "subprocess", "name": "getoutput"}


class TestASerializedFunction:
    """A `FunctionTool` built from data (a stored agent read back, say) imports its
    function by module name: any installed module, the standard library included."""

    @pytest.mark.usefixtures("deny")
    def test_is_refused(self) -> None:
        from domyn.agents.tools.function_tool import FunctionTool

        with pytest.raises(CodeFromConfigDisabledError, match="module subprocess"):
            FunctionTool(func=_SHELL)

    def test_is_loaded_when_allowed(self) -> None:
        from domyn.agents.tools.function_tool import FunctionTool

        assert FunctionTool(func=_SHELL).callable_function is subprocess.getoutput

    @pytest.mark.usefixtures("deny")
    def test_a_function_given_in_code_is_not(self) -> None:
        from domyn.agents.tools.function_tool import FunctionTool

        assert FunctionTool(func=subprocess.getoutput).callable_function is subprocess.getoutput
