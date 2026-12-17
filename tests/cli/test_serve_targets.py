"""Each relay target of ``domyn serve``/``domyn connect`` gets an agent of its own
(``domyn/agents/cli/commands/serve/targets.py``)."""

import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from domyn.agents.adapters import DomynAgentAdapter
from domyn.agents.agents import Agent
from domyn.agents.cli.commands.serve.targets import (
    RelayTarget,
    TargetSetupError,
    build_targets,
    ensure_distinct,
    load_for_targets,
    platform_catalog,
    split_symbol,
    target_environment,
)
from domyn.agents.integrations import domyn_platform_sdk
from domyn.agents.llm.domyn import DomynProvider
from domyn.agents.tools import DelegateTool

SPACE_1 = RelayTarget(channel_id="chan-1", space_id="space-1", base_url="h1", configuration_id="c1")
SPACE_2 = RelayTarget(channel_id="chan-2", space_id="space-2", base_url="h2")

AGENT_MODULE = """
from domyn.agents.agents import Agent
from domyn.agents.llm.domyn import DomynProvider

agent = Agent(
    name="Worker",
    description="d",
    instruction="i",
    llm_provider=DomynProvider(model_name="m"),
)
"""


@pytest.fixture(autouse=True)
def _default_space(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process's own values, which every target must replace while it loads."""
    monkeypatch.setenv("DOMYN_CHANNEL_ID", "default-chan")
    monkeypatch.setenv("DOMYN_SPACE_ID", "default-space")
    monkeypatch.setenv("DOMYN_BASE_URL", "default-host")
    monkeypatch.setenv("DOMYN_CONFIGURATION_ID", "default-cfg")


@pytest.fixture
def tools_by_space(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A platform whose tools depend on the space asked about; records who asked."""
    tools = {"space-1": ["crm_lookup"], "space-2": ["ticket_search"]}
    asked: list[Any] = []

    async def list_tools(
        self: domyn_platform_sdk.SdkToolCatalog, *, agent_name: str | None = None
    ) -> list[dict[str, Any]]:
        asked.append(self._settings)
        return [{"name": name, "parameters": []} for name in tools[self._settings.space_id]]

    monkeypatch.setattr(domyn_platform_sdk.SdkToolCatalog, "list_tools", list_tools)
    return {"tools": tools, "asked": asked}


def _yaml(tmp_path: Path, provider: str = "", instruction: str = "i") -> Path:
    """A configuration with one ``domyn`` model; *provider* adds lines to its entry."""
    path = tmp_path / "agent.yaml"
    path.write_text(
        textwrap.dedent(
            f"""\
            version: "1.0"
            entrypoint: Worker
            llm_providers:
              - name: model
                type: domyn
                model_name: m
                {provider}
            agents:
              - name: Worker
                description: d
                instruction: "{instruction}"
                llm_provider: model
            """
        )
    )
    return path


def _provider(agent: Any) -> DomynProvider:
    assert isinstance(agent, Agent)
    assert isinstance(agent.llm_provider, DomynProvider)
    return agent.llm_provider


class TestTheEnvironmentOfATarget:
    def test_names_the_target_while_it_loads_and_is_put_back(self) -> None:
        with target_environment(SPACE_1):
            assert os.environ["DOMYN_SPACE_ID"] == "space-1"
            assert os.environ["DOMYN_CHANNEL_ID"] == "chan-1"
            assert os.environ["DOMYN_CONFIGURATION_ID"] == "c1"
        assert os.environ["DOMYN_SPACE_ID"] == "default-space"
        assert os.environ["DOMYN_CONFIGURATION_ID"] == "default-cfg"

    def test_a_target_without_a_configuration_does_not_get_another_spaces(self) -> None:
        with target_environment(SPACE_2):
            assert "DOMYN_CONFIGURATION_ID" not in os.environ
        assert os.environ["DOMYN_CONFIGURATION_ID"] == "default-cfg"

    def test_is_put_back_after_a_failure(self) -> None:
        with pytest.raises(RuntimeError), target_environment(SPACE_1):
            raise RuntimeError
        assert os.environ["DOMYN_SPACE_ID"] == "default-space"


class TestSplittingAnEntrypoint:
    @pytest.mark.parametrize(
        "entrypoint,expected",
        [
            ("pkg.worker:agent", ("pkg.worker", "agent")),
            ("worker.py:agents.main", ("worker.py", "agents.main")),
            ("C:\\work\\worker.py:agent", ("C:\\work\\worker.py", "agent")),
            ("C:\\work\\agent.yaml", None),
            ("C:/work/worker.py", None),
            ("agent.yaml", None),
            ("worker.py:", None),
        ],
    )
    def test_a_symbol_is_split_off_and_a_drive_letter_is_not(
        self, entrypoint: str, expected: tuple[str, str] | None
    ) -> None:
        assert split_symbol(entrypoint) == expected


class TestDistinctTargets:
    def test_one_channel_twice_is_refused(self) -> None:
        with pytest.raises(TargetSetupError, match="chan-1"):
            ensure_distinct([SPACE_1, RelayTarget("chan-1", "space-9", "h")])


class TestAYamlFile:
    @pytest.mark.asyncio
    async def test_is_loaded_once_per_target(self, tmp_path: Path) -> None:
        first, second = await load_for_targets(str(_yaml(tmp_path)), [SPACE_1, SPACE_2])

        assert first is not second
        assert first.llm_provider is not second.llm_provider

    @pytest.mark.asyncio
    async def test_a_domyn_model_with_no_space_answers_from_its_targets(
        self, tmp_path: Path
    ) -> None:
        first, second = await load_for_targets(str(_yaml(tmp_path)), [SPACE_1, SPACE_2])

        p1, p2 = _provider(first), _provider(second)
        assert (p1.space_id, p1.base_url, p1.configuration_id) == ("space-1", "h1", "c1")
        assert (p2.space_id, p2.base_url, p2.configuration_id) == ("space-2", "h2", None)

    @pytest.mark.asyncio
    async def test_a_domyn_model_naming_its_space_keeps_it(self, tmp_path: Path) -> None:
        path = _yaml(tmp_path, provider="space_id: pinned")

        first, second = await load_for_targets(str(path), [SPACE_1, SPACE_2])

        assert _provider(first).space_id == _provider(second).space_id == "pinned"

    @pytest.mark.asyncio
    async def test_its_variables_are_the_targets(self, tmp_path: Path) -> None:
        path = _yaml(tmp_path, instruction="Serve ${DOMYN_SPACE_ID}")

        first, second = await load_for_targets(str(path), [SPACE_1, SPACE_2])

        assert (first.instruction, second.instruction) == ("Serve space-1", "Serve space-2")


class TestAPythonEntrypoint:
    @pytest.mark.asyncio
    async def test_a_file_symbol_is_built_once_per_target(self, tmp_path: Path) -> None:
        (tmp_path / "worker.py").write_text(AGENT_MODULE)

        first, second = await load_for_targets(
            f"{tmp_path / 'worker.py'}:agent", [SPACE_1, SPACE_2]
        )

        assert first is not second
        assert (_provider(first).space_id, _provider(second).space_id) == ("space-1", "space-2")

    @pytest.mark.asyncio
    async def test_a_module_symbol_is_built_once_per_target(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        package = tmp_path / "serve_targets_pkg"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "worker.py").write_text(AGENT_MODULE)
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "serve_targets_pkg.worker", raising=False)

        first, second = await load_for_targets("serve_targets_pkg.worker:agent", [SPACE_1, SPACE_2])

        assert first is not second
        assert (_provider(first).space_id, _provider(second).space_id) == ("space-1", "space-2")
        # The module imported normally is the one left in place.
        assert sys.modules["serve_targets_pkg.worker"].agent is first

    @pytest.mark.asyncio
    async def test_an_agent_built_in_an_imported_module_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "serve_targets_shared.py").write_text(AGENT_MODULE)
        (tmp_path / "entry.py").write_text("from serve_targets_shared import agent\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "serve_targets_shared", raising=False)

        with pytest.raises(TargetSetupError, match="'Worker' is the same object"):
            await load_for_targets(f"{tmp_path / 'entry.py'}:agent", [SPACE_1, SPACE_2])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["def", "async def"])
    async def test_a_factory_is_called_once_per_target(self, tmp_path: Path, kind: str) -> None:
        (tmp_path / "factory.py").write_text(
            AGENT_MODULE.replace("agent = Agent(", f"{kind} build():\n    return Agent(")
        )

        first, second = await load_for_targets(
            f"{tmp_path / 'factory.py'}:build", [SPACE_1, SPACE_2]
        )

        assert first is not second
        assert (_provider(first).space_id, _provider(second).space_id) == ("space-1", "space-2")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("targets", [[SPACE_1], [SPACE_1, SPACE_2]], ids=["one", "two"])
    async def test_code_that_runs_its_own_event_loop_still_loads(
        self, tmp_path: Path, targets: list[RelayTarget]
    ) -> None:
        """A module building its agent with ``asyncio.run`` loaded before the serving loop
        existed: it runs in a thread of its own, where there is none."""
        (tmp_path / "worker.py").write_text(
            "import asyncio\nasyncio.run(asyncio.sleep(0))\n" + AGENT_MODULE
        )

        loaded = await load_for_targets(f"{tmp_path / 'worker.py'}:agent", targets)

        assert len(loaded) == len(targets)

    @pytest.mark.asyncio
    async def test_a_factory_that_runs_its_own_event_loop_still_loads(self, tmp_path: Path) -> None:
        (tmp_path / "factory.py").write_text(
            "import asyncio\n"
            + AGENT_MODULE.replace(
                "agent = Agent(",
                "def build():\n    asyncio.run(asyncio.sleep(0))\n    return Agent(",
            )
        )

        first, second = await load_for_targets(
            f"{tmp_path / 'factory.py'}:build", [SPACE_1, SPACE_2]
        )

        assert (_provider(first).space_id, _provider(second).space_id) == ("space-1", "space-2")

    @pytest.mark.asyncio
    async def test_a_domyn_model_built_in_an_imported_module_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "serve_targets_model.py").write_text(
            "from domyn.agents.llm.domyn import DomynProvider\nmodel = DomynProvider(model_name='m')\n"
        )
        (tmp_path / "entry.py").write_text(
            AGENT_MODULE.replace('DomynProvider(model_name="m")', "model").replace(
                "from domyn.agents.llm.domyn import DomynProvider\n",
                "from serve_targets_model import model\n",
            )
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "serve_targets_model", raising=False)

        with pytest.raises(TargetSetupError, match="domyn model of agent 'Worker'"):
            await load_for_targets(f"{tmp_path / 'entry.py'}:agent", [SPACE_1, SPACE_2])

    @pytest.mark.asyncio
    async def test_a_shared_domyn_model_naming_its_space_is_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "serve_targets_pinned.py").write_text(
            "from domyn.agents.llm.domyn import DomynProvider\n"
            "model = DomynProvider(model_name='m', space_id='pinned')\n"
        )
        (tmp_path / "entry.py").write_text(
            AGENT_MODULE.replace('DomynProvider(model_name="m")', "model").replace(
                "from domyn.agents.llm.domyn import DomynProvider\n",
                "from serve_targets_pinned import model\n",
            )
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "serve_targets_pinned", raising=False)

        first, second = await load_for_targets(f"{tmp_path / 'entry.py'}:agent", [SPACE_1, SPACE_2])

        assert first.llm_provider is second.llm_provider

    @pytest.mark.asyncio
    async def test_something_neither_agent_nor_graph_is_named_as_such(self, tmp_path: Path) -> None:
        (tmp_path / "thing.py").write_text("thing = {'not': 'an agent'}\n")

        with pytest.raises(TargetSetupError, match="cannot auto-detect adapter for 'dict'"):
            await build_targets(
                f"{tmp_path / 'thing.py'}:thing",
                [SPACE_1, SPACE_2],
                api_key="",
                max_concurrency=2,
                attach_new_tools=False,
            )

    @pytest.mark.asyncio
    async def test_a_graph_serves_a_single_target(self, tmp_path: Path) -> None:
        (tmp_path / "graph.py").write_text(
            "class Graph:\n    async def ainvoke(self, state):\n        return state\n\ngraph = Graph()\n"
        )

        [graph] = await load_for_targets(f"{tmp_path / 'graph.py'}:graph", [SPACE_1])

        assert hasattr(graph, "ainvoke")


GRAPH_CLASS = """
class Graph:
    def __init__(self, tools=()):
        self.tools = list(tools)

    async def ainvoke(self, state, config=None):
        return state
"""


class TestALangGraphGraph:
    """A graph is loaded per target like an agent; what loading cannot separate is refused."""

    @pytest.fixture(autouse=True)
    def _langgraph(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("langchain_core")
        monkeypatch.setenv("DOMYN_API_KEY", "k")

    @pytest.mark.asyncio
    async def test_is_built_per_target_with_its_spaces_tools(
        self, tmp_path: Path, tools_by_space: dict[str, Any]
    ) -> None:
        (tmp_path / "graph.py").write_text(
            "from domyn.agents.integrations.langgraph import get_platform_tools\n"
            + GRAPH_CLASS
            + "graph = Graph(get_platform_tools().list_tools())\n"
        )

        first, second = await load_for_targets(f"{tmp_path / 'graph.py'}:graph", [SPACE_1, SPACE_2])

        assert (first.tools, second.tools) == (["crm_lookup"], ["ticket_search"])
        assert [s.channel_id for s in tools_by_space["asked"]] == ["chan-1", "chan-2"]

    @pytest.mark.asyncio
    async def test_a_factory_is_called_per_target_with_its_spaces_tools(
        self, tmp_path: Path, tools_by_space: dict[str, Any]
    ) -> None:
        (tmp_path / "graph.py").write_text(
            "from domyn.agents.integrations.langgraph.domyn_platform import aget_platform_tools\n"
            + GRAPH_CLASS
            + "async def build():\n"
            "    return Graph((await aget_platform_tools()).list_tools())\n"
        )

        first, second = await load_for_targets(f"{tmp_path / 'graph.py'}:build", [SPACE_1, SPACE_2])

        assert (first.tools, second.tools) == (["crm_lookup"], ["ticket_search"])

    @pytest.mark.asyncio
    async def test_one_without_platform_tools_serves_several_targets(self, tmp_path: Path) -> None:
        (tmp_path / "graph.py").write_text(GRAPH_CLASS + "graph = Graph()\n")

        first, second = await load_for_targets(f"{tmp_path / 'graph.py'}:graph", [SPACE_1, SPACE_2])

        assert first is not second

    @pytest.mark.asyncio
    async def test_one_built_in_an_imported_module_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "serve_targets_graph.py").write_text(GRAPH_CLASS + "graph = Graph()\n")
        (tmp_path / "entry.py").write_text("from serve_targets_graph import graph\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "serve_targets_graph", raising=False)

        with pytest.raises(TargetSetupError, match="graph is the same object for two targets"):
            await load_for_targets(f"{tmp_path / 'entry.py'}:graph", [SPACE_1, SPACE_2])

    @pytest.mark.asyncio
    async def test_tools_fetched_in_an_imported_module_are_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tools_by_space: dict[str, Any]
    ) -> None:
        (tmp_path / "serve_targets_tools.py").write_text(
            "from domyn.agents.integrations.langgraph import get_platform_tools\n"
            "tools = get_platform_tools().list_tools()\n"
        )
        (tmp_path / "entry.py").write_text(
            "from serve_targets_tools import tools\n" + GRAPH_CLASS + "graph = Graph(tools)\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "serve_targets_tools", raising=False)

        with pytest.raises(TargetSetupError, match="fetched once, for channel chan-1"):
            await load_for_targets(f"{tmp_path / 'entry.py'}:graph", [SPACE_1, SPACE_2])

    @pytest.mark.asyncio
    async def test_tools_fetched_for_a_channel_named_in_the_code_are_refused(
        self, tmp_path: Path, tools_by_space: dict[str, Any]
    ) -> None:
        (tmp_path / "graph.py").write_text(
            "from domyn.agents.integrations.langgraph import get_platform_tools\n"
            + GRAPH_CLASS
            + "graph = Graph(get_platform_tools(channel_id='chan-1').list_tools())\n"
        )

        with pytest.raises(TargetSetupError, match="channel chan-2 fetched the platform tools of"):
            await load_for_targets(f"{tmp_path / 'graph.py'}:graph", [SPACE_1, SPACE_2])

    @pytest.mark.asyncio
    async def test_each_target_gets_a_langgraph_adapter_of_its_own(self, tmp_path: Path) -> None:
        from domyn.agents.adapters import LangGraphAdapter

        (tmp_path / "graph.py").write_text(GRAPH_CLASS + "graph = Graph()\n")

        served = await build_targets(
            f"{tmp_path / 'graph.py'}:graph",
            [SPACE_1, SPACE_2],
            api_key="k",
            max_concurrency=2,
            attach_new_tools=False,
        )

        first, second = (s.adapter for s in served)
        assert isinstance(first, LangGraphAdapter) and isinstance(second, LangGraphAdapter)
        assert first._runnable is not second._runnable

    @pytest.mark.asyncio
    async def test_each_agent_is_prepared_before_its_adapter_is_built(self, tmp_path: Path) -> None:
        """What an agent needs that loading it does not give (a local model's server) is
        awaited per target through `prepare`; left out, nothing changes."""
        (tmp_path / "graph.py").write_text(GRAPH_CLASS + "graph = Graph()\n")
        prepared: list[Any] = []

        async def prepare(obj: Any) -> None:
            prepared.append(obj)

        served = await build_targets(
            f"{tmp_path / 'graph.py'}:graph",
            [SPACE_1, SPACE_2],
            api_key="k",
            max_concurrency=2,
            attach_new_tools=False,
            prepare=prepare,
        )

        assert len(prepared) == 2 and prepared[0] is not prepared[1]
        assert [s.adapter._runnable for s in served] == prepared


class TestPlatformTools:
    @pytest.mark.asyncio
    async def test_each_target_gets_its_own_spaces_tools(
        self, tmp_path: Path, tools_by_space: dict[str, Any]
    ) -> None:
        served = await build_targets(
            str(_yaml(tmp_path)),
            [SPACE_1, SPACE_2],
            api_key="key",
            max_concurrency=2,
            attach_new_tools=True,
        )

        names = [[t.name for t in s.adapter._root.tools] for s in served]
        assert names == [["crm_lookup"], ["ticket_search"]]

    @pytest.mark.asyncio
    async def test_a_target_without_a_configuration_is_not_asked_with_the_processs(
        self, tmp_path: Path, tools_by_space: dict[str, Any]
    ) -> None:
        """DOMYN_CONFIGURATION_ID names the default space's configuration (here
        ``default-cfg``): space-2 has none of its own, at startup and on a refresh."""
        [served] = await build_targets(
            str(_yaml(tmp_path)), [SPACE_2], api_key="key", max_concurrency=2, attach_new_tools=True
        )
        await served.adapter.refresh_delegate_tools(
            api_key="key",
            space_id=SPACE_2.space_id,
            channel_id=SPACE_2.channel_id,
            base_url=SPACE_2.base_url,
            configuration_id=None,
            catalog=platform_catalog(SPACE_2, "key"),
        )

        asked = tools_by_space["asked"]
        assert len(asked) == 2
        assert all((a.space_id, a.configuration_id) == ("space-2", None) for a in asked)

    @pytest.mark.asyncio
    async def test_a_shared_delegate_tool_is_wired_to_each_targets_adapter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: Any
    ) -> None:
        platform.serve([{"name": "crm_lookup", "parameters": []}])
        (tmp_path / "serve_targets_tools.py").write_text(
            "from domyn.agents.tools import DelegateTool\n"
            "crm = DelegateTool(tool_name='crm_lookup')\n"
        )
        (tmp_path / "entry.py").write_text(
            AGENT_MODULE.replace(
                "from domyn.agents.agents import Agent\n",
                "from domyn.agents.agents import Agent\nfrom serve_targets_tools import crm\n",
            ).replace('instruction="i",', 'instruction="i",\n    tools=[crm],')
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "serve_targets_tools", raising=False)

        served = await build_targets(
            f"{tmp_path / 'entry.py'}:agent",
            [SPACE_1, SPACE_2],
            api_key="key",
            max_concurrency=2,
            attach_new_tools=False,
        )

        tools = [s.adapter._root.tools[0] for s in served]
        assert isinstance(tools[0], DelegateTool)
        assert tools[0] is not tools[1]
        for s, tool in zip(served, tools, strict=True):
            assert isinstance(s.adapter, DomynAgentAdapter)
            assert tool.relay == s.adapter._make_tool_call


class TestATargetAddedLater:
    """A target added while others serve (``--targets-file``)."""

    @pytest.mark.asyncio
    async def test_gets_an_agent_of_its_own_from_a_python_module(self, tmp_path: Path) -> None:
        from domyn.agents.cli.commands.serve.targets import load_targets

        (tmp_path / "worker.py").write_text(AGENT_MODULE)
        entry = f"{tmp_path / 'worker.py'}:agent"
        [first] = await load_targets(entry, [SPACE_1])

        [second] = await load_targets(entry, [SPACE_2], loaded=(first,))

        assert first.obj is not second.obj
        assert _provider(second.obj).space_id == "space-2"
        assert _provider(first.obj).space_id == "space-1"

    @pytest.mark.asyncio
    async def test_is_executed_again_with_no_target_left_loaded(self, tmp_path: Path) -> None:
        """The only target removed and another added: the first may still be running
        turns on its object, so the module is executed again all the same."""
        from domyn.agents.cli.commands.serve.targets import load_targets

        (tmp_path / "worker.py").write_text(AGENT_MODULE)
        entry = f"{tmp_path / 'worker.py'}:agent"
        [first] = await load_targets(entry, [SPACE_1])

        [second] = await load_targets(entry, [SPACE_2], fresh=True)

        assert first.obj is not second.obj
        assert _provider(second.obj).space_id == "space-2"

    @pytest.mark.asyncio
    async def test_that_shares_an_agent_with_one_serving_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from domyn.agents.cli.commands.serve import targets
        from domyn.agents.cli.commands.serve.targets import load_targets

        (tmp_path / "worker.py").write_text(AGENT_MODULE)
        entry = f"{tmp_path / 'worker.py'}:agent"
        [first] = await load_targets(entry, [SPACE_1])

        async def the_same(_entry: str, *, fresh: bool = False) -> Any:
            return first.obj

        monkeypatch.setattr(targets, "load_entrypoint", the_same)
        with pytest.raises(TargetSetupError):
            await load_targets(entry, [SPACE_2], loaded=(first,))
