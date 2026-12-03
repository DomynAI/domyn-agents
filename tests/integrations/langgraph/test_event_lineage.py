"""`parent_event_id` on what the LangGraph callback handler emits.

LangChain's runs already form a tree (`parent_run_id`), but most of them emit
nothing (the chains between a graph's nodes), and the ones that do are paired by
run ids the platform never sees. The handler turns that into the same tree the
native runner produces: an end points to its start, a tool to the response that
asked for it, and anything with nothing closer to the agent's own start.
"""

from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from domyn.agents.core import BaseEvent, ExecutionEventType
from domyn.agents.integrations.langgraph import PlatformCallbackHandler, PlatformRelay
from domyn.agents.integrations.langgraph.domyn_platform import PlatformToolRegistry
from tests.runner.test_event_lineage import check_the_rules, outline

T = ExecutionEventType
ROOT = "event_agent_start"


def _start() -> BaseEvent:
    """The AGENT_START the handler serves, which is not something it emits."""
    return BaseEvent(event_type=T.AGENT_START, author="agent", event_id=ROOT, interaction_id="s")


class _Recorder:
    def __init__(self) -> None:
        self.events: list[BaseEvent] = []

    async def __call__(self, event: BaseEvent) -> None:
        self.events.append(event)

    @property
    def tree(self) -> str:
        # The agent's own start is outside what the handler emits: a stand-in at the root.
        return outline([_start(), *self.events])


def _handler(root: str | None = ROOT) -> tuple[PlatformCallbackHandler, _Recorder]:
    recorder = _Recorder()
    handler = PlatformCallbackHandler(
        project_id="agent", emit=recorder, session_id="s", root_event_id=root
    )
    return handler, recorder


def _response(*tool_call_ids: str, text: str = "") -> LLMResult:
    message = AIMessage(
        content=text,
        tool_calls=[{"name": "search", "args": {"q": "x"}, "id": i} for i in tool_call_ids],
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


async def _llm(
    handler: PlatformCallbackHandler,
    *tool_call_ids: str,
    parent: UUID | None = None,
    text: str = "",
) -> UUID:
    run = uuid4()
    await handler.on_llm_start(None, ["p"], run_id=run, parent_run_id=parent)
    await handler.on_llm_end(_response(*tool_call_ids, text=text), run_id=run, parent_run_id=parent)
    return run


async def _tool(
    handler: PlatformCallbackHandler,
    call_id: str | None,
    parent: UUID | None = None,
    fail: bool = False,
) -> UUID:
    run = uuid4()
    await handler.on_tool_start(
        {"name": "search"}, "q", run_id=run, parent_run_id=parent, tool_call_id=call_id
    )
    if fail:
        await handler.on_tool_error(RuntimeError("boom"), run_id=run, parent_run_id=parent)
    else:
        await handler.on_tool_end("done", run_id=run, parent_run_id=parent)
    return run


class TestTheTreeOfAGraph:
    @pytest.mark.asyncio
    async def test_two_calls_of_one_response_hang_from_it(self) -> None:
        handler, out = _handler()
        graph = uuid4()
        await handler.on_chain_start(None, {}, run_id=graph, metadata={})
        await _llm(handler, "t1", "t2", parent=graph)
        await _tool(handler, "t1", parent=graph)
        await _tool(handler, "t2", parent=graph)
        await _llm(handler, parent=graph, text="done")
        await handler.on_chain_end({}, run_id=graph)

        assert out.tree == (
            "AGENT_START agent\n"
            "  LLM_START agent\n"
            "    LLM_END agent\n"
            "      TOOL_START agent\n"
            "        TOOL_END agent\n"
            "      TOOL_START agent\n"
            "        TOOL_END agent\n"
            "  LLM_START agent\n"
            "    LLM_END agent"
        )
        check_the_rules([_start(), *out.events], root_author="agent")

    @pytest.mark.asyncio
    async def test_each_call_hangs_from_the_response_that_asked_for_it(self) -> None:
        # Two responses in turn, and the second one's call is not mistaken for the first's.
        handler, out = _handler()
        graph = uuid4()
        await _llm(handler, "t1", parent=graph)
        first = next(e for e in out.events if e.event_type == T.LLM_END)
        await _tool(handler, "t1", parent=graph)
        await _llm(handler, "t2", parent=graph)
        second = [e for e in out.events if e.event_type == T.LLM_END][1]
        await _tool(handler, "t2", parent=graph)

        starts = [e for e in out.events if e.event_type == T.TOOL_START]
        assert [s.parent_event_id for s in starts] == [first.event_id, second.event_id]

    @pytest.mark.asyncio
    async def test_a_tool_that_runs_a_model_nests_it(self) -> None:
        # An agent used as a tool: its model call hangs from the tool, through a
        # chain between the two that emitted nothing.
        handler, out = _handler()
        outer, chain, inner_tool = uuid4(), uuid4(), uuid4()
        await handler.on_chain_start(None, {}, run_id=outer, metadata={})
        await handler.on_tool_start(
            {"name": "sub_agent"}, "q", run_id=inner_tool, parent_run_id=outer
        )
        await handler.on_chain_start(None, {}, run_id=chain, parent_run_id=inner_tool, metadata={})
        await _llm(handler, parent=chain)
        await handler.on_chain_end({}, run_id=chain)
        await handler.on_tool_end("done", run_id=inner_tool, parent_run_id=outer)

        assert out.tree == (
            "AGENT_START agent\n"
            "  TOOL_START agent\n"
            "    LLM_START agent\n"
            "      LLM_END agent\n"
            "    TOOL_END agent"
        )

    @pytest.mark.asyncio
    async def test_a_deterministic_node_is_a_call_with_its_own_end(self) -> None:
        handler, out = _handler()
        graph, node = uuid4(), uuid4()
        await handler.on_chain_start(None, {}, run_id=graph, metadata={})
        await handler.on_chain_start(
            None, {}, run_id=node, parent_run_id=graph, metadata={"langgraph_node": "fetch"}
        )
        await handler.on_chain_end({"result": "ok"}, run_id=node, parent_run_id=graph)

        assert out.tree == "AGENT_START agent\n  TOOL_START agent\n    TOOL_END agent"

    @pytest.mark.asyncio
    async def test_a_retriever_is_a_call_with_its_own_end(self) -> None:
        handler, out = _handler()
        run = uuid4()
        await handler.on_retriever_start({"name": "docs"}, "q", run_id=run)
        await handler.on_retriever_end([], run_id=run)

        assert out.tree == "AGENT_START agent\n  TOOL_START agent\n    TOOL_END agent"

    @pytest.mark.asyncio
    async def test_the_answer_of_the_root_model_hangs_from_its_response(self) -> None:
        handler, out = _handler()
        await _llm(handler, text="hello")  # no parent run: the trace root

        assert out.tree == (
            "AGENT_START agent\n  LLM_START agent\n    LLM_END agent\n      RESPONSE agent"
        )

    @pytest.mark.asyncio
    async def test_failures_point_to_what_failed(self) -> None:
        handler, out = _handler()
        graph = uuid4()
        await _llm(handler, "t1", parent=graph)
        await _tool(handler, "t1", parent=graph, fail=True)
        failing = uuid4()
        await handler.on_llm_start(None, ["p"], run_id=failing, parent_run_id=graph)
        await handler.on_llm_error(RuntimeError("boom"), run_id=failing, parent_run_id=graph)

        error = next(e for e in out.events if e.event_type == T.TOOL_ERROR)
        start = next(e for e in out.events if e.event_type == T.TOOL_START)
        assert error.parent_event_id == start.event_id
        llm_error = next(e for e in out.events if e.event_type == T.ERROR_OCCURRED)
        llm_starts = [e for e in out.events if e.event_type == T.LLM_START]
        assert llm_error.parent_event_id == llm_starts[-1].event_id

    @pytest.mark.asyncio
    async def test_it_holds_only_what_is_in_flight(self) -> None:
        handler, _ = _handler()
        graph = uuid4()
        await handler.on_chain_start(None, {}, run_id=graph, metadata={})
        await _llm(handler, "t1", parent=graph)
        await _tool(handler, "t1", parent=graph)
        await handler.on_chain_end({}, run_id=graph)

        assert handler._parents == {}
        assert handler._started == {}
        assert handler._llm_end_of_call == {}
        assert handler._delegate_parents == {}


class TestWithoutTheStartItServes:
    @pytest.mark.asyncio
    async def test_a_handler_built_before_the_field_leaves_the_top_without_a_parent(self) -> None:
        # Whoever builds the handler without `root_event_id` (written before it
        # existed) still gets every link between the events it emits.
        handler, out = _handler(root=None)
        graph = uuid4()
        await _llm(handler, "t1", parent=graph)
        await _tool(handler, "t1", parent=graph)

        llm_start, llm_end, tool_start, tool_end = out.events
        assert llm_start.parent_event_id is None
        assert llm_end.parent_event_id == llm_start.event_id
        assert tool_start.parent_event_id == llm_end.event_id
        assert tool_end.parent_event_id == tool_start.event_id


_DEFS = [
    {
        "name": "web_search",
        "description": "Search the web.",
        "parameters": [{"name": "query", "type": "str", "is_required": True}],
    }
]


class _NewRuntime:
    """A runtime that takes the parent, as the adapters do."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def call_platform_tool(
        self,
        name: str,
        kwargs: dict[str, Any],
        thought: str | None = None,
        parent_event_id: str | None = None,
    ) -> str:
        self.calls.append({"name": name, "parent": parent_event_id})
        return "result"


class _OldRuntime:
    """A runtime written before the parent: its signature stops at `thought`."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def call_platform_tool(
        self, name: str, kwargs: dict[str, Any], thought: str | None = None
    ) -> str:
        self.calls.append(name)
        return "result"


async def _delegate_call(runtime: Any) -> tuple[_Recorder, str | None]:
    relay = PlatformRelay()
    relay.bind(runtime)
    tool = PlatformToolRegistry(_DEFS, relay=relay).get_tool("web_search")
    handler, out = _handler()
    graph = uuid4()
    await _llm(handler, "t1", parent=graph)
    asked_by = next(e for e in out.events if e.event_type == T.LLM_END).event_id
    await tool.ainvoke(
        {"type": "tool_call", "name": "web_search", "args": {"query": "news"}, "id": "t1"},
        config={"callbacks": [handler]},
    )
    assert handler._delegate_parents == {}
    return out, asked_by


class TestADelegateToolsOwnStart:
    @pytest.mark.asyncio
    async def test_the_runtime_is_told_which_response_asked_for_the_call(self) -> None:
        runtime = _NewRuntime()

        _, asked_by = await _delegate_call(runtime)

        assert runtime.calls == [{"name": "web_search", "parent": asked_by}]

    @pytest.mark.asyncio
    async def test_a_runtime_written_before_keeps_working(self) -> None:
        runtime = _OldRuntime()

        await _delegate_call(runtime)

        assert runtime.calls == ["web_search"]
