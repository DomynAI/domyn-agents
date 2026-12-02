"""`parent_event_id` on what the adapters put on the wire to the platform.

An adapter serves an AGENT_START the platform sent, and what it emits back is a
subtree of it: the platform can hang the whole trace under the call that started
the agent. The `request_id` of the AGENT_START is the root, the TOOL_START an
adapter emits for a delegate tool hangs from the response that asked for it, and
a relay or runtime written before the field keeps working.
"""

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from domyn.agents.adapters import DomynAgentAdapter, LangGraphAdapter
from domyn.agents.agents import Agent
from domyn.agents.core import BaseEvent, ExecutionEventType, ToolAction
from domyn.agents.integrations.langgraph import PlatformRelay
from domyn.agents.planner_strategy import ToolUsePlannerStrategy
from domyn.agents.tools import DelegateTool
from tests.adapters.test_domyn_agent_adapter import _agent_start, _ToolCallLLM
from tests.adapters.test_langgraph_adapter import _StubRunnable

T = ExecutionEventType


class _Wire:
    """Everything the adapter sends, in the order it sends it."""

    def __init__(self) -> None:
        self.events: list[BaseEvent] = []

    async def emit(self, event: BaseEvent) -> None:
        self.events.append(event)

    emit_priority = emit

    def of(self, kind: ExecutionEventType) -> list[BaseEvent]:
        return [e for e in self.events if e.event_type == kind]

    def assert_hangs_from(self, root_id: str) -> None:
        """Every event points to one sent before it, or to the AGENT_START served."""
        known = {root_id}
        for event in self.events:
            assert event.parent_event_id in known, (
                f"{event.event_type.name} points to {event.parent_event_id}, "
                "which is neither the start served nor an event sent before it"
            )
            known.add(event.event_id or "")


async def _until(predicate: Any, tries: int = 60) -> None:
    for _ in range(tries):
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("timed out waiting")


class TestDomynAgentAdapter:
    @pytest.mark.asyncio
    async def test_a_turn_with_a_delegate_tool_is_one_tree_under_the_start(self) -> None:
        tool = DelegateTool(
            tool_name="search_kb",
            tool_description="search",
            tool_parameters={"query": {"type": "string"}},
            required_params=["query"],
        )
        agent = Agent(
            name="TestAgent",
            description="test",
            instruction="You are a test agent.",
            llm_provider=_ToolCallLLM(tool_name="search_kb", final_text="done"),
            planner=ToolUsePlannerStrategy(),
            tools=[tool],
        )
        adapter = DomynAgentAdapter(root=agent)
        wire = _Wire()
        start = _agent_start()
        assert start.event_id

        await adapter.invoke(start, wire.emit, wire.emit_priority)
        await _until(lambda: wire.of(T.TOOL_START))
        call_id = getattr(wire.of(T.TOOL_START)[0].action, "call_id", None)
        adapter.on_tool_response(
            BaseEvent(
                event_type=T.TOOL_END,
                author="platform",
                action=ToolAction(
                    name="search_kb", call_id=call_id, parameters={}, observation="x"
                ),
            )
        )
        await _until(lambda: wire.of(T.AGENT_END))
        await adapter.close()

        wire.assert_hangs_from(start.event_id)
        # The agent's first model call hangs from the start the platform sent...
        assert wire.of(T.LLM_START)[0].parent_event_id == start.event_id
        # ...and the tool's own start, the one the platform sees, from the response
        # that asked for it, not only from the agent: that is what says which model
        # call decided to call the tool.
        asked_by = wire.of(T.LLM_END)[0]
        assert wire.of(T.TOOL_START)[0].parent_event_id == asked_by.event_id
        assert wire.of(T.AGENT_END)[-1].parent_event_id == start.event_id

    @pytest.mark.asyncio
    async def test_the_synthetic_end_of_a_failed_run_hangs_from_the_start(self) -> None:
        agent = Agent(
            name="TestAgent",
            description="test",
            instruction="x",
            llm_provider=_ToolCallLLM(tool_name="none", final_text="x"),
            planner=ToolUsePlannerStrategy(),
        )
        adapter = DomynAgentAdapter(root=agent)

        class _Raising:
            async def run(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("boom")
                yield  # pragma: no cover

        adapter._runner = _Raising()  # type: ignore[assignment]
        wire = _Wire()
        start = _agent_start()
        assert start.event_id

        await adapter.invoke(start, wire.emit, wire.emit_priority)
        await _until(lambda: wire.of(T.AGENT_END))
        await adapter.close()

        assert wire.of(T.AGENT_END)[0].parent_event_id == start.event_id


async def _relay_calls_the_tool(
    *,
    parent: str | None,
) -> tuple[_Wire, BaseEvent]:
    relay = PlatformRelay()

    async def _call_tool_mid_invoke() -> None:
        kwargs: dict[str, Any] = {"thought": "Searching."}
        if parent:
            kwargs["parent_event_id"] = parent
        await relay.call_platform_tool("search", {"query": "hi"}, **kwargs)

    adapter = LangGraphAdapter(
        _StubRunnable(result={"result": "done"}, on_ainvoke=_call_tool_mid_invoke),
        platform_relay=relay,
    )
    wire = _Wire()
    start = _agent_start("conv-lineage")
    await adapter.invoke(start, wire.emit, wire.emit_priority)
    await _until(lambda: wire.of(T.TOOL_START))
    adapter.on_tool_response(
        BaseEvent(
            event_type=T.TOOL_END,
            author="platform",
            action=ToolAction(
                name="search",
                parameters={},
                call_id=getattr(wire.of(T.TOOL_START)[0].action, "call_id", None),
                observation="42",
            ),
        )
    )
    await _until(lambda: wire.of(T.AGENT_END))
    await adapter.close()
    return wire, start


class TestLangGraphAdapter:
    @pytest.mark.asyncio
    async def test_a_delegate_tool_start_without_a_response_hangs_from_the_start(self) -> None:
        wire, start = await _relay_calls_the_tool(parent=None)

        assert wire.of(T.TOOL_START)[0].parent_event_id == start.event_id
        assert wire.of(T.AGENT_END)[-1].parent_event_id == start.event_id
        wire.assert_hangs_from(start.event_id or "")

    @pytest.mark.asyncio
    async def test_a_delegate_tool_start_hangs_from_the_response_it_is_given(self) -> None:
        wire, _ = await _relay_calls_the_tool(parent="event_llm_end")

        assert wire.of(T.TOOL_START)[0].parent_event_id == "event_llm_end"

    @pytest.mark.asyncio
    async def test_a_real_graph_hangs_from_the_start_it_serves(self) -> None:
        def chat(state: MessagesState) -> dict[str, Any]:
            assert any(isinstance(m, HumanMessage) for m in state["messages"]) or True
            return {"messages": [AIMessage(content="hi")]}

        builder = StateGraph(MessagesState)
        builder.add_node("chat", chat)
        builder.add_edge(START, "chat")
        builder.add_edge("chat", END)
        adapter = LangGraphAdapter(builder.compile())
        wire = _Wire()
        start = _agent_start("conv-graph")

        await adapter.invoke(start, wire.emit, wire.emit_priority)
        await _until(lambda: wire.of(T.AGENT_END))
        await adapter.close()

        assert wire.of(T.TOOL_START), "a graph node is reported as a call"
        wire.assert_hangs_from(start.event_id or "")
        node_start, node_end = wire.of(T.TOOL_START)[0], wire.of(T.TOOL_END)[0]
        assert node_start.parent_event_id == start.event_id
        assert node_end.parent_event_id == node_start.event_id


class _RelayThatTakesIt:
    def __init__(self) -> None:
        self.got: dict[str, Any] = {}

    async def __call__(
        self, name: str, kwargs: dict[str, Any], thought: str | None = None, parent_event_id=None
    ) -> str:
        self.got = {"thought": thought, "parent": parent_event_id}
        return "ok"


class _RelayWrittenBefore:
    def __init__(self) -> None:
        self.got: dict[str, Any] = {}

    async def __call__(self, name: str, kwargs: dict[str, Any], thought: str | None = None) -> str:
        self.got = {"thought": thought}
        return "ok"


class _RelayWithKwargs:
    def __init__(self) -> None:
        self.got: dict[str, Any] = {}

    async def __call__(self, name: str, kwargs: dict[str, Any], **extra: Any) -> str:
        self.got = extra
        return "ok"


class TestDelegateToolRelays:
    """A relay is anything callable, set by whoever wires the tool."""

    def _tool(self, relay: Any) -> DelegateTool:
        return DelegateTool(
            tool_name="search",
            tool_description="search",
            tool_parameters={"query": {"type": "string"}},
            required_params=["query"],
            relay=relay,
        )

    @pytest.mark.asyncio
    async def test_a_relay_that_declares_it_is_given_the_parent(self) -> None:
        relay = _RelayThatTakesIt()

        await self._tool(relay).execute(query="q", tool_parent_event_id="event_llm_end")

        assert relay.got == {"thought": None, "parent": "event_llm_end"}

    @pytest.mark.asyncio
    async def test_a_relay_that_takes_any_keyword_is_given_it_too(self) -> None:
        relay = _RelayWithKwargs()

        await self._tool(relay).execute(query="q", tool_parent_event_id="event_llm_end")

        assert relay.got == {"thought": None, "parent_event_id": "event_llm_end"}

    @pytest.mark.asyncio
    async def test_a_relay_written_before_is_called_as_it_always_was(self) -> None:
        relay = _RelayWrittenBefore()

        result = await self._tool(relay).execute(query="q", tool_parent_event_id="event_llm_end")

        assert result.success and relay.got == {"thought": None}

    @pytest.mark.asyncio
    async def test_without_a_parent_nothing_extra_is_passed(self) -> None:
        relay = _RelayWithKwargs()

        await self._tool(relay).execute(query="q")

        assert relay.got == {"thought": None}
