"""The run_config a delegating agent forwards reaches a served LangGraph graph.

A ``DelegateAgent`` with ``visibility: trusted`` sends its caller's run_config beside the
event. ``LangGraphAdapter`` hands the graph a copy as ``config["configurable"]["run_config"]``,
so a node and a tool taking a ``RunnableConfig`` read it, while the checkpoint, the run
metadata the callbacks see and the events sent back never hold it.
"""

import asyncio
import uuid
from typing import Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from domyn.agents.adapters import LangGraphAdapter
from domyn.agents.core import BaseEvent, ExecutionEventType

TOKEN = "push-token-7f3a"


class _RecordingRunnable:
    """Stands in for a compiled graph and keeps the config it was given."""

    def __init__(self) -> None:
        self.config: dict[str, Any] | None = None

    async def ainvoke(self, input_data: Any, config: dict[str, Any] | None = None) -> Any:
        self.config = config
        return {"result": "ok"}


def _agent_start(conversation_id: str = "conv-1") -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.AGENT_START,
        author="platform",
        event_id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        turn_id="turn-1",
        interaction_id="interaction-1",
    )


async def _run(
    adapter: LangGraphAdapter, run_config: dict[str, Any] | None, **kwargs: Any
) -> list[BaseEvent]:
    """Invoke once and return every event emitted, once the AGENT_END is out."""
    events: list[BaseEvent] = []
    done = asyncio.Event()

    async def emit(e: BaseEvent) -> None:
        events.append(e)

    async def emit_priority(e: BaseEvent) -> None:
        events.append(e)
        if e.event_type == ExecutionEventType.AGENT_END:
            done.set()

    if run_config is None:
        await adapter.invoke(_agent_start(**kwargs), emit, emit_priority)
    else:
        await adapter.invoke(_agent_start(**kwargs), emit, emit_priority, run_config=run_config)
    await asyncio.wait_for(done.wait(), timeout=5)
    return events


@pytest.mark.asyncio
async def test_the_graph_config_carries_the_forwarded_run_config() -> None:
    runnable = _RecordingRunnable()
    adapter = LangGraphAdapter(runnable)
    forwarded = {"push_token": TOKEN}

    await _run(adapter, forwarded, conversation_id="conv-42")

    assert runnable.config is not None
    configurable = runnable.config["configurable"]
    assert configurable["run_config"] == forwarded
    assert configurable["run_config"] is not forwarded
    assert configurable["thread_id"] == "conv-42"
    assert TOKEN not in repr(runnable.config["metadata"])
    await adapter.close()


@pytest.mark.asyncio
async def test_a_turn_without_one_gets_an_empty_run_config() -> None:
    runnable = _RecordingRunnable()
    adapter = LangGraphAdapter(runnable)

    await _run(adapter, None)

    assert runnable.config is not None
    assert runnable.config["configurable"]["run_config"] == {}
    await adapter.close()


class _State(TypedDict):
    question: str
    answer: str


@pytest.mark.asyncio
async def test_a_node_and_a_tool_read_it_and_nothing_stores_it() -> None:
    seen: list[tuple[str, Any]] = []

    @tool
    def notify(message: str, config: RunnableConfig) -> str:
        """Send a push notification."""
        seen.append(("tool", config["configurable"]["run_config"].get("push_token")))
        return "sent"

    def node(state: _State, config: RunnableConfig) -> _State:
        seen.append(("node", config["configurable"]["run_config"].get("push_token")))
        return {"question": state["question"], "answer": notify.invoke({"message": "hi"})}

    builder = StateGraph(_State)
    builder.add_node("node", node)
    builder.add_edge(START, "node")
    builder.add_edge("node", END)
    saver = InMemorySaver()
    graph = builder.compile(checkpointer=saver)

    adapter = LangGraphAdapter(
        graph, input_mapper=lambda d: _State(question=d.get("task", ""), answer="")
    )
    events = await _run(adapter, {"push_token": TOKEN}, conversation_id="conv-graph")

    assert seen == [("node", TOKEN), ("tool", TOKEN)]
    ends = [e for e in events if e.event_type == ExecutionEventType.AGENT_END]
    assert ends and ends[0].error_code is None
    assert all(TOKEN not in e.model_dump_json() for e in events)
    stored = list(saver.list({"configurable": {"thread_id": "conv-graph"}}))
    assert stored
    assert all(TOKEN not in repr((c.checkpoint, c.metadata, c.pending_writes)) for c in stored)
    await adapter.close()
