"""`parent_event_id` on what the hermes gateway adapter puts on the wire.

Hermes runs the agent itself and reports to the platform what it does, so the
adapter builds every event from the AGENT_START of the turn (the root), pairs each
LLM and tool end with its start, and hangs a tool from the model response that
asked for it.
"""

import asyncio

from domyn.agents.core import BaseEvent, ExecutionEventType
from domyn.agents.integrations.hermes_platform_gateway.adapter import _build_session_key
from tests.integrations.hermes_platform_gateway.test_adapter_llm import _make_adapter

T = ExecutionEventType


def _sent(client) -> list[BaseEvent]:  # type: ignore[no-untyped-def]
    return [call.args[0] for call in client.send_event.await_args_list]


def _tool_start(adapter, call_id: str) -> None:  # type: ignore[no-untyped-def]
    asyncio.run(
        adapter.emit_visibility_tool_start(
            chat_id="conv-1", tool_name="read", args={}, thought=None, call_id=call_id
        )
    )


def _tool_end(adapter, call_id: str) -> None:  # type: ignore[no-untyped-def]
    asyncio.run(
        adapter.emit_visibility_tool_end(
            chat_id="conv-1", tool_name="read", call_id=call_id, observation="ok"
        )
    )


def _llm(adapter, call_id: str) -> None:  # type: ignore[no-untyped-def]
    asyncio.run(adapter.emit_llm_start(chat_id="conv-1", model="m", call_id=call_id))
    asyncio.run(
        adapter.emit_llm_end(chat_id="conv-1", model="m", call_id=call_id, assistant_response="x")
    )


def _turn_id(adapter) -> str:  # type: ignore[no-untyped-def]
    turn = adapter._turn_by_session[_build_session_key("chan-1", "conv-1")]
    return turn.event_id


def test_a_turn_is_one_tree_under_the_start_it_serves() -> None:
    adapter, client = _make_adapter()
    root = _turn_id(adapter)

    _llm(adapter, "l1")
    _tool_start(adapter, "t1")
    _tool_end(adapter, "t1")

    llm_start, llm_end, tool_start, tool_end = _sent(client)
    assert llm_start.parent_event_id == root
    assert llm_end.parent_event_id == llm_start.event_id
    # The tool hangs from the response that asked for it.
    assert tool_start.parent_event_id == llm_end.event_id
    assert tool_end.parent_event_id == tool_start.event_id


def test_the_tools_of_one_response_share_it_and_the_next_response_has_its_own() -> None:
    adapter, client = _make_adapter()

    _llm(adapter, "l1")
    _tool_start(adapter, "t1")
    _tool_start(adapter, "t2")
    _tool_end(adapter, "t2")
    _tool_end(adapter, "t1")
    _llm(adapter, "l2")
    _tool_start(adapter, "t3")

    events = _sent(client)
    first_end = next(e for e in events if e.event_type == T.LLM_END)
    second_end = [e for e in events if e.event_type == T.LLM_END][1]
    starts = [e for e in events if e.event_type == T.TOOL_START]
    assert [s.parent_event_id for s in starts] == [
        first_end.event_id,
        first_end.event_id,
        second_end.event_id,
    ]
    # Each end finds its own start although they end in the opposite order.
    ends = [e for e in events if e.event_type == T.TOOL_END]
    assert [e.parent_event_id for e in ends] == [starts[1].event_id, starts[0].event_id]


def test_a_tool_before_any_response_hangs_from_the_start() -> None:
    adapter, client = _make_adapter()

    _tool_start(adapter, "t1")

    assert _sent(client)[0].parent_event_id == _turn_id(adapter)


def test_an_end_whose_start_was_never_seen_hangs_from_the_start() -> None:
    adapter, client = _make_adapter()

    _tool_end(adapter, "never-started")

    assert _sent(client)[0].parent_event_id == _turn_id(adapter)


def test_a_failed_tool_points_to_its_start() -> None:
    adapter, client = _make_adapter()
    _tool_start(adapter, "t1")

    asyncio.run(
        adapter.emit_visibility_tool_error(
            chat_id="conv-1", tool_name="read", call_id="t1", error_message="boom"
        )
    )

    start, error = _sent(client)
    assert error.event_type == T.TOOL_ERROR
    assert error.parent_event_id == start.event_id


def test_it_keeps_nothing_of_a_call_that_ended() -> None:
    adapter, _ = _make_adapter()

    _llm(adapter, "l1")
    _tool_start(adapter, "t1")
    _tool_end(adapter, "t1")

    assert adapter._start_event_by_call == {}
