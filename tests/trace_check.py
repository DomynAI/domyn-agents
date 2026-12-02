"""What every trace must satisfy about `parent_event_id`, whoever produced it.

Applied to every `Runner.run` of the suite by the autouse fixture in
`tests/conftest.py`, so every flow already tested (hooks, steering, cancellation,
delegates, channels, the CLI) has its trace checked too; the tree tests use it as
well, and pin the exact shape on top.
"""

from __future__ import annotations

from collections.abc import Iterable

from domyn.agents.core import BaseEvent
from domyn.agents.core import ExecutionEventType as T

# The kind of event each kind descends from. A call's result descends from that
# call (a tool's or a sub-agent's that did not start), anything else in the same
# agent run, except a sub-agent's start, which descends from its caller's call.
EXPECTED_PARENT = {
    T.LLM_START: {T.AGENT_START},
    T.LLM_END: {T.LLM_START},
    T.TOOL_START: {T.LLM_END},
    T.AGENT_CALL: {T.LLM_END},
    T.RESPONSE: {T.LLM_END},
    T.TOOL_END: {T.TOOL_START, T.AGENT_CALL},
    T.TOOL_ERROR: {T.TOOL_START, T.AGENT_CALL},
    T.TOOL_NEEDS_FEEDBACK: {T.TOOL_START},
    T.AGENT_END: {T.AGENT_START},
    T.AGENT_START: {T.AGENT_CALL},
}
_RESULTS = {T.TOOL_END, T.TOOL_ERROR, T.TOOL_NEEDS_FEEDBACK}


def _call_id(event: BaseEvent) -> object:
    return getattr(event.action, "call_id", None)


def _wrong_kind(event: BaseEvent, parent: BaseEvent, before: list[BaseEvent]) -> str | None:
    expected = EXPECTED_PARENT.get(event.event_type)
    if expected is None:
        return None

    def fits(candidate: BaseEvent) -> bool:
        if candidate.event_type not in expected:
            return False
        if event.event_type == T.AGENT_START:
            return getattr(candidate.action, "name", None) == event.author
        if candidate.interaction_id != event.interaction_id:
            return False
        return event.event_type not in _RESULTS or _call_id(candidate) == _call_id(event)

    if fits(parent):
        return None
    # The rule's last resort: the agent's own start, when nothing that fits came first.
    if (
        parent.event_type == T.AGENT_START
        and parent.interaction_id == event.interaction_id
        and not any(fits(c) for c in before)
    ):
        return None
    return f"should descend from a {'/'.join(sorted(t.name for t in expected))}"


def problems(events: Iterable[BaseEvent], stored: Iterable[BaseEvent] = ()) -> list[str]:
    """What is wrong with the parents of `events`, one line each (empty when none).

    `stored` is what the conversation already held: a run resumed after a question
    points into the run that asked it. A parent may come after its child in the
    stream: an `on_agent_event` hook runs on an AGENT_START before it is emitted.
    """
    events = list(events)
    own = {e.event_id for e in events}
    seen: list[BaseEvent] = [e for e in stored if e.event_id and e.event_id not in own]
    known = {e.event_id: e for e in [*seen, *events] if e.event_id}
    found: list[str] = []
    for event in events:
        name = f"{event.event_type.name} {event.author}"
        parent = known.get(event.parent_event_id) if event.parent_event_id else None
        if event.parent_event_id is None:
            pass
        elif parent is None:
            found.append(f"{name} points to an event that is not in the conversation")
        elif parent.conversation_id and parent.conversation_id != event.conversation_id:
            found.append(f"{name} points to an event of another conversation")
        elif _in_a_cycle(event, known):
            found.append(f"{name} is in a cycle of parents")
        elif problem := _wrong_kind(event, parent, seen):
            found.append(f"{name} {problem}, not a {parent.event_type.name}")
        seen.append(event)
    return found


def _in_a_cycle(event: BaseEvent, known: dict[str | None, BaseEvent]) -> bool:
    visited: set[str | None] = set()
    cursor: BaseEvent | None = event
    while cursor is not None:
        if cursor.event_id in visited:
            return True
        visited.add(cursor.event_id)
        cursor = known.get(cursor.parent_event_id) if cursor.parent_event_id else None
    return False
