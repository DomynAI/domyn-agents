"""Which event each event descends from (`BaseEvent.parent_event_id`).

    AGENT_START ── LLM_START ── LLM_END ─┬─ TOOL_START ── TOOL_END
         │                               ├─ AGENT_CALL ── AGENT_START (sub-agent) ── …
         │                               └─ RESPONSE
         └─ AGENT_END

The runner stamps every event it passes, reading only the order they arrive in,
so the rule holds for every planner: an event descends from the latest event of a
given kind in the same agent run (`_PARENT_KIND`), a call's result from that call,
and anything else from the agent's own start. Runs are told apart by
`interaction_id`, which is what keeps agents running at the same time apart.

The index holds ids only. It is filled from the conversation's history when a run
starts: a run resumed after a question to the user finds there the call it answers.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable

from domyn.agents.core import BaseEvent
from domyn.agents.core import ExecutionEventType as T

# An event descends from the latest event of this kind in its agent run.
_PARENT_KIND = {
    T.LLM_END: T.LLM_START,
    T.RESPONSE_TOKEN: T.LLM_START,
    # What a model response produced.
    T.TOOL_START: T.LLM_END,
    T.AGENT_CALL: T.LLM_END,
    T.RESPONSE: T.LLM_END,
}
# A call, and what answers it: a result descends from its call, found by `call_id`.
# The runner closes a sub-agent that did not start like a tool that did not run.
_CALLS = {T.TOOL_START, T.AGENT_CALL}
_RESULTS = {T.TOOL_END, T.TOOL_ERROR, T.TOOL_NEEDS_FEEDBACK, T.TOOL_UPDATE}
# Sent in, not done by an agent, and an agent's start: no parent from here (a
# sub-agent's start gets its call from whoever builds it).
_UNPARENTED = {
    T.STARTED,
    T.USER_INPUT,
    T.TOOL_FEEDBACK,
    T.AGENT_FEEDBACK,
    T.COMPACTION_REQUESTED,
    T.EXTERNAL_PART,
    T.AGENT_START,
}


def _call_id(event: BaseEvent) -> str | None:
    call_id = getattr(event.action, "call_id", None)
    return call_id if isinstance(call_id, str) and call_id else None


class EventLineage:
    """The latest event of each kind, and each call, per agent run."""

    def __init__(self) -> None:
        # (interaction_id, kind or call_id) -> event_id. A call id is the provider's
        # and repeats across responses (`call_0`), so it is only meaningful inside
        # the run that made the call, where a result always follows its own call.
        self._latest: dict[tuple[str, Hashable], str] = {}
        self.loaded = False

    def load(self, history: Iterable[BaseEvent]) -> None:
        for event in history:
            self.record(event)
        self.loaded = True

    def record(self, event: BaseEvent) -> None:
        run, event_id, kind = event.interaction_id, event.event_id, event.event_type
        if not run or not event_id:
            return
        if kind in (T.AGENT_START, T.LLM_START, T.LLM_END):
            self._latest[(run, kind)] = event_id
        if kind in _CALLS and (call_id := _call_id(event)):
            self._latest[(run, call_id)] = event_id

    def parent_of(self, event: BaseEvent) -> str | None:
        """Its parent, else its agent's start; `None` for what has no agent."""
        run, kind = event.interaction_id, event.event_type
        if not run or kind in _UNPARENTED:
            return None
        key = _call_id(event) if kind in _RESULTS else _PARENT_KIND.get(kind)
        return self._latest.get((run, key)) or self._latest.get((run, T.AGENT_START))
