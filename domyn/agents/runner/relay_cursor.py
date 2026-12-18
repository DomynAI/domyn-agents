"""Where each delegated agent's relay channel resumes, across delegations.

The relay keeps one log per channel, deterministic per (conversation, agent), so every
turn of a conversation and every delegation to that agent shares it. On a connection
it replays what the log holds after the resume cursor, and its whole retained window
when there is no cursor or one it does not know. A transport rebuilt for each request
used to open every delegation without a cursor: a second delegation to the same agent
in one turn read the first one's events back as its own, its tool call again (behind
a second approval card when gated) and its answer.

Two things keep them apart, both kept in ``context.state`` so they outlive the
transport (a service builds one for every request, and only the conversation's state
survives a resume):

* ``RelayCursor`` — the id of the last event read on the channel, sent on every
  connection, the first one of a delegation included. Only an event parsed off the
  wire moves it: one the transport makes up (a timeout) has an id the relay does not
  know, which it would answer with the whole window. An event already read never
  moves it back.
* ``earlier_request`` — what the cursor still lets through of the delegation before
  this one. Many producers close a run with a final RESPONSE and then an AGENT_END
  (LangGraph always, a native agent that does not stream); the transport stops at the
  first, so the cursor stops there and the next delegation's replay starts with the
  AGENT_END. An event naming the earlier request, by ``parent_event_id`` (producers
  from 0.5.5) or by ``interaction_id`` (LangGraph), is dropped.

What neither covers: a native agent before 0.5.5 that does not stream closes with an AGENT_END
naming nothing of ours, so its last answer still reaches the next delegation; and two
copies of one agent running at the same time share the channel, the cursor and the
record, and are told apart by none of them.

Both keys are the runner's, never a tool's: listed in ``RUNNER_STATE_KEYS``
(`core/tool_context.py`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from domyn.agents.core import BaseEvent, ExecutionEventType, InteractionContext

# Key of ``context.state``: per delegated agent, the id of the last event read from
# its channel.
RELAY_CURSORS_KEY = "relay_cursors"

# Key of ``context.state``: per delegated agent, the ids of the request that started
# the delegation in progress (``current``) and of the one before it (``previous``).
RELAY_REQUESTS_KEY = "relay_requests"

# What an event id must look like to be sent back as a header. It comes from whoever
# produced the event, and a stored cursor is sent on every later connection to that
# agent in the conversation: one httpx cannot encode (non-ASCII), a header cannot hold
# (CR/LF) or a server refuses (too long) would fail every one of them.
_CURSOR_PATTERN = re.compile(r"[!-~]{1,256}")


class RelayCursor:
    """Where one delegation's connections to the relay resume.

    ``read`` starts with what the delegation has already seen (its own requests, its
    history): the relay is at-least-once, and an older event delivered again would
    move the cursor back, so the next delegation would be replayed events already
    behind it.
    """

    def __init__(self, context: InteractionContext, agent_name: str, read: set[str]) -> None:
        self._context = context
        self._agent_name = agent_name
        self._read = set(read)

    @property
    def value(self) -> str | None:
        """The id to send as the resume cursor, if any."""
        cursors = self._context.state.get(RELAY_CURSORS_KEY)
        if not isinstance(cursors, dict):
            return None
        cursor = cursors.get(self._agent_name)
        if isinstance(cursor, str) and _CURSOR_PATTERN.fullmatch(cursor):
            return cursor
        return None

    def advance(self, event: BaseEvent) -> None:
        """Move the cursor to *event*, just read off the wire.

        Call it only for an event parsed off the wire. An event already read, or whose
        id could not be sent as a header, leaves the cursor where it is.
        """
        event_id = event.event_id
        if not event_id or event_id in self._read:
            return
        self._read.add(event_id)
        if not _CURSOR_PATTERN.fullmatch(event_id):
            return
        cursors = self._context.state.get(RELAY_CURSORS_KEY)
        if not isinstance(cursors, dict):
            cursors = {}
            self._context.state[RELAY_CURSORS_KEY] = cursors
        cursors[self._agent_name] = event_id


@dataclass(frozen=True)
class EarlierRequest:
    """The ids of the request that started the delegation before the current one."""

    event_id: str | None
    interaction_id: str | None

    @classmethod
    def read(cls, stored: Any, current: Any = None) -> EarlierRequest | None:
        """The earlier request as stored, without any id the *current* one has too.

        Two requests can share an id: a ``DelegateAgent`` at the root whose turn
        stopped on a question keeps its interaction while it waits, so a new message
        starts the next request in the same one. An id they share names this
        delegation as much as the earlier one, and would drop all of its events.
        """
        if not isinstance(stored, dict):
            return None
        now = current if isinstance(current, dict) else {}

        def own(key: str) -> str | None:
            value = stored.get(key)
            if not isinstance(value, str) or not value or value == now.get(key):
                return None
            return value

        request = cls(event_id=own("event_id"), interaction_id=own("interaction_id"))
        return request if request.event_id or request.interaction_id else None

    def is_named_by(self, event: BaseEvent) -> bool:
        """Whether *event* says it belongs to this request."""
        if self.event_id and event.parent_event_id == self.event_id:
            return True
        return bool(self.interaction_id and event.interaction_id == self.interaction_id)


def earlier_request(
    context: InteractionContext, agent_name: str, outbound: BaseEvent | None
) -> EarlierRequest | None:
    """The request of the delegation to *agent_name* before this one, if known.

    When *outbound* starts a delegation (an AGENT_START) it becomes the current request
    and the one it replaces becomes the earlier one; anything else (the result that
    resumes a paused delegation) continues the current delegation and changes nothing.
    """
    requests = context.state.get(RELAY_REQUESTS_KEY)
    if not isinstance(requests, dict):
        requests = {}
    entry = requests.get(agent_name)
    if not isinstance(entry, dict):
        entry = {}
    current = entry.get("current")
    if (
        outbound is not None
        and outbound.event_type == ExecutionEventType.AGENT_START
        and not (isinstance(current, dict) and current.get("event_id") == outbound.event_id)
    ):
        entry = {
            "current": {"event_id": outbound.event_id, "interaction_id": outbound.interaction_id},
            "previous": current,
        }
        requests[agent_name] = entry
        context.state[RELAY_REQUESTS_KEY] = requests
    return EarlierRequest.read(entry.get("previous"), current=entry.get("current"))
