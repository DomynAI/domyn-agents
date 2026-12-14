"""A status message in a chat: one message listing the labelled steps of a turn as they
start, ticking those done, edited in place rather than sent again. Used by the channels
that can edit a message they sent (Telegram, Slack); each sends and edits it its own way.

``progress`` maps the name of a tool (its ``TOOL_START``) or of a sub-agent (its
``AGENT_START``) to the label shown; anything without a label is not shown. The message
appears at the first labelled step and ends saying the work is done, waits for an
approval (and goes on in the same message once answered), or stopped.
"""

from collections.abc import Mapping
from typing import Any

from domyn.agents.core import BaseEvent, ExecutionEventType

DONE = "Done."
STOPPED = "Stopped."
WAITING = "Waiting for your approval."


class StatusMessage:
    """A conversation's status message: the steps started so far, and how the turn ended.
    ``message_id`` is whatever the channel needs to edit it (an id, a timestamp)."""

    def __init__(self) -> None:
        self.steps: list[str] = []
        self.message_id: Any = None
        self.shown = ""
        self.ending: tuple[str, bool] | None = None

    def text(self) -> str:
        lines = ["Working on it…"] if self.ending is None else [self.ending[0]]
        for i, step in enumerate(self.steps):
            last = i == len(self.steps) - 1
            if self.ending is None:
                mark = "⏳" if last else "✅"
            else:
                mark = "❌" if last and self.ending[1] else "✅"
            lines.append(f"{mark} {step}")
        return "\n".join(lines)

    def changed(self) -> bool:
        """Whether its text differs from what the chat shows."""
        return self.text() != self.shown


class Progress:
    """The status messages of a channel's conversations, from the ``progress`` labels."""

    def __init__(self, labels: Mapping[str, str] | None) -> None:
        self.labels = dict(labels or {})
        self._status: dict[str, StatusMessage] = {}

    def label(self, event: BaseEvent) -> str | None:
        """The label of the step an event starts, or None for one not shown."""
        if event.event_type == ExecutionEventType.TOOL_START:
            return self.labels.get(str(getattr(event.action, "name", None)))
        if event.event_type == ExecutionEventType.AGENT_START:
            return self.labels.get(event.author)
        return None

    def started(self, conversation_id: str, label: str) -> StatusMessage | None:
        """A labelled step started: the status message to show, or None when it is the
        step already running (a tool called twice)."""
        status = self._status.setdefault(conversation_id, StatusMessage())
        if status.steps and status.steps[-1] == label:
            return None
        status.steps.append(label)
        return status

    def ended(
        self, conversation_id: str, outcome: str, failed: bool = False, keep: bool = False
    ) -> StatusMessage | None:
        """The turn ended: the status message to show with its outcome, or None when the
        chat has none. ``keep`` keeps it for the turn an approval resumes."""
        status = (
            self._status.get(conversation_id) if keep else self._status.pop(conversation_id, None)
        )
        if status is None or status.message_id is None:
            return None
        status.ending = (outcome, failed)
        return status

    def turn_starts(self, conversation_id: str, resumes: bool = False) -> None:
        """A turn starts: after an approval (``resumes``) the status message goes on;
        a new message starts another."""
        status = self._status.get(conversation_id)
        if resumes and status is not None:
            status.ending = None
        else:
            self._status.pop(conversation_id, None)


def valid_labels(progress: object) -> bool:
    """Whether a ``progress`` setting maps names to labels."""
    return isinstance(progress, Mapping) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in progress.items()
    )
