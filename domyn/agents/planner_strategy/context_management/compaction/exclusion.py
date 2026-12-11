"""Messages no request can carry: left out, with a note in their place
(``OversizeGuard``)."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from domyn.agents.llm.base import LLMMessage
from domyn.agents.llm.context_window import has_assumed_window, window_is_lower_bound
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.estimation import TokenEstimator
from domyn.agents.planner_strategy.context_management.compaction.messages import is_request
from domyn.agents.planner_strategy.context_management.compaction.state import (
    read_record,
    record_exclusion,
)
from domyn.agents.planner_strategy.context_management.compaction.window import context_window_of


def with_exclusion_notes(messages: list[LLMMessage], excluded: dict[str, int]) -> list[LLMMessage]:
    """``messages`` with each one in ``excluded`` replaced by a line saying it was not sent."""
    out: list[LLMMessage] = []
    for message in messages:
        tokens = excluded.get(message.source_event_id or "")
        if tokens is None:
            out.append(message)
            continue
        text = (
            f"[A message was here, about {tokens:,} tokens long. It did not fit "
            "the model's context window, so it was not sent: only this note is left of it.]"
        )
        out.append(message.model_copy(update={"content": text}))
    return out


REQUEST_TOO_LONG = "RequestTooLong"
"""``error_code`` of a turn ended because its request does not fit the window: it was
excluded from the conversation (``OversizeGuard.exclude``)."""

CONVERSATION_TOO_LONG = "ConversationTooLong"
"""``error_code`` of a turn ended because the conversation no longer fits the window
and cannot be shortened further."""


def current_request_id(
    messages: list[LLMMessage], own_requests: set[str] | None = None
) -> str | None:
    """The event id of the last request in ``messages``, the one the turn answers. With
    ``own_requests``, only a request from one of those events: a sub-agent's report
    reaches a caller without STOP as a user message too."""
    requests = [
        m
        for m in messages
        if is_request(m) and (own_requests is None or m.source_event_id in own_requests)
    ]
    return requests[-1].source_event_id if requests else None


class ExclusionKind(StrEnum):
    """What leaving messages out means for the turn."""

    EARLIER_MESSAGES = "earlier_messages"
    """Earlier messages were left out, and the turn goes on."""
    REQUEST_TOO_LONG = "request_too_long"
    """The current request alone is estimated over the window: left out, the turn ends
    with ``RequestTooLong``, quoting its size."""
    REQUEST_PRESUMED_TOO_LONG = "request_presumed_too_long"
    """The provider rejected the request, no message is estimated over the window and
    nothing else could be shortened: the current request, over half of what was
    rejected, is left out and the turn ends with ``RequestTooLong``."""
    CONVERSATION_TOO_LONG = "conversation_too_long"
    """The provider rejected the request and nothing could be left out: the turn ends
    with ``ConversationTooLong``."""


class Exclusion(BaseModel):
    """What ``OversizeGuard`` left out; the coordinator says so with an event."""

    kind: ExclusionKind
    excluded: dict[str, int] = Field(default_factory=dict)
    """The messages left out, by event id, with their estimated tokens."""
    request_tokens: int | None = None
    """The current request's estimated tokens, for ``REQUEST_TOO_LONG``."""
    window: int | None = None
    """The window to quote for ``REQUEST_TOO_LONG``; ``None`` when it is no fact about the
    model."""


class OversizeGuard:
    """Finds the messages no request can carry and leaves them out, recording them so
    every later request does too (``with_exclusion_notes``). Returns values, never
    events."""

    def __init__(self, estimator: TokenEstimator, active: bool) -> None:
        self.estimator = estimator
        self.active = active

    def oversized(
        self,
        messages: list[LLMMessage],
        agent: Any,
        tool_defs: list[dict[str, Any]] | None = None,
        turn_context: list[LLMMessage] | None = None,
        window: int | None = None,
        window_stated: bool = True,
        include_assumed: bool = False,
    ) -> dict[str, int]:
        """The requests over ``window``, by event id, with their estimated tokens (no
        correction); without ``window``, over twice the agent's context window unless
        that window is assumed, which a rejection decides on (counted all the same with
        ``include_assumed``). Each is counted together with what every request carries
        (system prompt, turn context, tool definitions) when ``window_stated``; alone
        when ``window`` is half a rejected request, which already holds all that."""
        context_window = window
        limit = window
        if window is None and (
            include_assumed or not has_assumed_window(getattr(agent, "llm_provider", None))
        ):
            context_window = context_window_of(agent)
            if context_window is not None:
                # The estimate counts prose at up to about twice its tokens: only past
                # twice the window is a message surely over it.
                limit = 2 * context_window
        if not self.active or limit is None or context_window is None:
            return {}
        fixed = 0
        if window_stated:
            fixed += int(
                self.estimator.estimate_messages([m for m in messages if m.role == "system"])
            )
            fixed += int(self.estimator.estimate_messages(turn_context or []))
            fixed += int(self.estimator.estimate_tool_definitions(tool_defs or []))
            # Over the window by themselves: no message is to blame.
            if fixed >= context_window:
                return {}
        found: dict[str, int] = {}
        for message in messages:
            if not message.source_event_id or not is_request(message):
                continue
            tokens = int(self.estimator.estimate_messages([message]))
            if fixed + tokens > limit:
                found[message.source_event_id] = tokens
        return found

    def waits_for_rejection(
        self,
        messages: list[LLMMessage],
        agent: Any,
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
        over_cap: bool = False,
    ) -> bool:
        """Whether compaction waits for a rejection to say where an assumed window is:
        for a request a declared window of its size would refuse, or once the window is
        a lower bound (`window_is_lower_bound`). A request over ``max_context_tokens``
        (``over_cap``) is compacted all the same: the cap is a choice, not a guess."""
        provider = getattr(agent, "llm_provider", None)
        if not has_assumed_window(provider) or over_cap:
            return False
        return window_is_lower_bound(provider) or bool(
            self.oversized(messages, agent, tool_defs, turn_context, include_assumed=True)
        )

    def exclude_oversized(
        self,
        messages: list[LLMMessage],
        agent: Any,
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
        state: dict[str, Any] | None,
        key: str,
        window: int | None = None,
        window_stated: bool = True,
        own_requests: set[str] | None = None,
    ) -> tuple[list[LLMMessage], Exclusion | None]:
        """Leave out the ``oversized`` requests and return the messages without them,
        with what was done (``None`` when none is over): ``REQUEST_TOO_LONG`` when the
        agent's current request is among them (see ``own_requests``), ``EARLIER_MESSAGES``
        otherwise. The window is quoted only when stated."""
        oversized = self.oversized(messages, agent, tool_defs, turn_context, window, window_stated)
        # Already a note: excluded again, nothing would change and the retry would loop.
        done = read_record(state, key).excluded
        oversized = {k: v for k, v in oversized.items() if k not in done}
        if not oversized:
            return messages, None
        messages = self.exclude(messages, oversized, state, key)
        current = current_request_id(messages, own_requests)
        if current in oversized:
            window = window or context_window_of(agent)
            return messages, Exclusion(
                kind=ExclusionKind.REQUEST_TOO_LONG,
                excluded=oversized,
                request_tokens=oversized[current],
                window=window if window_stated else None,
            )
        return messages, Exclusion(kind=ExclusionKind.EARLIER_MESSAGES, excluded=oversized)

    def exclude_last(
        self,
        conversation: list[LLMMessage],
        state: dict[str, Any] | None,
        key: str,
        rejected_tokens: int,
        own_requests: set[str] | None = None,
    ) -> Exclusion:
        """For a rejected request nothing could shorten: when the last message is a
        request over half the rejected one (``rejected_tokens``, estimated), it is left
        out: ``REQUEST_PRESUMED_TOO_LONG`` if it is the agent's current request
        (``own_requests``), ``EARLIER_MESSAGES`` otherwise. Else ``CONVERSATION_TOO_LONG``:
        a smaller message is not to blame."""
        last = conversation[-1] if conversation else None
        tokens = int(self.estimator.estimate_messages([last])) if last is not None else 0
        if (
            last is not None
            and last.source_event_id
            and is_request(last)
            and tokens > rejected_tokens // 2
            # Already a note: excluded again, nothing would change and the retry would loop.
            and last.source_event_id not in read_record(state, key).excluded
        ):
            excluded = {last.source_event_id: tokens}
            self.exclude(conversation, excluded, state, key)
            # A sub-agent's report, say: the request goes again without it.
            if last.source_event_id != current_request_id(conversation, own_requests):
                return Exclusion(kind=ExclusionKind.EARLIER_MESSAGES, excluded=excluded)
            return Exclusion(kind=ExclusionKind.REQUEST_PRESUMED_TOO_LONG, excluded=excluded)
        return Exclusion(kind=ExclusionKind.CONVERSATION_TOO_LONG)

    def exclude(
        self,
        messages: list[LLMMessage],
        excluded: dict[str, int],
        state: dict[str, Any] | None,
        key: str,
    ) -> list[LLMMessage]:
        """Record ``excluded`` for ``key`` and return ``messages`` without their text:
        every later request replays it (``Compactor.replay``). The measured correction
        is retired with the change, as for any change to the record not made by
        ``Compactor.run``."""
        record_exclusion(state, key, excluded)
        get_logger().info(f"{len(excluded)} message(s) too long for the window excluded")
        return with_exclusion_notes(messages, excluded)
