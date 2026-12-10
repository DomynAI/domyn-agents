"""Splitting a conversation into a head, a middle to compact and a tail kept
verbatim."""

from dataclasses import dataclass

from pydantic import BaseModel

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.estimation import TokenEstimator
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    _carries_tool_calls,
    _is_request,
    _is_tool_result,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy


@dataclass(frozen=True)
class Split:
    """Protected head, compressible middle, verbatim tail."""

    head: list[LLMMessage]
    middle: list[LLMMessage]
    tail: list[LLMMessage]

    @property
    def has_middle(self) -> bool:
        return bool(self.middle)


class TokenBudgetSplitter(BaseModel):
    """Splits by walking backwards from the end until the budget runs out.

    One constraint dominates all the others: **never cut between a tool call and
    its result**. A model handed the result of a call it cannot see, or a call
    whose result has vanished, receives a malformed conversation — and providers
    reject it.
    """

    def split(
        self,
        messages: list[LLMMessage],
        *,
        policy: CompactionPolicy,
        estimator: TokenEstimator,
        keep_recent_tokens: int | None = None,
    ) -> Split:
        """``keep_recent_tokens`` replaces the policy's tail budget: what a
        strategy passes once it knows the window (``Budget.tail_tokens``)."""
        if not messages:
            return Split([], [], [])

        if keep_recent_tokens is None:
            keep_recent_tokens = policy.keep_recent_tokens
        head_size = self._head_size(messages, policy, estimator, keep_recent_tokens)
        head = messages[:head_size]
        rest = messages[head_size:]
        if not rest:
            return Split(head, [], [])

        cut = self._cut_point(rest, estimator=estimator, keep_recent_tokens=keep_recent_tokens)
        return Split(head, rest[:cut], rest[cut:])

    # --- internals --------------------------------------------------------

    @staticmethod
    def _head_size(
        messages: list[LLMMessage],
        policy: CompactionPolicy,
        estimator: TokenEstimator,
        keep_recent_tokens: int,
    ) -> int:
        """The system prompt plus the first ``protect_first_n``, up to one larger than the
        tail: a first message that size is no framing, and is left to the summary."""
        size = 1 if messages and messages[0].role == "system" else 0
        for message in messages[size : size + policy.protect_first_n]:
            if estimator.estimate_messages([message]) > keep_recent_tokens:
                break
            size += 1
        return size

    def _cut_point(
        self,
        rest: list[LLMMessage],
        *,
        estimator: TokenEstimator,
        keep_recent_tokens: int,
    ) -> int:
        """Index in ``rest`` where the tail begins: by budget alone.

        The last request is protected where it can be lost — from the summary
        (`TwoPhaseCompaction`); pruning only ever shortens tool output — and not
        by stretching the tail back to it. That stretch put every output of a
        long turn in the tail, and compaction found nothing to do exactly when
        one turn had filled the window.

        Only the last message may be a request larger than the whole tail: an older one
        that size (a pasted document) kept here could never be summarized, and every
        later request carried it whole.
        """
        spent = 0
        cut = len(rest)
        for index in range(len(rest) - 1, -1, -1):
            # Checked before consuming: the message that crosses the budget is kept.
            if spent > keep_recent_tokens:
                break
            size = estimator.estimate_messages([rest[index]])
            if index < len(rest) - 1 and size > keep_recent_tokens and _is_request(rest[index]):
                break
            spent += size
            cut = index
        return self._retreat_off_tool_boundary(rest, cut)

    @staticmethod
    def _retreat_off_tool_boundary(rest: list[LLMMessage], cut: int) -> int:
        """Retreat until the boundary no longer splits a call from its result.

        The cut lands badly in two ways: the tail starts with a result (its call
        would be in the middle), or the middle ends with a call (its result would
        be in the tail). Either way we retreat, pulling more into the tail:
        keeping too much always beats sending a malformed conversation.
        """
        while 0 < cut < len(rest) and (
            _is_tool_result(rest[cut]) or _carries_tool_calls(rest[cut - 1])
        ):
            cut -= 1
        return cut
