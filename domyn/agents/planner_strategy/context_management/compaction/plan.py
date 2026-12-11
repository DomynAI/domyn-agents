"""What a compaction is asked to reach (``Budget``, ``CompactionPlan``) and what
it did (``CompactionOutcome``)."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.counts import rescale
from domyn.agents.planner_strategy.context_management.compaction.state import SummarySpan
from domyn.agents.planner_strategy.context_management.compaction.window import compaction_threshold


class Budget(BaseModel):
    """Everything needed to decide, computed once by the caller."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    context_window: int
    reserve_tokens: int
    current_tokens: int
    """The whole request: conversation, turn context and tool definitions, with the
    correction measured on them."""
    fixed_tokens: int = 0
    """The part of ``current_tokens`` no compaction can reduce: tool definitions and the
    context injected for this turn, as estimated. Counted, never touched."""
    message_tokens: int = 0
    """The conversation, as estimated: what a compaction can shorten."""
    correction_tokens: int = 0
    """The provider's count of the last request minus our estimate of it
    (``ContextMeter.observe``), included in ``current_tokens``. It belongs to the text it
    was measured on, so a compaction that drops some of that text drops its share of it
    (``tokens_for``)."""
    correction_base_tokens: int = 0
    """Our estimate of the text the correction was measured on."""
    threshold_floor_tokens: int = 0
    """The least the threshold may be: a tenth of the model's window
    (``threshold_floor``), none on the stand-in window a rejection is measured against,
    whose threshold is half the request whatever the reserve."""
    max_context_tokens: int | None = None
    """The most the threshold may be (``CompactionPolicy.max_context_tokens``)."""
    target_tokens: int | None = None
    """The size the model is asked to keep the request under, when the strategy lets it
    compact and leaves ``CompactionPolicy.max_context_tokens`` out of the threshold
    (``CompactionStrategy.caps_threshold``). Read by the usage line only."""
    estimator: Any

    @property
    def threshold_tokens(self) -> int:
        return compaction_threshold(
            self.context_window,
            self.reserve_tokens,
            self.threshold_floor_tokens,
            self.max_context_tokens,
        )

    @property
    def over_threshold(self) -> bool:
        return self.current_tokens > self.threshold_tokens

    @property
    def over_cap(self) -> bool:
        """Over ``max_context_tokens``, which compacts whatever the window."""
        return self.max_context_tokens is not None and self.current_tokens > self.max_context_tokens

    def tokens_for(self, messages: list[LLMMessage]) -> int:
        """The whole request built on ``messages`` instead: estimated, plus the share of
        the correction that belongs to the text they kept. ``current_tokens`` on the
        conversation measured, and the number the next request starts from (the count
        is carried over the compaction, see ``Compactor.persist``)."""
        conversation = int(self.estimator.estimate_messages(messages))
        correction, _ = rescale(
            self.correction_tokens,
            self.correction_base_tokens,
            self.message_tokens - conversation,
        )
        return conversation + self.fixed_tokens + correction

    def fits(self, messages: list[LLMMessage]) -> bool:
        """Whether a request built on ``messages`` would be under the threshold."""
        return self.tokens_for(messages) <= self.threshold_tokens

    def tail_tokens(self, keep_recent_tokens: int) -> int:
        """How much recent conversation a compaction keeps verbatim, in estimated tokens.

        At most half the room the conversation has under the threshold: on a
        small window ``keep_recent_tokens`` alone can exceed it, and then the
        tail swallows everything, no compaction gets under the threshold, and
        every request tries again. The room is in the provider's tokens and the tail
        is measured text, so each estimated token of it costs what the provider counted
        per estimated token. Charged as a fixed cost instead, a correction larger than
        the threshold left no tail at all, and the summary took everything up to the
        last request.
        """
        room = max(0, self.threshold_tokens - self.fixed_tokens)
        measured = self.correction_base_tokens + self.correction_tokens
        if self.correction_tokens and self.correction_base_tokens > 0 and measured > 0:
            room = room * self.correction_base_tokens // measured
        return min(keep_recent_tokens, room // 2)


class CompactionOutcome(BaseModel):
    """What a strategy did."""

    messages: list[LLMMessage]
    changed: bool = False
    summary: str | None = Field(
        default=None,
        description="Text standing in for the events named in `summarized_event_ids`.",
    )
    summary_id: str | None = Field(
        default=None,
        description=(
            "The id the summary message of `messages` carries, for the record to keep: "
            "the request made now and every later rendering name it alike."
        ),
    )
    reasoning_summary: str | None = Field(
        default=None,
        description=(
            "The agent's reasoning in those events, summarized, for the reasoning of "
            "the first assistant message after the summary (`SummaryReasoning.CARRY`)."
        ),
    )
    summarized_event_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Events the summary replaces. Recorded so the summary is paid for "
            "once: re-summarizing on every render would cost a request per turn "
            "and give a different context each time for the same history, which "
            "is the surest way to make a session impossible to reproduce."
        ),
    )
    pruned_event_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Events whose text this compaction dropped, when they could be "
            "identified. Recorded so the decision is re-applied on later turns "
            "instead of being recomputed — which is what makes it stick below "
            "the threshold. Messages carrying no `source_event_id` are still "
            "pruned, just not remembered."
        ),
    )
    note: str | None = Field(
        default=None,
        description="Readable line about what was done, for the user and the logs.",
    )

    @property
    def summary_span(self) -> SummarySpan | None:
        """The summary, for the record to keep: ``None`` without one."""
        if not self.summary or not self.summarized_event_ids:
            return None
        span = SummarySpan(
            text=self.summary,
            reasoning=self.reasoning_summary,
            event_ids=self.summarized_event_ids,
        )
        if self.summary_id:
            span.id = self.summary_id
        return span


class CompactionPlan(BaseModel):
    """The decision, before acting.

    Separate from the action because deciding is synchronous and cheap (estimate
    only) while acting can take seconds and a model call. It is that separation
    which lets a planner **announce** a compaction before performing it, instead
    of making context vanish in silence.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    needed: bool
    budget: Budget | None = None
    reason: str | None = None
    rejected: bool = Field(
        default=False,
        description=(
            "The provider rejected the request as too long. Said with the "
            "announcement, or a compaction far below the threshold looks arbitrary."
        ),
    )
    llm_provider: Any = Field(
        default=None,
        exclude=True,
        description=(
            "The agent's provider, for a strategy that needs to call a model. "
            "Carried on the plan because `assess()` is the only step that sees "
            "the agent, and threading it through every planner call site instead "
            "would mean editing two duplicated loops for every strategy that "
            "ever needs something new from the agent."
        ),
    )

    @property
    def current_tokens(self) -> int:
        return self.budget.current_tokens if self.budget else 0

    @property
    def estimated_tokens(self) -> int:
        """``current_tokens`` without the provider's measured correction: the request
        estimated as each message is, so the two can be compared."""
        return self.budget.current_tokens - self.budget.correction_tokens if self.budget else 0

    @property
    def threshold_tokens(self) -> int | None:
        return self.budget.threshold_tokens if self.budget else None
