"""``two_phase``, the default: prune, then summarize the middle when pruning is not enough."""

from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import Field

from domyn.agents.llm.base import LLMMessage, sends_reasoning_back
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.ledger import Ledger
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    clean_boundary,
    exclusive_event_ids,
    last_requests,
)
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.pruning import (
    ToolResultPruner,
)
from domyn.agents.planner_strategy.context_management.compaction.state import (
    SummarySpan,
    declined_summaries,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.splitter import (
    TokenBudgetSplitter,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.summarizer import (
    ConversationSummarizer,
)
from domyn.agents.planner_strategy.context_management.compaction.summaries import (
    absorb_adjacent_summaries,
    restore_summaries,
    with_detached_reasoning,
)

if TYPE_CHECKING:
    from domyn.agents.planner_strategy.context_management.compaction.config import (
        CompactionConfig,
    )


class TwoPhaseCompaction(CompactionStrategy):
    """Prune first, summarize only if pruning was not enough.

    The order is the point. Phase one is deterministic, free and instant, and on
    an agent conversation it recovers most of the space, because tool output is
    what inflates a context. Phase two costs a request and is not reproducible,
    so it runs when the cheap answer has demonstrably failed — not on a schedule
    and not on a guess.

    Measured on a heavy session: pruning alone stays sufficient for roughly two
    hundred turns and then stops being enough for good, because the conversation
    text keeps growing and no amount of pruning touches it. That crossing is
    exactly when phase two earns its cost.

    "Enough" is `prune_target` of the threshold. At 1, the default, a pruning
    that gets just under the threshold is kept, and the next few requests cross
    it again and compact again. Below 1, a pruning that leaves less room than
    that goes on to the summary.
    """

    type: ClassVar[str] = "two_phase"

    splitter: TokenBudgetSplitter = TokenBudgetSplitter()
    pruner: ToolResultPruner = ToolResultPruner()
    summarizer: ConversationSummarizer = ConversationSummarizer()
    llm_provider: Any = Field(
        default=None,
        description=(
            "Model used for summarizing. `None` means the agent's own, which is "
            "the sane default: it already has credentials and a window. Set it "
            "to send summarization to something cheaper."
        ),
    )
    prune_target: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description=(
            "The share of the threshold pruning alone has to bring the request under "
            "for the compaction to stop there; above it the middle is summarized. 1, "
            "the default, stops at the threshold itself; 0 always summarizes."
        ),
    )

    @classmethod
    def from_config(cls, config: "CompactionConfig") -> Self:
        strategy = super().from_config(config)
        if config.reasoning is not None:
            strategy.summarizer = strategy.summarizer.model_copy(
                update={"reasoning": config.reasoning}
            )
        if config.prune_target is not None:
            strategy.prune_target = config.prune_target
        return strategy

    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        split = self.splitter.split(
            messages,
            policy=policy,
            estimator=budget.estimator,
            keep_recent_tokens=budget.tail_tokens(policy.keep_recent_tokens),
        )
        if not split.has_middle:
            return CompactionOutcome(messages=messages, changed=False)

        # --- phase one: deterministic, free -------------------------------
        earlier, pruned, pruned_ids = self.pruner.prune_older(
            split.head + split.middle, policy.prune_tool_results_over_chars, state
        )
        after_pruning = earlier + split.tail
        pruned_note = f"context compacted: {pruned} old tool outputs dropped"
        if budget.tokens_for(after_pruning) <= budget.threshold_tokens * self.prune_target:
            if not pruned:
                return CompactionOutcome(messages=messages, changed=False)
            return CompactionOutcome(
                messages=after_pruning,
                changed=True,
                note=pruned_note,
                pruned_event_ids=pruned_ids,
            )

        # --- phase two: ask a model ---------------------------------------
        provider = self.llm_provider or kwargs.get("llm_provider")
        if provider is None:
            # Nothing to summarize with. Returning phase one rather than nothing
            # keeps the space it did recover; the caller reports whether the
            # result is still over the limit.
            if budget.fits(after_pruning):
                # Under the threshold, short of `prune_target`: a pruning that worked.
                return CompactionOutcome(
                    messages=after_pruning,
                    changed=bool(pruned),
                    note=pruned_note,
                    pruned_event_ids=pruned_ids,
                )
            get_logger().warning("pruning was not enough and no provider is available to summarize")
            return CompactionOutcome(
                messages=after_pruning,
                changed=bool(pruned),
                note="context compacted, but pruning alone was not enough",
                pruned_event_ids=pruned_ids,
            )

        # The last requests are never summarized: the span ends before the first
        # of them. What precedes it can be summarized; it, and what followed it,
        # stay — pruned of old tool output, not summarized.
        kept = {id(m) for m in last_requests(messages, policy.keep_last_user_messages)}
        stop = next((i for i, m in enumerate(split.middle) if id(m) in kept), len(split.middle))
        span = self._summarizable_span(
            split.head, split.middle[:stop], [*split.middle[stop:], *split.tail]
        )
        if span is None:
            return CompactionOutcome(
                messages=after_pruning,
                changed=bool(pruned),
                note="context compacted: no complete block to summarize",
                pruned_event_ids=pruned_ids,
            )
        # From here on positions are in the whole conversation, so that a summary
        # next to the span can be absorbed even where it sits in the protected head:
        # two summaries are never left side by side.
        begin, end = absorb_adjacent_summaries(
            messages, len(split.head) + span[0], len(split.head) + span[1]
        )

        # Summarized from the pruned middle, not the original: the placeholders
        # already say what the dropped output was, and paying for the full text
        # here would defeat the phase that just removed it.
        key = kwargs.get("record_key") or ""
        record = Ledger().record(state, key)
        pruned_middle = with_detached_reasoning(after_pruning, begin, end, record)
        event_ids = exclusive_event_ids(
            messages[begin:end], keep=[*messages[:begin], *messages[end:]]
        )
        if not event_ids:
            return CompactionOutcome(
                messages=after_pruning,
                changed=bool(pruned),
                note="context compacted: nothing summarizable in the middle",
                pruned_event_ids=pruned_ids,
            )
        phase_one = CompactionOutcome(
            messages=after_pruning,
            changed=bool(pruned),
            note="context compacted, but the summary failed",
            pruned_event_ids=pruned_ids,
        )
        declined = phase_one.model_copy(
            update={"note": "context compacted: the summary was no shorter than the text"}
        )
        declined_spans = declined_summaries(state)
        if declined_spans.get(key) == event_ids:
            return declined
        # The agent's provider, not the one writing the summary: without it sending the
        # reasoning back, a summary of it would be written and never reach the model.
        carry_reasoning = sends_reasoning_back(kwargs.get("llm_provider"))
        try:
            summary = await self.summarizer.summarize(
                pruned_middle,
                llm_provider=provider,
                carry_reasoning=carry_reasoning,
                budget=budget,
            )
        except Exception as exc:
            # Caught here rather than left to `Compactor.apply`, which discards
            # the whole outcome on an exception: that would throw away the space
            # phase one had already recovered for free. A failed summary means
            # "you get the deterministic part", not "you get nothing".
            get_logger().warning(f"summarization failed: {type(exc).__name__}")
            get_logger().debug(f"summarization failure detail: {exc}")
            return phase_one

        new = SummarySpan(text=summary.text, reasoning=summary.reasoning, event_ids=event_ids)
        # Built with the very function `replay` uses, so this request and every
        # later re-render of it agree by construction. Dropping the middle
        # wholesale instead looked equivalent and was not: an event rendering
        # on both sides of the cut is excluded from the record, so replay kept
        # its messages while this path removed them — and if one of those was
        # half of a tool-call pair, only the immediate request was malformed.
        summarized = restore_summaries(after_pruning, [new])
        if budget.estimator.estimate_messages(summarized) >= budget.estimator.estimate_messages(
            after_pruning
        ):
            # A one-line greeting came back as a longer paragraph: kept, it grew the context.
            declined_spans[key] = event_ids
            return declined

        return CompactionOutcome(
            messages=summarized,
            changed=True,
            note=f"context compacted: {len(event_ids)} exchanges summarized",
            pruned_event_ids=pruned_ids,
            summary=summary.text,
            summary_id=new.id,
            reasoning_summary=summary.reasoning,
            summarized_event_ids=event_ids,
        )

    @staticmethod
    def _summarizable_span(
        head: list[LLMMessage], middle: list[LLMMessage], tail: list[LLMMessage]
    ) -> tuple[int, int] | None:
        """The widest stretch of the middle that can be replaced, or `None`.

        Both ends are placed on clean boundaries, which is what makes correctness
        structural rather than something a test has to catch. It also means the span
        is made of complete blocks: it can begin at a user turn or at an assistant
        message, and it ends after a reply that is finished — so replacing it leaves
        the surrounding sequence reading exactly as it did.

        Deliberately not "whole user turns", which was the first rule tried here: it
        refused to summarize a conversation with a single long exchange in it, which
        is precisely a case worth compacting. Cutting on call boundaries admits that
        case and gives up nothing, because a completed reply is a boundary too.
        """
        whole = [*head, *middle, *tail]
        offset = len(head)

        begin = next(
            (index for index in range(len(middle)) if clean_boundary(whole, offset + index)),
            None,
        )
        if begin is None:
            return None

        end = next(
            (
                index
                for index in range(len(middle), begin, -1)
                if clean_boundary(whole, offset + index)
            ),
            None,
        )
        return (begin, end) if end is not None and end > begin else None
