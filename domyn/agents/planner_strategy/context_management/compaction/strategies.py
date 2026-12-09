"""The replaceable part of compaction: what to do once it is needed."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    _clean_boundary,
    _exclusive_event_ids,
    _last_requests,
)
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
    CompactionPlan,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.pruning import (
    ToolResultPruner,
    _prune_irrelevant_first,
)
from domyn.agents.planner_strategy.context_management.compaction.splitter import TokenBudgetSplitter
from domyn.agents.planner_strategy.context_management.compaction.state import (
    _DECLINED_KEY,
    SummarySpan,
    read_record,
)
from domyn.agents.planner_strategy.context_management.compaction.summaries import (
    absorb_adjacent_summaries,
    restore_summaries,
    with_detached_reasoning,
)
from domyn.agents.planner_strategy.context_management.compaction.summarizer import (
    ConversationSummarizer,
)


class CompactionStrategy(ABC, BaseModel):
    """A way of making the conversation fit the window."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: ClassVar[str] = "abstract"

    acts: ClassVar[bool] = True
    """Whether this strategy can change anything.

    It exists because a front-end has to be able to tell the truth about *when*
    the conversation will be shortened, and "never" is a legitimate answer.
    Without it, with the inert strategy mounted by default, a CLI would announce
    a compaction that will not happen — and the reader would plan their work
    around an imaginary threshold."""

    caps_threshold: ClassVar[bool] = True
    """Whether ``CompactionPolicy.max_context_tokens`` lowers the threshold this
    strategy compacts at. ``AgenticCompaction`` says no: the model is asked to keep the
    context under the cap and compacts it itself, so the automatic compaction, which
    chooses nothing, waits until a request would not fit the window."""

    @abstractmethod
    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        """Return the list to send to the model.

        Must never raise: the caller treats a failure as "do not compress", and
        an oversized request is a smaller problem than a turn that dies inside
        context management.
        """

    def model_tools(self) -> list[Any]:
        """Tools this strategy offers the model, to compact on its own (``FunctionTool``s).

        None by default: the context manager offers what a strategy returns here
        (``ToolUseContextManager.get_tool_definitions``) and ``Agent.get_tool_by_name``
        resolves it, so a strategy that offers nothing changes no request."""
        return []

    def request_notice(self, plan: "CompactionPlan") -> str | None:
        """A line on the context's usage for the end of the request, or ``None``.

        Asked by the planner after ``assess`` with the plan it made, so the number is
        the one the threshold is checked against. ``None`` by default."""
        return None


class NoOpCompaction(CompactionStrategy):
    """Does nothing. Useful to switch off without dismantling the
    configuration, and as a baseline in tests."""

    type: ClassVar[str] = "noop"
    acts: ClassVar[bool] = False

    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        return CompactionOutcome(messages=messages, changed=False)


class PruneOnlyCompaction(CompactionStrategy):
    """The deterministic phase only: no model call.

    Not a stepping stone towards something better. It is the right answer for
    anyone who does not want extra spend or non-determinism on the critical path,
    and it will be the fallback of a summarizing strategy when the summary fails.
    """

    type: ClassVar[str] = "prune_only"

    splitter: TokenBudgetSplitter = TokenBudgetSplitter()
    pruner: ToolResultPruner = ToolResultPruner()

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
            # Everything is protected or in the tail: nothing to act on, and
            # saying so beats returning a "changed" list identical to the input.
            return CompactionOutcome(messages=messages, changed=False)

        earlier, by_relevance, relevance_ids = _prune_irrelevant_first(
            self.pruner, split.head + split.middle, state
        )
        head_and_middle, by_size, size_ids = self.pruner.prune_reporting(
            earlier, over_chars=policy.prune_tool_results_over_chars
        )
        pruned = by_relevance + by_size
        event_ids = relevance_ids + size_ids
        if not pruned:
            return CompactionOutcome(messages=messages, changed=False)

        return CompactionOutcome(
            messages=head_and_middle + split.tail,
            changed=True,
            note=f"context compacted: {pruned} old tool outputs dropped",
            pruned_event_ids=event_ids,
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
        earlier, by_relevance, relevance_ids = _prune_irrelevant_first(
            self.pruner, split.head + split.middle, state
        )
        head_and_middle, by_size, size_ids = self.pruner.prune_reporting(
            earlier, over_chars=policy.prune_tool_results_over_chars
        )
        pruned = by_relevance + by_size
        pruned_ids = relevance_ids + size_ids
        after_pruning = head_and_middle + split.tail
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
        kept = {id(m) for m in _last_requests(messages, policy.keep_last_user_messages)}
        stop = next((i for i, m in enumerate(split.middle) if id(m) in kept), len(split.middle))
        span = _summarizable_span(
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
        record = read_record(state, key)
        pruned_middle = with_detached_reasoning(after_pruning, begin, end, record)
        event_ids = _exclusive_event_ids(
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
        declined_spans = state.setdefault(_DECLINED_KEY, {})
        if declined_spans.get(key) == event_ids:
            return declined
        # The reasoning's summary needs somewhere to go: the agent's provider has to
        # send reasoning back, or it would be written and never reach the model.
        agent_provider = kwargs.get("llm_provider")
        carry_reasoning = isinstance(getattr(agent_provider, "reasoning_key_in_use", None), str)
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


USAGE_NOTICE = (
    "[Context usage, written automatically, not by the user: about {current:,} of "
    "{threshold:,} tokens ({share}%) used before the conversation is compacted "
    "automatically. If earlier work is done and you no longer need it word for word, "
    "compact_context lets you choose yourself what to compact. A short stretch that "
    "would save few tokens is not worth compacting.]"
)
"""What `AgenticCompaction` adds at the end of a request near the threshold."""

TARGET_USAGE_NOTICE = (
    "[Context usage, written automatically, not by the user: about {current:,} tokens "
    "used, {share}% of the {target:,} to keep the context under. If earlier work is "
    "done and you no longer need it word for word, compact_context can free room. A "
    "short stretch that would save few tokens is not worth compacting.]"
)
"""The same, when the size the model is asked to keep the context under
(``Budget.target_tokens``) is below the threshold."""

DEFAULT_TARGET_TOKENS = 128_000
"""The size `AgenticCompaction` asks the model to keep its context under when
``CompactionPolicy.max_context_tokens`` sets none, however large the window."""

DEFAULT_FALLBACK_PRUNE_TARGET = 0.8
"""The ``prune_target`` of `AgenticCompaction`'s `two_phase` fallback: below 1, so that a
pruning leaving the request just under the threshold does not have the next requests
compact again, one after the other, over a long task."""


def default_fallback() -> "TwoPhaseCompaction":
    """`AgenticCompaction`'s fallback when none is given, or `two_phase` is named."""
    return TwoPhaseCompaction(prune_target=DEFAULT_FALLBACK_PRUNE_TARGET)


class AgenticCompaction(CompactionStrategy):
    """The model chooses what to summarize, with ``compact_context``; at the threshold,
    ``fallback`` compacts as it would on its own.

    Offers the tool (``model_tools``) and, once a request reaches
    ``usage_notice_share`` of the threshold, a line saying so at its end
    (``request_notice``), since the model has no other way to know how full its
    context is: a suggestion, not an order. ``CompactionPolicy.max_context_tokens`` does not lower the threshold
    here (``caps_threshold``): it is the size the line asks the model to keep the
    context under (``target_tokens`` when it sets none), and ``fallback`` compacts only
    once a request would not fit the window. The summary is written by ``summarizer``, as the automatic path
    writes it, the reasoning included: the model chooses the stretch but does not
    see the reasoning of the messages in it. The summaries it makes are recorded like
    any other and put back by ``Compactor.replay`` whatever the strategy, so changing
    the strategy later keeps them.
    """

    type: ClassVar[str] = "agentic"

    fallback: CompactionStrategy = Field(default_factory=lambda: default_fallback())
    """What happens at the threshold, when the model did not compact in time."""
    target_tokens: int | None = Field(
        default=DEFAULT_TARGET_TOKENS,
        gt=0,
        description=(
            "The size the usage line asks the model to keep the context under when "
            "`CompactionPolicy.max_context_tokens` sets none. `None`: the threshold."
        ),
    )
    usage_notice_share: float = Field(
        default=0.8,
        gt=0,
        le=1,
        description=(
            "Share of the threshold from which a request ends with a line on the "
            "context's usage (`USAGE_NOTICE`)."
        ),
    )
    summarizer: ConversationSummarizer = ConversationSummarizer()
    """Writes the summaries the model asks for."""
    llm_provider: Any = Field(
        default=None,
        description=(
            "Model the summaries the model asks for are written with. `None`: the agent's own."
        ),
    )

    @model_validator(mode="after")
    def _not_its_own_fallback(self) -> "AgenticCompaction":
        if isinstance(self.fallback, AgenticCompaction):
            raise ValueError("the fallback of `agentic` cannot be `agentic`")
        return self

    @property
    def pruner(self) -> ToolResultPruner | None:
        """The fallback's, so ``replay`` writes the placeholders it writes."""
        pruner = getattr(self.fallback, "pruner", None)
        return pruner if isinstance(pruner, ToolResultPruner) else None

    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        return await self.fallback.compact(
            messages, budget=budget, policy=policy, state=state, **kwargs
        )

    def model_tools(self) -> list[Any]:
        from domyn.agents.planner_strategy.context_management.compaction.agentic import (
            COMPACT_CONTEXT,
        )

        return [COMPACT_CONTEXT]

    caps_threshold: ClassVar[bool] = False

    def request_notice(self, plan: CompactionPlan) -> str | None:
        """The usage line, from ``usage_notice_share`` of the size to keep the context
        under: ``Budget.target_tokens`` when it is below the threshold, else the
        threshold. None when a compaction is about to run on this very request: it will
        say what it did."""
        if plan.needed or plan.budget is None:
            return None
        threshold = plan.budget.threshold_tokens
        target = plan.budget.target_tokens
        current = plan.budget.current_tokens
        on_target = target is not None and 0 < target < threshold
        size = target if on_target and target is not None else threshold
        if size <= 0 or current < self.usage_notice_share * size:
            return None
        share = round(100 * current / size)
        if on_target:
            return TARGET_USAGE_NOTICE.format(current=current, target=size, share=share)
        return USAGE_NOTICE.format(current=current, threshold=size, share=share)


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
        (index for index in range(len(middle)) if _clean_boundary(whole, offset + index)),
        None,
    )
    if begin is None:
        return None

    end = next(
        (
            index
            for index in range(len(middle), begin, -1)
            if _clean_boundary(whole, offset + index)
        ),
        None,
    )
    return (begin, end) if end is not None and end > begin else None


STRATEGIES: dict[str, type[CompactionStrategy]] = {
    NoOpCompaction.type: NoOpCompaction,
    PruneOnlyCompaction.type: PruneOnlyCompaction,
    TwoPhaseCompaction.type: TwoPhaseCompaction,
    AgenticCompaction.type: AgenticCompaction,
}
"""Known strategies by name.

An open registry: whoever writes one adds it here (or via the decorator) and
names it in configuration, without touching the planner or the six context
managers.
"""


def compaction_strategy(name: str) -> Any:
    """Register a strategy under a name usable in configuration."""

    def register(cls: type[CompactionStrategy]) -> type[CompactionStrategy]:
        STRATEGIES[name] = cls
        return cls

    return register


def build_strategy(name: str, **kwargs: Any) -> CompactionStrategy:
    """Instantiate a strategy by name.

    An unknown name **raises**: silently falling back to `noop` would give
    someone who mistyped a line of configuration the illusion of an active
    compaction.
    """
    try:
        cls = STRATEGIES[name]
    except KeyError:
        known = ", ".join(sorted(STRATEGIES))
        raise ValueError(f"unknown compaction strategy {name!r}; known: {known}") from None
    return cls(**kwargs)
