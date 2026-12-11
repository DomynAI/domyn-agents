"""Making the conversation fit the model's window.

Deciding **whether** to act is separate from deciding **what to do**: the first
is ``Compactor``, which a planner asks; the second is a ``CompactionStrategy``,
which is replaceable. The reason is that "which compaction runs" is what changes
between deployments, while "when it is needed" does not.

Two properties hold for every strategy and are not negotiable:

* **Additive.** ``InteractionContext`` is never modified. What gets shortened is
  the message projection of *one request*; the events stay whole and next turn
  the projection is rebuilt from scratch.
* **Ignorable.** If the whole history fits *this* model's window, the whole
  history is used. Compressing when it is not needed is a free loss.
"""

from collections.abc import AsyncGenerator, Iterable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from domyn.agents.core import BaseEvent, ExecutionEventType, InteractionContext, Part
from domyn.agents.llm.base import (
    LLMMessage,
    context_limit_from_error,
    is_context_overflow,
    may_be_context_overflow,
)
from domyn.agents.llm.context_window import adopt_stated_window, doubt_assumed_window
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_injection import insert_turn_context
from domyn.agents.planner_strategy.context_management.compaction.estimation import (
    HeuristicEstimator,
)
from domyn.agents.planner_strategy.context_management.compaction.exclusion import (
    Exclusion,
    ExclusionError,
    OversizeGuard,
    own_request_ids,
)
from domyn.agents.planner_strategy.context_management.compaction.ledger import Ledger
from domyn.agents.planner_strategy.context_management.compaction.messages import last_requests
from domyn.agents.planner_strategy.context_management.compaction.meter import ContextMeter
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
    CompactionPlan,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.pruning import ToolResultPruner
from domyn.agents.planner_strategy.context_management.compaction.state import (
    SummarySpan,
    compaction_key,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.agentic import (
    AgenticCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.window import context_window_of


class Recovery(StrEnum):
    """What ``Compactor.recover`` made of a failed request."""

    NONE = "none"
    """Not a rejection it can act on: the planner reports the failure."""
    RETRY = "retry"
    """The same request is to be sent again, shorter."""
    ENDED = "ended"
    """A refusal ended the turn."""


class CompactionTurn(BaseModel):
    """One agent's turn, as compaction follows it from one request to the next: made by
    the planner once a turn (``Compactor.turn``) and handed to ``Compactor.prepare``,
    ``recover`` and ``observe``, which keep in it what the next one reads."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent: Any
    context: InteractionContext
    key: str
    """Where the agent's record and count are kept (``compaction_key``)."""
    tool_defs: list[dict[str, Any]] | None = None
    turn_context: list[LLMMessage] | None = None
    conversation: list[LLMMessage] = Field(default_factory=list)
    """The last request's conversation, compacted, without the turn context."""
    messages: list[LLMMessage] = Field(default_factory=list)
    """The last request, as it goes out."""
    usage: dict[str, Any] = Field(default_factory=dict)
    """The last request measured, for ``LLM_START`` (``usage_metadata``)."""
    ended: bool = False
    """A refusal ended the turn before its request was sent (``prepare``)."""
    recovery: Recovery = Recovery.NONE
    """What ``recover`` made of the last failed request."""
    recompacted: bool = False
    """The compaction a rejection buys, once a turn, has been spent."""

    @property
    def state(self) -> dict[str, Any]:
        return self.context.state

    @property
    def own_requests(self) -> set[str]:
        return own_request_ids(self.context, self.agent.name)


class Compactor(BaseModel):
    """Measures, decides, and on request shortens.

    It is **not** a ``ContextManager`` wrapping another one, and the first draft
    was. The flaw in that shape: ``get_context`` is not a generator, so a
    compaction hidden inside it cannot emit events — and the only way to let a
    front-end know was to pass a note through ``context.state``, i.e. a service
    channel instead of the framework's own. For an operation that loses
    information and will take seconds, being invisible is a defect.

    So a planner drives it in three calls, which hold every sequence that spans the
    components below: ``prepare`` before a request, ``recover`` after a rejection,
    ``observe`` after a response. The six ``ContextManager`` classes stay untouched.

    Measuring is ``ContextMeter``'s (``meter``), the record ``Ledger``'s (``ledger``)
    and leaving out what no request can carry ``OversizeGuard``'s (``guard``): this
    class gives them what the strategy and the record decide, as values, writes what a
    compaction did (``persist``), and says what happened with events.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    policy: CompactionPolicy = CompactionPolicy()
    strategy: CompactionStrategy = Field(default_factory=lambda: AgenticCompaction())
    """The model chooses what to compact, with ``compact_context``, and is asked to
    keep its context under ``AgenticCompaction.target_tokens``; at the threshold its
    fallback, ``two_phase``, prunes and summarizes as it would on its own.

    It was inert once, on the reasoning that a behaviour change should be opted
    into. That reasoning was wrong: at the threshold the alternative is not
    "leave things alone" — it is a rejected request and a lost turn.

    `agentic` rather than `two_phase`, the default before it, because evaluated
    against it, it did better: the model knows which stretch of its work it is done
    with, a size does not. `two_phase`, `prune_only` and `noop` remain selectable for
    anyone who wants no extra tool, no model call on this path, or nothing at all.
    """
    estimator: Any = Field(default_factory=lambda: HeuristicEstimator())
    """Replaceable: the heuristic by default, or anything with the same three methods."""

    @property
    def active(self) -> bool:
        """Whether a compaction can actually happen.

        Being enabled is not enough: with an inert strategy the answer to "how
        much is left" is "it will not happen", and it has to be said that way."""
        return self.policy.enabled and self.strategy.acts

    @property
    def strategy_name(self) -> str | None:
        return type(self.strategy).type if self.active else None

    # Built on each access and never stored: not fields, so the planner's saved
    # configuration and schema stay as they are, and always on the current estimator.
    @property
    def meter(self) -> ContextMeter:
        """Measures a request and the threshold it is checked against."""
        return ContextMeter(self.estimator, self.policy)

    @property
    def ledger(self) -> Ledger:
        """What has been decided for each agent's view of the conversation."""
        return Ledger()

    @property
    def pruner(self) -> ToolResultPruner:
        """Writes the placeholders of the tool results pruned, the strategy's or not."""
        return ToolResultPruner()

    @property
    def guard(self) -> OversizeGuard:
        """The messages no request can carry."""
        return OversizeGuard(self.estimator, self.active, self.ledger)

    def assess(
        self,
        messages: list[LLMMessage],
        agent: Any,
        *,
        tool_defs: list[dict[str, Any]] | None = None,
        turn_context: list[LLMMessage] | None = None,
        state: dict[str, Any] | None = None,
        key: str | None = None,
    ) -> CompactionPlan:
        """Synchronous and cheap: it calls nobody.

        Decides on the whole request, the total ``usage_metadata`` reports:
        ``messages`` is the conversation a strategy may shorten; ``tool_defs`` and
        ``turn_context`` travel with every request and are only counted. Deciding
        on the conversation alone is how a CLI announced "compaction in ~0
        tokens" over requests that then went out uncompacted.
        """
        if not self.policy.enabled:
            return CompactionPlan(needed=False, reason="disabled")
        if not self.strategy.acts:
            # Named before the window check on purpose: without a strategy,
            # configuring a window would change nothing, so the message must
            # name the first thing to fix rather than the first thing checked.
            return CompactionPlan(needed=False, reason="no compaction strategy")

        window = context_window_of(agent)
        if window is None:
            return CompactionPlan(needed=False, reason="model context window unknown")

        budget = self._budget(
            messages, tool_defs, turn_context, state, agent, window=window, key=key
        )
        provider = getattr(agent, "llm_provider", None)
        if not budget.over_threshold:
            return CompactionPlan(
                needed=False, budget=budget, reason="below threshold", llm_provider=provider
            )
        return CompactionPlan(
            needed=True,
            budget=budget,
            llm_provider=provider,
            reason=(
                f"{budget.current_tokens} estimated tokens over the "
                f"{budget.threshold_tokens} threshold"
            ),
        )

    def overflow_plan(
        self,
        messages: list[LLMMessage],
        agent: Any,
        *,
        tool_defs: list[dict[str, Any]] | None = None,
        turn_context: list[LLMMessage] | None = None,
        state: dict[str, Any] | None = None,
        error: BaseException | None = None,
        key: str | None = None,
    ) -> CompactionPlan | None:
        """The compaction to run after the provider rejected a request as too long.

        Needs no declared window: the rejection is the signal, and a stronger one
        than any number in a configuration. The estimate counted less than the
        provider did, so a threshold built on it cannot be trusted either; the
        target is half the estimate, reached only by actually shortening the
        conversation. And a provider nobody declared a window for is the one
        most likely to be rejected. `None` when no compaction can happen at all:
        switched off, or an inert strategy.

        When the rejection states the model's window, the provider adopts it (see
        ``adopt_stated_window``): the next requests are then compacted before they are
        rejected.
        """
        if not self.active:
            return None
        if error is not None:
            adopt_stated_window(
                getattr(agent, "llm_provider", None), context_limit_from_error(error)
            )
        budget = self._budget(messages, tool_defs, turn_context, state, agent, window=None, key=key)
        return CompactionPlan(
            needed=True,
            budget=budget,
            reason="the provider rejected the request as too long",
            rejected=True,
            llm_provider=getattr(agent, "llm_provider", None),
        )

    def _budget(
        self,
        messages: list[LLMMessage],
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
        state: dict[str, Any] | None,
        agent: Any,
        window: int | None,
        key: str | None = None,
    ) -> Budget:
        """``ContextMeter.budget``, with what the strategy and the record decide."""
        return self.meter.budget(
            messages=messages,
            tool_defs=tool_defs,
            turn_context=turn_context,
            state=state,
            agent=agent,
            window=window,
            key=key,
            generation=self._record_generation(state, agent, key),
            cap=self._threshold_cap,
            target=None if self.strategy.caps_threshold else self._target_tokens,
        )

    def _record_generation(self, state: dict[str, Any] | None, agent: Any, key: str | None) -> int:
        """``CompactionRecord.generation`` of the record the next request renders with:
        ``key``'s, else ``agent``'s."""
        return self.ledger.record(state, key or getattr(agent, "name", None) or "").generation

    @property
    def _target_tokens(self) -> int | None:
        """The size the model is asked to keep the request under, under a strategy that
        lets it compact: ``CompactionPolicy.max_context_tokens`` when set, else the
        strategy's own (``AgenticCompaction.target_tokens``)."""
        if self.policy.max_context_tokens is not None:
            return self.policy.max_context_tokens
        target = getattr(self.strategy, "target_tokens", None)
        return target if isinstance(target, int) else None

    @property
    def _threshold_cap(self) -> int | None:
        """``CompactionPolicy.max_context_tokens`` when it lowers the threshold."""
        return self.policy.max_context_tokens if self.strategy.caps_threshold else None

    def persist(
        self,
        state: dict[str, Any] | None,
        key: str,
        dropped: int,
        pruned: Iterable[str] = (),
        summary: SummarySpan | None = None,
    ) -> int:
        """Record what a compaction did to ``key``'s record (``pruned``, ``summary``),
        then carry the provider's count over to the rendering it produced: of its
        correction, the share that went with the ``dropped`` estimated tokens leaves,
        and is returned.

        Every compaction that keeps the count goes through here, the automatic one
        (``run``), the one on request (``request_from_history``) and the model's
        (``compact_context``), as the order is the point: the generation the count was
        measured on is read before the record changes. A change that retires the count
        instead (a message left out, ``request_from_history`` with nothing rendered)
        writes the record directly.
        """
        before = self.ledger.record(state, key).generation
        self.ledger.add_pruned(state, key, pruned)
        if summary is not None:
            self.ledger.add_summary(state, key, summary)
        return self.meter.carry(
            state, key, before, self.ledger.record(state, key).generation, dropped
        )

    def request_notice(
        self, plan: CompactionPlan, tool_defs: list[dict[str, Any]] | None
    ) -> str | None:
        """The strategy's line on the context's usage, when it offered the model a tool
        to act on it in this request (``tool_defs``): a line pointing to a tool the
        model does not have would only mislead it."""
        if not self.offers_model_tools(tool_defs):
            return None
        return self.strategy.request_notice(plan)

    def offers_model_tools(self, tool_defs: list[dict[str, Any]] | None) -> bool:
        """Whether a tool of the strategy (``model_tools``) is among ``tool_defs``."""
        if not self.active:
            return False
        offered = {(definition.get("function") or {}).get("name") for definition in tool_defs or []}
        return any(tool.name in offered for tool in self.strategy.model_tools())

    async def apply(
        self,
        messages: list[LLMMessage],
        plan: CompactionPlan,
        state: dict[str, Any] | None = None,
        key: str | None = None,
    ) -> CompactionOutcome:
        """Apply the strategy, for ``key``'s record (``compaction_key``). Never raises.

        A failure means "do not compress": the oversized request goes out anyway
        and the provider will reject it with a readable error, which is a smaller
        problem than a turn dying inside context management.
        """
        if not plan.needed or plan.budget is None:
            return CompactionOutcome(messages=messages, changed=False)
        try:
            outcome = await self.strategy.compact(
                messages,
                budget=plan.budget,
                policy=self.policy,
                state=state if state is not None else {},
                llm_provider=plan.llm_provider,
                record_key=key,
                record=self.ledger.record(state, key or ""),
            )
        except Exception as exc:
            get_logger().warning(f"compaction failed, sending uncompacted: {type(exc).__name__}")
            get_logger().debug(f"compaction failure detail: {exc}")
            return CompactionOutcome(messages=messages, changed=False)

        if outcome.changed:
            after = plan.budget.tokens_for(outcome.messages)
            get_logger().info(
                f"context compacted: {plan.budget.current_tokens} -> {after} estimated tokens"
            )
        return outcome

    def request_from_history(
        self,
        events: list[Any],
        state: dict[str, Any] | None,
        agent_name: str,
        rendered: list[LLMMessage] | None = None,
        key: str | None = None,
    ) -> BaseEvent:
        """Compact on request, working on the history rather than on messages.

        Deliberately not the threshold path. It runs before anything is rendered,
        so it selects by event: the most recent `keep_recent_tool_results` are
        left alone and the older large ones are recorded as dropped. The effect
        lands on the next request, when the record is replayed — which is also why
        it lasts, whereas a compaction of a transient message list would not.

        ``rendered`` is the conversation as the next request would render it.
        Given, the event carries ``tokens_saved``: the record replayed onto it
        before and after, so the saving is counted on the text the model reads, plus
        the share of the measured correction that went with it (``persist``).

        Returns the event to show, always: "nothing to compact" is an answer, and
        a command that stays silent looks broken. The record is ``key``'s
        (``compaction_key``), ``agent_name``'s when not given.
        """
        author, agent_name = agent_name, key or agent_name
        ledger = self.ledger
        already = ledger.record(state, agent_name).pruned_event_ids
        chosen = ledger.prunable_from_history(
            events,
            state,
            agent_name,
            self.policy.keep_recent_tool_results,
            self.policy.prune_tool_results_over_chars,
        )
        if chosen:
            note = f"context compacted: {len(chosen)} old tool outputs dropped"
        elif already:
            note = "nothing further to compact: the older tool outputs are already dropped"
        else:
            note = "nothing to compact yet: no old tool output large enough to be worth dropping"

        metadata: dict[str, Any] = {
            "changed": bool(chosen),
            "events_dropped": len(chosen),
            "requested": True,
        }
        if rendered is None:
            # What it drops from a request is unknown: the count is retired with the
            # change rather than carried.
            ledger.add_pruned(state, agent_name, chosen)
        else:
            # The next request before and after: what replay makes of it once the
            # outputs chosen are recorded is the same pruning on what it makes of it now.
            pruner = self.pruner
            view = ledger.replay(rendered, state, agent_name, pruner)
            after, _, _ = pruner.prune_recorded(view, set(chosen))
            dropped = self.meter.tokens(view) - self.meter.tokens(after)
            metadata["tokens_saved"] = dropped + self.persist(
                state, agent_name, dropped, pruned=chosen
            )

        get_logger().info(f"manual compaction for {agent_name}: {len(chosen)} events recorded")
        return BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTED,
            author=author,
            content=[Part(text=note)],
            metadata=metadata,
        )

    # --- for a planner to use ---------------------------------------------
    #
    # A planner only forwards what these yield. The reason is concrete:
    # `ToolUseWithThoughtPlannerStrategy` was a full copy of its parent's loop, so
    # logic written inside one of them was silently missing from the other — which
    # is exactly how this measurement came to not work on the planner the CLI
    # actually uses. They share one loop now; keeping the logic here still keeps it
    # usable by any other planner.

    def turn(self, agent: Any, context: InteractionContext) -> CompactionTurn:
        """What ``prepare``, ``recover`` and ``observe`` follow ``agent``'s turn with."""
        return CompactionTurn(agent=agent, context=context, key=compaction_key(agent.name, context))

    async def prepare(
        self,
        turn: CompactionTurn,
        messages: list[LLMMessage],
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
    ) -> AsyncGenerator[BaseEvent, None]:
        """Before each request: ``messages``, the conversation as rendered from the
        events, made into the request to send (``turn.messages``), measured
        (``turn.usage``). Yields the events to emit; a refusal ends the turn
        (``turn.ended``). ``tool_defs`` and ``turn_context`` go with every request and
        are only counted.

        The order is the point at every step:

        1. The calls are numbered, when the strategy offers the model a tool that names
           them, before the record is replayed: a call keeps its number once pruned or
           summarized.
        2. The record is replayed before anything is measured, or the threshold is
           checked on text that is already gone.
        3. A message over twice the window is left out before compacting: a summary
           would buy nothing.
        4. Decide, compact, record (``run``).
        5. Measured before the call tags and the usage line are added: the provider
           counts them, so the correction its count gives carries them.
        """
        # The numbering and the tags are `compact_context`'s, a module that needs this one.
        from domyn.agents.planner_strategy.context_management.compaction.strategies.compact_context import (
            call_numbers,
            with_call_numbers,
            with_usage_notice,
        )

        turn.tool_defs = tool_defs
        turn.turn_context = turn_context
        turn.ended = False
        agent, state, key = turn.agent, turn.state, turn.key
        offers_tools = self.offers_model_tools(tool_defs)
        numbers = call_numbers(messages) if offers_tools else {}
        messages = self.ledger.replay(messages, state, key, self.pruner)
        messages, exclusion = self.guard.exclude_oversized(
            messages, agent, tool_defs, turn_context, state, key, own_requests=turn.own_requests
        )
        if exclusion is not None:
            event = self.exclusion_event_for(exclusion, agent.name)
            yield event
            # The current request refused: the turn ends. Earlier messages: it goes on.
            if event.event_type == ExecutionEventType.ERROR_OCCURRED:
                turn.ended = True
                return
        plan = self.assess(
            messages, agent, tool_defs=tool_defs, turn_context=turn_context, state=state, key=key
        )
        over_cap = plan.budget is not None and plan.budget.over_cap
        if plan.needed and not self.guard.waits_for_rejection(
            messages, agent, tool_defs, turn_context, over_cap
        ):
            yield self.start_event(plan, agent.name)
            messages, done = await self.run(messages, plan, state, agent.name, key)
            yield done
        turn.conversation = messages
        messages = insert_turn_context(list(messages), turn_context or [])
        turn.usage = self.usage_metadata(messages, tool_defs, agent, state, turn_context, key)
        # The numbers the model names calls by and how full the context is, for a
        # strategy that lets it compact (`agentic`), at the end of this request alone:
        # neither is stored, so they never pile up in the history, and the usage line
        # goes once the context is smaller.
        if offers_tools:
            messages = with_call_numbers(messages, numbers, self.estimator)
        notice = self.request_notice(plan, tool_defs)
        if notice:
            messages = with_usage_notice(messages, notice)
        turn.messages = messages

    async def recover(
        self, turn: CompactionTurn, error: BaseException
    ) -> AsyncGenerator[BaseEvent, None]:
        """After the provider failed ``turn``'s request with ``error``. A rejection as too
        long means the estimate under-counted: yields the events to emit, and says in
        ``turn.recovery`` whether the same request is to be sent again or a refusal ended
        the turn; ``Recovery.NONE`` for any other error, which the planner reports as it
        reports any failure.

        In order: the window the rejection states is adopted (``overflow_plan``) and a
        message over twice it left out; then, once a turn, the conversation is compacted
        toward half the request and retried if that changed it or lowered
        ``max_tokens``; after that each rejection leaves out a message it proves too
        long, or the last request, or ends the turn, so the turn ends.
        """
        turn.recovery = Recovery.NONE
        agent, state, key = turn.agent, turn.state, turn.key
        provider = getattr(agent, "llm_provider", None)
        # Adopting the window a rejection states can lower `max_tokens`.
        max_reply_before = getattr(provider, "max_reply_tokens", None)
        recovery = (
            self.overflow_plan(
                turn.conversation,
                agent,
                tool_defs=turn.tool_defs,
                turn_context=turn.turn_context,
                state=state,
                error=error,
                key=key,
            )
            if is_context_overflow(error)
            else None
        )
        if recovery is None:
            if may_be_context_overflow(error):
                # Maybe too long in words we do not read: an assumed window that was a
                # lower bound is a limit again, and compacts.
                doubt_assumed_window(provider)
            return
        own_requests = turn.own_requests
        # The window the rejection stated is the agent's now: a message over twice it is
        # left out before compacting for it.
        _, exclusion = self.guard.exclude_oversized(
            turn.conversation,
            agent,
            turn.tool_defs,
            turn.turn_context,
            state,
            key,
            own_requests=own_requests,
        )
        if exclusion is not None:
            yield self._settle(turn, self.exclusion_event_for(exclusion, agent.name, True))
            return
        if not turn.recompacted:
            turn.recompacted = True
            get_logger().warning("request rejected as too long: compacting, then retrying")
            yield self.start_event(recovery, agent.name)
            _, done = await self.run(turn.conversation, recovery, state, agent.name, key)
            yield done
            # Shorter, or with less room asked for the reply: may fit now.
            lowered = getattr(provider, "max_reply_tokens", None) != max_reply_before
            if done.metadata.get("changed") or lowered:
                turn.recovery = Recovery.RETRY
                return
        # The same request would be rejected again. A message the rejection proves too
        # big is left out, or the turn ends: each round leaves one out or ends it.
        stated = context_limit_from_error(error)
        # Without the correction, like each message's estimate: with it, a dense paste
        # the provider counted high would raise the half above the paste itself, and
        # nothing would be left out.
        rejected = recovery.estimated_tokens
        _, exclusion = self.guard.exclude_oversized(
            turn.conversation,
            agent,
            turn.tool_defs,
            turn.turn_context,
            state,
            key,
            window=stated or rejected // 2,
            window_stated=stated is not None,
            own_requests=own_requests,
        )
        if exclusion is None:
            exclusion = self.guard.exclude_last(
                turn.conversation, state, key, rejected, own_requests
            )
        yield self._settle(turn, self.exclusion_event_for(exclusion, agent.name, True))

    def observe(
        self, turn: CompactionTurn, usage: dict[str, Any] | None, messages: list[LLMMessage]
    ) -> dict[str, Any]:
        """After a response: keep what the provider counted for ``turn``'s request
        (``usage``, as it reported it) as the base the next one is measured from
        (``ContextMeter.observe``), and return ``messages``, the request, measured again
        with it, for ``LLM_END``: what a front-end shows is the size the model took,
        against the window after it. Empty when the count was not kept."""
        state, key, agent = turn.state, turn.key, turn.agent
        counted = self.meter.observe(
            usage,
            turn.usage,
            state,
            key,
            self.ledger.record(state, key).generation,
            getattr(agent, "llm_provider", None),
        )
        if not counted:
            return {}
        return self.usage_metadata(messages, turn.tool_defs, agent, state, turn.turn_context, key)

    @staticmethod
    def _settle(turn: CompactionTurn, event: BaseEvent) -> BaseEvent:
        """``event``, having marked ``turn``: a refusal ends it, anything else sends the
        request again without what was left out."""
        turn.recovery = (
            Recovery.ENDED
            if event.event_type == ExecutionEventType.ERROR_OCCURRED
            else Recovery.RETRY
        )
        return event

    def start_event(self, plan: CompactionPlan, author: str) -> BaseEvent:
        """The announcement, to emit **before** acting.

        Before and not after because with a summarizing strategy there is a
        multi-second pause here, and an agent stopped without explanation looks
        stuck.
        """
        return BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTION_START,
            author=author,
            content=[Part(text="Compacting the conversation to fit the context window")],
            metadata={
                "tokens_before": plan.current_tokens,
                "threshold_tokens": plan.threshold_tokens,
                "rejected": plan.rejected,
            },
        )

    async def run(
        self,
        messages: list[LLMMessage],
        plan: CompactionPlan,
        state: dict[str, Any] | None,
        author: str,
        key: str | None = None,
    ) -> tuple[list[LLMMessage], BaseEvent]:
        """Apply and return ``(messages, closing event)``; the record and anchor are
        ``key``'s (``compaction_key``), ``author``'s when not given."""
        key = key or author
        before = plan.current_tokens
        outcome = await self.apply(messages, plan, state, key)
        after = (
            plan.budget.tokens_for(outcome.messages)
            if plan.budget is not None
            else self.meter.tokens(outcome.messages)
        )
        # Recorded so the automatic path is monotonic too: without this the same
        # decision is recomputed every turn and reverses itself the moment the
        # conversation dips back below the threshold, and a summary is paid for every
        # render. The next request is measured on the rendering this produced: carried,
        # the count keeps the share of its correction that belongs to the text kept,
        # which is the share `after` was computed with.
        dropped = (
            plan.budget.message_tokens - self.meter.tokens(outcome.messages)
            if plan.budget is not None
            else 0
        )
        self.persist(
            state, key, dropped, pruned=outcome.pruned_event_ids, summary=outcome.summary_span
        )

        # Did it actually get under the limit? "I pruned something" and "the
        # request will now fit" are different claims, and only the second one is
        # what anybody wanted. Reporting the first as success is how a session
        # dies on a rejected request right after being told the context was
        # compacted.
        threshold = plan.threshold_tokens
        sufficient = threshold is None or after <= threshold
        if not sufficient:
            get_logger().warning(
                f"compaction did not get under the limit for {author}: {after} tokens "
                f"against a {threshold} threshold — dropping tool output is no longer "
                "enough, the conversation itself is now the bulk of the context"
            )
        done = BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTED,
            author=author,
            content=[Part(text=outcome.note or "context compacted")],
            metadata={
                "tokens_before": before,
                "tokens_after": after,
                # False when the strategy found nothing to do: saying so avoids
                # implying a recovery that did not happen, which is how people
                # stop investigating a session that is still too large.
                "changed": outcome.changed,
                # False when the result is still over the limit. Distinct from
                # `changed` on purpose: a compaction can prune plenty and still
                # not be enough, and past a certain point `prune_only` always
                # finds one fresh tool output to drop while the total keeps
                # climbing. Whoever reads this is the one who can act — by
                # summarizing, or by starting a new conversation.
                "sufficient": sufficient,
                "threshold_tokens": threshold,
                # Against the stand-in threshold of a rejection: how the turn goes on
                # is the planner's to say (a retry, or a refusal).
                "rejected": plan.rejected,
                "request_tokens": self._request_tokens(outcome.messages, plan.budget),
            },
        )
        return outcome.messages, done

    def _request_tokens(self, messages: list[LLMMessage], budget: Budget | None) -> int | None:
        """The current request with what every request carries, counted as the threshold
        is (with its share of the correction): over the threshold, no compaction can get
        under it."""
        requests = last_requests(messages, 1)
        if budget is None or not requests:
            return None
        system = [m for m in messages if m.role == "system"]
        return budget.tokens_for(system + requests)

    def usage_metadata(
        self,
        messages: list[LLMMessage],
        tool_defs: list[dict[str, Any]] | None,
        agent: Any,
        state: dict[str, Any] | None = None,
        turn_context: list[LLMMessage] | None = None,
        key: str | None = None,
    ) -> dict[str, Any]:
        """``ContextMeter.usage``: the threshold only when a compaction will happen, and
        the one ``assess`` checks against."""
        return self.meter.usage(
            messages=messages,
            tool_defs=tool_defs,
            agent=agent,
            state=state,
            turn_context=turn_context,
            key=key,
            generation=self._record_generation(state, agent, key),
            strategy=self.strategy_name,
            cap=self._threshold_cap,
        )

    # --- messages no request can carry ---------------------------------------
    #
    # A message larger than the window is not shortened: it is excluded from every
    # later request, a one-line note in its place, or every request would carry it
    # and be rejected.

    def exclusion_event_for(
        self, exclusion: Exclusion, author: str, rejected: bool = False
    ) -> BaseEvent:
        """The event saying what ``OversizeGuard`` left out, ending the turn unless only
        earlier messages were."""
        if exclusion.error_code is None:
            return self.exclusion_event(exclusion.excluded, author)
        if exclusion.error_code == ExclusionError.REQUEST_TOO_LONG:
            return self.request_too_long_refusal(
                exclusion.request_tokens, exclusion.window, author, rejected
            )
        return self.refusal(
            ExclusionError.CONVERSATION_TOO_LONG,
            "The model rejected the request as too long, and the conversation cannot be "
            "shortened further. Start a new conversation.",
            author,
            rejected=rejected,
        )

    def refusal(
        self, code: ExclusionError, text: str, author: str, rejected: bool = False
    ) -> BaseEvent:
        """The event ending a turn whose request cannot be sent (``REQUEST_TOO_LONG``,
        ``CONVERSATION_TOO_LONG``), with ``rejected`` in its metadata when the provider
        rejected it: the window in use is then no fact about the model."""
        return BaseEvent(
            event_type=ExecutionEventType.ERROR_OCCURRED,
            author=author,
            content=[Part(text=text)],
            error_code=code.value,
            error_message=text,
            metadata={"rejected": True} if rejected else {},
        )

    def request_too_long_refusal(
        self, tokens: int | None, window: int | None, author: str, rejected: bool = False
    ) -> BaseEvent:
        """The request alone is over the window, quoted only when known: a stand-in for
        one (half a rejected request) is no fact about the model. With no ``tokens`` it
        is only presumed too long, from a rejection nothing else could answer."""
        if tokens is None:
            return self.refusal(
                ExclusionError.REQUEST_TOO_LONG,
                "The model rejected the request as too long, and the conversation cannot be "
                "shortened further: the request was not sent, and is left out of this "
                "conversation. A shorter one, or a file to read instead, can be sent.",
                author,
                rejected=rejected,
            )
        size = (
            f"the model's context window holds {window:,}"
            if window
            else "the model rejected the request as too long"
        )
        return self.refusal(
            ExclusionError.REQUEST_TOO_LONG,
            f"The request is about {tokens:,} tokens and {size}: it was not sent, and is "
            "left out of this conversation. A shorter one, or a file to read instead, can "
            "be sent.",
            author,
            rejected,
        )

    def exclusion_event(self, excluded: dict[str, int], author: str) -> BaseEvent:
        """Earlier messages were excluded and the turn goes on: said, not silent."""
        sizes = ", ".join(f"~{tokens:,}" for tokens in excluded.values())
        return BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTED,
            author=author,
            content=[
                Part(text=f"an earlier message ({sizes} tokens) does not fit the window: left out")
            ],
            metadata={"changed": True, "excluded": dict(excluded)},
        )
