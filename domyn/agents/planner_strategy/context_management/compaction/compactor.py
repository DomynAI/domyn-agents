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

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from domyn.agents.core import BaseEvent, ExecutionEventType, Part
from domyn.agents.llm.base import (
    LLMMessage,
    TokenUsage,
    context_limit_from_error,
    reported_prompt_tokens,
)
from domyn.agents.llm.context_window import (
    adopt_stated_window,
    has_assumed_window,
    raise_assumed_window,
    window_is_lower_bound,
)
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.counts import (
    _ANCHOR_RATIO,
    _deployment,
    _rescale,
)
from domyn.agents.planner_strategy.context_management.compaction.estimation import (
    HeuristicEstimator,
)
from domyn.agents.planner_strategy.context_management.compaction.exclusion import (
    CONVERSATION_TOO_LONG,
    REQUEST_TOO_LONG,
    _with_exclusion_notes,
    current_request_id,
)
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    is_request,
    last_requests,
)
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
    CompactionPlan,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.pruning import ToolResultPruner
from domyn.agents.planner_strategy.context_management.compaction.state import (
    add_to_record,
    read_anchor,
    read_record,
    record_exclusion,
    record_summary,
    save_anchor,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.agentic import (
    AgenticCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.summaries import restore_summaries
from domyn.agents.planner_strategy.context_management.compaction.usage import (
    CONTEXT_USAGE_METADATA_KEY,
    measure,
)
from domyn.agents.planner_strategy.context_management.compaction.window import (
    _context_window,
    _reserve,
    _threshold,
    _threshold_floor,
)


def _history_text_size(event: Any) -> int:
    """How much text an event contributes, measured where it actually lives.

    A tool result keeps its payload in ``action.observation``, not in ``content``
    — measuring ``content`` would find almost nothing and the manual compaction
    would decide there was never anything worth dropping.
    """
    action = getattr(event, "action", None)
    observation = getattr(action, "observation", None) if action else None
    if observation:
        return len(str(observation))
    parts = getattr(event, "content", None) or []
    return sum(len(getattr(part, "text", "") or "") for part in parts)


class Compactor(BaseModel):
    """Measures, decides, and on request shortens.

    It is **not** a ``ContextManager`` wrapping another one, and the first draft
    was. The flaw in that shape: ``get_context`` is not a generator, so a
    compaction hidden inside it cannot emit events — and the only way to let a
    front-end know was to pass a note through ``context.state``, i.e. a service
    channel instead of the framework's own. For an operation that loses
    information and will take seconds, being invisible is a defect.

    So a planner drives it in five lines: ask whether it is needed, announce,
    apply, announce the result. The six ``ContextManager`` classes stay untouched.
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

        window = _context_window(agent)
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
        *,
        window: int | None,
        key: str | None = None,
    ) -> Budget:
        """The request measured: estimated, plus the correction the provider's last
        count gives it. ``window`` ``None`` after a rejection: not the model's window
        then, but the one whose threshold is half the request, which is all a strategy
        reads from it."""
        conversation = int(self.estimator.estimate_messages(messages))
        fixed = int(self.estimator.estimate_messages(turn_context or []))
        fixed += int(self.estimator.estimate_tool_definitions(tool_defs or []))
        correction, base = self._anchor(state, agent, key)
        current = conversation + fixed + correction
        reserve = _reserve(self.policy, agent)
        return Budget(
            context_window=window if window is not None else reserve + current // 2,
            reserve_tokens=reserve,
            current_tokens=current,
            fixed_tokens=fixed,
            message_tokens=conversation,
            correction_tokens=correction,
            correction_base_tokens=base,
            threshold_floor_tokens=(
                _threshold_floor(self.policy, agent, window, reserve) if window is not None else 0
            ),
            max_context_tokens=self._threshold_cap,
            target_tokens=None if self.strategy.caps_threshold else self._target_tokens,
            estimator=self.estimator,
        )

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

    def observe(
        self,
        usage: dict[str, Any] | None,
        measured: dict[str, Any] | None,
        state: dict[str, Any] | None,
        agent_name: str,
        provider: Any = None,
    ) -> bool:
        """Remember what the provider counted for the request just answered, and say
        whether it was kept.

        ``measured`` is the ``usage_metadata`` that went out with that request. From
        then on the size of a request is the provider's count of the last one plus
        an estimate of what was added since: the error of the estimate stays on the
        addition, instead of on the whole conversation. Arithmetically it is the
        estimate plus a fixed correction, reported minus estimated, kept for the
        rendering it was counted on (carried over a compaction, see ``run``) and for
        ``provider``'s deployment alone.

        Not the calibration this replaces: that multiplied every estimate by a
        ratio learned on other text, so prose made dense text look small.

        The model took the request and answered it, so a window assumed for ``provider``
        smaller than the two counts together is raised to them (`raise_assumed_window`).
        """
        reported = reported_prompt_tokens(usage)
        raw = (measured or {}).get(CONTEXT_USAGE_METADATA_KEY) or {}
        estimated = int(raw.get("message_tokens") or 0) + int(
            raw.get("tool_definition_tokens") or 0
        )
        if state is None or reported is None or estimated <= 0:
            return False
        low, high = _ANCHOR_RATIO
        if not low <= reported / estimated <= high:
            get_logger().warning(
                f"provider token count ignored for {agent_name}: {reported} reported "
                f"against {estimated} estimated"
            )
            return False
        answer = TokenUsage.from_provider(usage)
        raise_assumed_window(provider, reported + ((answer and answer.output_tokens) or 0))
        save_anchor(
            state,
            agent_name,
            {
                "reported": reported,
                "estimated": estimated,
                "generation": read_record(state, agent_name).generation,
                "deployment": _deployment(provider),
            },
        )
        return True

    def _anchor(
        self, state: dict[str, Any] | None, agent: Any, key: str | None = None
    ) -> tuple[int, int]:
        """``(correction, the estimate it was measured on)`` for the history as it
        renders now. ``(0, 0)`` without a count, after a change to the record that
        did not carry it, or when another deployment counted it: a ``/model``, a
        conversation resumed on another model, a model the gateway replaced."""
        name = key or getattr(agent, "name", None)
        if not state or not name:
            return 0, 0
        anchor = read_anchor(state, name)
        if not isinstance(anchor, dict):
            return 0, 0
        if anchor.get("generation") != read_record(state, name).generation:
            return 0, 0
        if anchor.get("deployment") != _deployment(getattr(agent, "llm_provider", None)):
            return 0, 0
        try:
            reported, estimated = int(anchor["reported"]), int(anchor["estimated"])
        except (KeyError, TypeError, ValueError):
            return 0, 0
        return reported - estimated, estimated

    def _carry_anchor(
        self, state: dict[str, Any] | None, agent_name: str, generation: int, dropped: int
    ) -> int:
        """Carry the last count over a compaction that dropped ``dropped`` estimated
        tokens of the conversation; return how much of the correction went with them.

        Without it a compaction retired the count, and the request it produced went
        out measured on the estimate alone, while the compaction had judged it with
        the whole correction: two bases for one request. Carried, the request that
        goes out, a recovery from its rejection and the result reported all read the
        same number until the next response counts again. Only a count that described
        the rendering before the compaction (``generation``) is carried.
        """
        if state is None:
            return 0
        anchor = read_anchor(state, agent_name)
        now = read_record(state, agent_name).generation
        if not isinstance(anchor, dict) or anchor.get("generation") != generation:
            return 0
        if now == generation:
            return 0
        try:
            reported, estimated = int(anchor["reported"]), int(anchor["estimated"])
        except (KeyError, TypeError, ValueError):
            return 0
        correction, base = _rescale(reported - estimated, estimated, dropped)
        save_anchor(
            state,
            agent_name,
            {**anchor, "reported": base + correction, "estimated": base, "generation": now},
        )
        return reported - estimated - correction

    def carry_count(
        self, state: dict[str, Any] | None, key: str, generation: int, dropped: int
    ) -> int:
        """Carry the provider's last count over a change to the record made outside
        ``run`` (``compact_context``): ``_carry_anchor``."""
        return self._carry_anchor(state, key, generation, dropped)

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

    def replay(
        self, messages: list[LLMMessage], state: dict[str, Any] | None, agent_name: str
    ) -> list[LLMMessage]:
        """Re-apply what has already been dropped for this agent.

        Called on every render, before the threshold is even considered, because
        the message list is rebuilt from events each turn and would otherwise
        arrive with the full text restored. Cheap when the record is empty, which
        is the common case.
        """
        record = read_record(state, agent_name)
        if not record.pruned_event_ids and not record.summaries and not record.excluded:
            return messages

        out = messages
        if record.summaries:
            # The summaries go back first. They remove messages, so pruning what
            # survives afterwards is both cheaper and correct — pruning messages
            # that are about to disappear would be work thrown away.
            out = restore_summaries(out, record.summaries)

        if record.excluded:
            out = _with_exclusion_notes(out, record.excluded)

        if record.pruned_event_ids:
            # The strategy's own pruner when it has one, so the placeholder text
            # stays identical to what the threshold path writes. A fallback when
            # it does not — including `noop`: a decision already taken stands
            # regardless of which strategy is mounted now, and un-pruning on a
            # configuration change would restore text the agent has already been
            # told is gone.
            pruner = getattr(self.strategy, "pruner", None) or ToolResultPruner()
            out, pruned, _ = pruner.prune_recorded(out, set(record.pruned_event_ids))
            if pruned:
                get_logger().debug(
                    f"replayed {pruned} previously dropped tool outputs for {agent_name}"
                )
        return out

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
        the share of the measured correction that went with it (``_carry_anchor``).

        Returns the event to show, always: "nothing to compact" is an answer, and
        a command that stays silent looks broken. The record is ``key``'s
        (``compaction_key``), ``agent_name``'s when not given.
        """
        author, agent_name = agent_name, key or agent_name
        candidates = [
            event
            for event in events
            if getattr(event, "event_type", None)
            in (ExecutionEventType.TOOL_END, ExecutionEventType.AGENT_END)
            and getattr(event, "event_id", None)
        ]
        already = set(read_record(state, agent_name).pruned_event_ids)
        older = candidates[: -self.policy.keep_recent_tool_results or None]
        chosen = [
            event.event_id
            for event in older
            if event.event_id not in already
            and _history_text_size(event) > self.policy.prune_tool_results_over_chars
        ]

        def size() -> int | None:
            if rendered is None:
                return None
            return self.tokens_after(self.replay(rendered, state, agent_name))

        generation = read_record(state, agent_name).generation
        before = size()
        if chosen:
            add_to_record(state, agent_name, chosen)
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
        after = size()
        if before is not None and after is not None:
            dropped = before - after
            metadata["tokens_saved"] = dropped + self._carry_anchor(
                state, agent_name, generation, dropped
            )

        get_logger().info(f"manual compaction for {agent_name}: {len(chosen)} events recorded")
        return BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTED,
            author=author,
            content=[Part(text=note)],
            metadata=metadata,
        )

    def tokens_after(self, messages: list[LLMMessage]) -> int:
        return int(self.estimator.estimate_messages(messages))

    # --- for a planner to use ---------------------------------------------
    #
    # The `yield` has to live in the planner's generator, but everything else
    # lives here. The reason is concrete: `ToolUseWithThoughtPlannerStrategy` was
    # a full copy of its parent's loop, so logic written inside one of them was
    # silently missing from the other — which is exactly how this measurement
    # came to not work on the planner the CLI actually uses. They share one loop
    # now; keeping the logic here still keeps it usable by any other planner.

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
            else self.tokens_after(outcome.messages)
        )
        generation = read_record(state, key).generation
        if outcome.pruned_event_ids:
            # Recorded so the automatic path is monotonic too: without this the
            # same decision is recomputed every turn and reverses itself the
            # moment the conversation dips back below the threshold.
            add_to_record(state, key, outcome.pruned_event_ids)
        if outcome.summary and outcome.summarized_event_ids:
            # The expensive one. Recorded so it is paid for once: re-summarizing
            # every render would cost a request per turn and hand the model a
            # different context each time for the same history.
            record_summary(
                state,
                key,
                outcome.summary,
                outcome.summarized_event_ids,
                outcome.reasoning_summary,
                summary_id=outcome.summary_id,
            )
        if plan.budget is not None:
            # The next request is measured on the rendering this produced: carried,
            # the count keeps the share of its correction that belongs to the text
            # kept, which is the share `after` was computed with.
            self._carry_anchor(
                state,
                key,
                generation,
                plan.budget.message_tokens - self.tokens_after(outcome.messages),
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
        """The context measurement, ready for ``LLM_START`` metadata.

        ``turn_context`` is what the turn injected into ``messages``; the recalled
        memories in it are counted apart, so a front-end can say how much of the
        request they are. The total is the same.

        Computed like ``assess`` computes its total, so the usage a front-end
        shows and the number the threshold is checked against are one number.
        Threshold and strategy name only when a compaction will actually happen:
        a threshold announced and never reached is misinformation. Against a window that is
        a lower bound only a rejection compacts (`waits_for_rejection`), or
        ``max_context_tokens``, which is then the threshold: without it, the strategy is
        named without a threshold.
        """
        window = _context_window(agent)
        memory = [m for m in (turn_context or []) if getattr(m, "part", None) == "memory"]
        threshold = None
        lower_bound = window_is_lower_bound(getattr(agent, "llm_provider", None))
        if self.active and window is not None:
            # The same cap `_budget` gives the threshold: under a strategy that lets
            # the model compact (`caps_threshold` false) the policy's cap is the size
            # the model is asked to keep under, not the threshold checked here.
            cap = self._threshold_cap
            reserve = _reserve(self.policy, agent)
            floor = _threshold_floor(self.policy, agent, window, reserve)
            threshold = _threshold(window, reserve, floor, cap)
            # A lower bound is no limit: the cap alone compacts, at its own size even
            # when the window less the reserve is smaller.
            if lower_bound:
                threshold = cap
        usage = measure(
            messages,
            tool_defs,
            memory_tokens=self.estimator.estimate_messages(memory) if memory else 0,
            memory_entries=sum(
                1
                for m in memory
                for line in str(m.content or "").splitlines()
                if line.startswith("- ")
            ),
            estimator=self.estimator,
            context_window=window,
            threshold_tokens=threshold,
            strategy=self.strategy_name,
            correction_tokens=self._anchor(state, agent, key)[0],
        )
        get_logger().debug(
            f"context usage: {usage.total_tokens} tokens "
            f"({usage.message_tokens} messages + {usage.tool_definition_tokens} "
            f"definitions of {len(tool_defs or [])} tools, estimated; "
            f"{usage.correction_tokens:+d} measured), window "
            f"{usage.context_window or 'unknown'}"
        )
        return {CONTEXT_USAGE_METADATA_KEY: usage.model_dump()}

    # --- messages no request can carry ---------------------------------------
    #
    # A message larger than the window is not shortened: it is excluded from every
    # later request, a one-line note in its place, or every request would carry it
    # and be rejected.

    def oversized_requests(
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
        ``include_assumed``). Each is counted together with what every request carries (system
        prompt, turn context, tool definitions) when ``window_stated``; alone when
        ``window`` is half a rejected request, which already holds all that."""
        context_window = window
        limit = window
        if window is None and (
            include_assumed or not has_assumed_window(getattr(agent, "llm_provider", None))
        ):
            context_window = _context_window(agent)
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
        budget: Budget | None = None,
    ) -> bool:
        """Whether compaction waits for a rejection to say where an assumed window is: for
        a request a declared window of its size would refuse, or once the window is a
        lower bound (`window_is_lower_bound`). A request over ``max_context_tokens`` (``budget``'s) is compacted all the same:
        the cap is a choice, not a guess."""
        provider = getattr(agent, "llm_provider", None)
        if not has_assumed_window(provider) or (budget is not None and budget.over_cap):
            return False
        return window_is_lower_bound(provider) or bool(
            self.oversized_requests(messages, agent, tool_defs, turn_context, include_assumed=True)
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
        rejected: bool = False,
        own_requests: set[str] | None = None,
    ) -> tuple[list[LLMMessage], BaseEvent | None]:
        """Exclude the ``oversized_requests`` and return the messages without them, with
        the event to yield (``None`` when none is over). The event is a
        ``REQUEST_TOO_LONG`` refusal ending the turn when the agent's current request is
        among them (see ``own_requests``), a ``CONTEXT_COMPACTED`` otherwise. A refusal
        quotes ``window`` only when stated; ``rejected`` says a rejection came first."""
        oversized = self.oversized_requests(
            messages, agent, tool_defs, turn_context, window, window_stated
        )
        # Already a note: excluded again, nothing would change and the retry would loop.
        done = read_record(state, key).excluded
        oversized = {k: v for k, v in oversized.items() if k not in done}
        if not oversized:
            return messages, None
        messages = self.exclude(messages, oversized, state, key)
        current = current_request_id(messages, own_requests)
        if current in oversized:
            window = window or _context_window(agent)
            return messages, self.request_too_long_refusal(
                oversized[current], window if window_stated else None, agent.name, rejected
            )
        return messages, self.exclusion_event(oversized, agent.name)

    def exclude_last_or_refuse(
        self,
        conversation: list[LLMMessage],
        state: dict[str, Any] | None,
        key: str,
        author: str,
        rejected_tokens: int,
        own_requests: set[str] | None = None,
    ) -> BaseEvent:
        """The event for a rejected request nothing could shorten. When the last message
        is a request over half the rejected one (``rejected_tokens``, estimated), it is
        excluded: the turn ends if it is the agent's current request (``own_requests``),
        and goes on without it otherwise. Else the turn ends with
        ``CONVERSATION_TOO_LONG``: a smaller message is not to blame."""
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
                return self.exclusion_event(excluded, author)
            return self.refusal(
                REQUEST_TOO_LONG,
                "The model rejected the request as too long, and the conversation cannot be "
                "shortened further: the request was not sent, and is left out of this "
                "conversation. A shorter one, or a file to read instead, can be sent.",
                author,
                rejected=True,
            )
        return self.refusal(
            CONVERSATION_TOO_LONG,
            "The model rejected the request as too long, and the conversation cannot be "
            "shortened further. Start a new conversation.",
            author,
            rejected=True,
        )

    def exclude(
        self,
        messages: list[LLMMessage],
        excluded: dict[str, int],
        state: dict[str, Any] | None,
        key: str,
    ) -> list[LLMMessage]:
        """Record ``excluded`` for ``key`` and return ``messages`` without their text:
        every later request replays it (``replay``). The measured correction is retired
        with the change, as for any change to the record not made by ``run``."""
        record_exclusion(state, key, excluded)
        get_logger().info(f"{len(excluded)} message(s) too long for the window excluded")
        return _with_exclusion_notes(messages, excluded)

    def refusal(self, code: str, text: str, author: str, rejected: bool = False) -> BaseEvent:
        """The event ending a turn whose request cannot be sent (``REQUEST_TOO_LONG``,
        ``CONVERSATION_TOO_LONG``), with ``rejected`` in its metadata when the provider
        rejected it: the window in use is then no fact about the model."""
        return BaseEvent(
            event_type=ExecutionEventType.ERROR_OCCURRED,
            author=author,
            content=[Part(text=text)],
            error_code=code,
            error_message=text,
            metadata={"rejected": True} if rejected else {},
        )

    def request_too_long_refusal(
        self, tokens: int, window: int | None, author: str, rejected: bool = False
    ) -> BaseEvent:
        """The request alone is over the window, quoted only when known: a stand-in for
        one (half a rejected request) is no fact about the model."""
        size = (
            f"the model's context window holds {window:,}"
            if window
            else "the model rejected the request as too long"
        )
        return self.refusal(
            REQUEST_TOO_LONG,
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
