"""How large a request is, and the threshold it is checked against: ``ContextMeter``."""

from typing import Any

from domyn.agents.llm.base import LLMMessage, TokenUsage, reported_prompt_tokens
from domyn.agents.llm.context_window import raise_assumed_window, window_is_lower_bound
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.counts import (
    ANCHOR_RATIO,
    ProviderCount,
    rescale,
    stored_deployment,
)
from domyn.agents.planner_strategy.context_management.compaction.estimation import TokenEstimator
from domyn.agents.planner_strategy.context_management.compaction.plan import Budget
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.usage import (
    CONTEXT_USAGE_METADATA_KEY,
    measure,
)
from domyn.agents.planner_strategy.context_management.compaction.window import (
    compaction_threshold,
    context_window_of,
    reply_reserve,
    threshold_floor,
)


class ContextMeter:
    """Measures a request: its size, estimated and corrected by the provider's count of
    the last one, and the threshold it is checked against.

    Keeps only that count in ``context.state``. What depends on the record or on the
    strategy is given to it as values: the record's ``generation``, the ``cap`` on the
    threshold, the ``target`` the usage line asks for, the ``strategy`` that compacts.
    """

    def __init__(self, estimator: TokenEstimator, policy: CompactionPolicy) -> None:
        self.estimator = estimator
        self.policy = policy

    def tokens(self, messages: list[LLMMessage]) -> int:
        """``messages`` as estimated, with no correction."""
        return int(self.estimator.estimate_messages(messages))

    def budget(
        self,
        messages: list[LLMMessage],
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
        state: dict[str, Any] | None,
        agent: Any,
        window: int | None,
        key: str | None,
        generation: int,
        cap: int | None,
        target: int | None,
    ) -> Budget:
        """The request measured: estimated, plus the correction the provider's last
        count gives it. ``window`` ``None`` after a rejection: not the model's window
        then, but the one whose threshold is half the request, which is all a strategy
        reads from it."""
        conversation = self.tokens(messages)
        fixed = self.tokens(turn_context or [])
        fixed += int(self.estimator.estimate_tool_definitions(tool_defs or []))
        correction, base = self.correction(state, agent, key, generation)
        current = conversation + fixed + correction
        reserve = reply_reserve(self.policy, agent)
        return Budget(
            context_window=window if window is not None else reserve + current // 2,
            reserve_tokens=reserve,
            current_tokens=current,
            fixed_tokens=fixed,
            message_tokens=conversation,
            correction_tokens=correction,
            correction_base_tokens=base,
            threshold_floor_tokens=(
                threshold_floor(self.policy, agent, window, reserve) if window is not None else 0
            ),
            max_context_tokens=cap,
            target_tokens=target,
            estimator=self.estimator,
        )

    def usage(
        self,
        messages: list[LLMMessage],
        tool_defs: list[dict[str, Any]] | None,
        agent: Any,
        state: dict[str, Any] | None,
        turn_context: list[LLMMessage] | None,
        key: str | None,
        generation: int,
        strategy: str | None,
        cap: int | None,
    ) -> dict[str, Any]:
        """The context measurement, ready for ``LLM_START`` metadata.

        ``turn_context`` is what the turn injected into ``messages``; the recalled
        memories in it are counted apart, so a front-end can say how much of the
        request they are. The total is the same.

        Computed like ``budget`` computes its total, so the usage a front-end shows and
        the number the threshold is checked against are one number. Threshold only when
        a compaction will actually happen (``strategy``, ``None`` when none will): a
        threshold announced and never reached is misinformation. Against a window that
        is a lower bound only a rejection compacts (``OversizeGuard.waits_for_rejection``),
        or ``cap``, which is then the threshold: without it, the strategy is named
        without a threshold.
        """
        window = context_window_of(agent)
        memory = [m for m in (turn_context or []) if getattr(m, "part", None) == "memory"]
        threshold = None
        if strategy is not None and window is not None:
            reserve = reply_reserve(self.policy, agent)
            floor = threshold_floor(self.policy, agent, window, reserve)
            threshold = compaction_threshold(window, reserve, floor, cap)
            # A lower bound is no limit: the cap alone compacts, at its own size even
            # when the window less the reserve is smaller.
            if window_is_lower_bound(getattr(agent, "llm_provider", None)):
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
            strategy=strategy,
            correction_tokens=self.correction(state, agent, key, generation)[0],
        )
        get_logger().debug(
            f"context usage: {usage.total_tokens} tokens "
            f"({usage.message_tokens} messages + {usage.tool_definition_tokens} "
            f"definitions of {len(tool_defs or [])} tools, estimated; "
            f"{usage.correction_tokens:+d} measured), window "
            f"{usage.context_window or 'unknown'}"
        )
        return {CONTEXT_USAGE_METADATA_KEY: usage.model_dump()}

    def observe(
        self,
        usage: dict[str, Any] | None,
        measured: dict[str, Any] | None,
        state: dict[str, Any] | None,
        agent_name: str,
        generation: int,
        provider: Any = None,
    ) -> bool:
        """Remember what the provider counted for the request just answered, and say
        whether it was kept.

        ``measured`` is the ``usage`` that went out with that request. From then on the
        size of a request is the provider's count of the last one plus an estimate of
        what was added since: the error of the estimate stays on the addition, instead
        of on the whole conversation. Arithmetically it is the estimate plus a fixed
        correction, reported minus estimated, kept for the rendering it was counted on
        (``generation``, carried over a compaction by ``carry``) and for ``provider``'s
        deployment alone.

        Not the calibration this replaces: that multiplied every estimate by a ratio
        learned on other text, so prose made dense text look small.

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
        low, high = ANCHOR_RATIO
        if not low <= reported / estimated <= high:
            get_logger().warning(
                f"provider token count ignored for {agent_name}: {reported} reported "
                f"against {estimated} estimated"
            )
            return False
        answer = TokenUsage.from_provider(usage)
        raise_assumed_window(provider, reported + ((answer and answer.output_tokens) or 0))
        ProviderCount(
            reported=reported,
            estimated=estimated,
            generation=generation,
            deployment=stored_deployment(provider),
        ).save(state, agent_name)
        return True

    def correction(
        self, state: dict[str, Any] | None, agent: Any, key: str | None, generation: int
    ) -> tuple[int, int]:
        """``(correction, the estimate it was measured on)`` for the history as it
        renders now (``generation``). ``(0, 0)`` without a count, after a change to the
        record that did not carry it, or when another deployment counted it: a
        ``/model``, a conversation resumed on another model, a model the gateway
        replaced."""
        name = key or getattr(agent, "name", None)
        count = ProviderCount.read(state, name) if name else None
        if count is None or count.generation != generation:
            return 0, 0
        if count.deployment != stored_deployment(getattr(agent, "llm_provider", None)):
            return 0, 0
        return count.correction, count.estimated

    def carry(
        self, state: dict[str, Any] | None, key: str, before: int, after: int, dropped: int
    ) -> int:
        """Carry the last count over a change to the record, from generation ``before``
        to ``after``, that dropped ``dropped`` estimated tokens of the conversation;
        return how much of the correction went with them.

        Without it a compaction retired the count, and the request it produced went
        out measured on the estimate alone, while the compaction had judged it with
        the whole correction: two bases for one request. Carried, the request that
        goes out, a recovery from its rejection and the result reported all read the
        same number until the next response counts again. Only a count that described
        the rendering before the change is carried.
        """
        count = ProviderCount.read(state, key)
        if state is None or count is None or count.generation != before or after == before:
            return 0
        correction, base = rescale(count.correction, count.estimated, dropped)
        count.model_copy(
            update={"reported": base + correction, "estimated": base, "generation": after}
        ).save(state, key)
        return count.correction - correction
