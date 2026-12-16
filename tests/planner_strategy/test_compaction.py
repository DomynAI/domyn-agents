"""Tests for firing at the window limit, and for what happens when it fires.

Three groups, in order of how much getting them wrong costs:

1. **when it must NOT fire** — an unrequested intervention loses information
   nobody asked to lose;
2. **where it cuts** — a cut between a tool call and its result produces a
   malformed conversation that providers reject;
3. **what it does when it acts** — deterministic, and without ever calling a
   model.
"""

import json
import re
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from domyn.agents.core import (
    AgentAction,
    BaseEvent,
    ExecutionEventType,
    InteractionContext,
    Part,
    ToolAction,
)
from domyn.agents.llm import LLMMessage, LLMToolCall, ToolCallFunction, VLLMProvider
from domyn.agents.llm.base import BaseLLMProvider, LLMResponse
from domyn.agents.llm.context_window import adopt_stated_window, resolve_context_window
from domyn.agents.llm.custom import CustomLLMProvider
from domyn.agents.llm.openai import OpenAIProvider
from domyn.agents.planner_strategy import HeuristicEstimator, ToolUseContextManager
from domyn.agents.planner_strategy.context_management.compaction.compactor import Compactor
from domyn.agents.planner_strategy.context_management.compaction.config import (
    CompactionConfig,
    build_compactor,
)
from domyn.agents.planner_strategy.context_management.compaction.exclusion import ExclusionError
from domyn.agents.planner_strategy.context_management.compaction.ledger import Ledger
from domyn.agents.planner_strategy.context_management.compaction.messages import SUMMARY_MARKER
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.pruning import ToolResultPruner
from domyn.agents.planner_strategy.context_management.compaction.strategies.agentic import (
    DEFAULT_FALLBACK_PRUNE_TARGET,
    DEFAULT_TARGET_TOKENS,
    AgenticCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.noop import (
    NoOpCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.prune_only import (
    PruneOnlyCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.splitter import (
    TokenBudgetSplitter,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.two_phase import (
    TwoPhaseCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.usage import (
    CONTEXT_USAGE_METADATA_KEY,
)
from domyn.agents.planner_strategy.context_management.compaction.window import (
    DEFAULT_RESERVE_TOKENS,
)
from domyn.agents.tools.read_tool_result import read_tool_result


class _Provider:
    def __init__(self, window: int | None) -> None:
        self.context_window = window


class _Agent:
    def __init__(self, window: int | None) -> None:
        self.llm_provider = _Provider(window)
        self.name = "Assistant"


def _msg(role: str, text: str, **kw: Any) -> LLMMessage:
    return LLMMessage(role=role, content=text, **kw)


def _call(name: str = "run_command") -> LLMToolCall:
    return LLMToolCall(
        id="call_1", type="function", function=ToolCallFunction(name=name, arguments="{}")
    )


def _long(chars: int, marker: str = "x") -> str:
    return marker * chars


def _conversation(turns: int, result_chars: int = 4_000) -> list[LLMMessage]:
    """A plausible session: system, then turns with one tool call each."""
    messages = [_msg("system", "instructions")]
    for i in range(turns):
        messages.append(_msg("user", f"question {i}"))
        messages.append(LLMMessage(role="assistant", content=None, tool_calls=[_call()]))
        messages.append(
            LLMMessage(
                role="tool",
                content=f"exit code: 0\n{_long(result_chars)}",
                tool_call_id="call_1",
                name="run_command",
                source_event_id=f"evt_{i}",
            )
        )
        messages.append(_msg("assistant", f"answer {i}"))
    return messages


def _active(**policy: Any) -> Compactor:
    """A compactor that will actually act, for tests about anything else.

    Explicit because the default strategy is inert: with it, `assess` short-
    circuits on "no strategy" and a test meaning to exercise the window or the
    threshold would silently measure something else.
    """
    return Compactor(strategy=PruneOnlyCompaction(), policy=CompactionPolicy(**policy))


class TestWhenItMustNotFire:
    """Every case here is an intervention that would be a defect."""

    def test_unknown_window(self) -> None:
        """The case of every provider that does not declare one — that is, today,
        on vLLM. An invented threshold would compress when it need not."""
        plan = _active().assess(_conversation(50), _Agent(None))
        assert plan.needed is False
        assert plan.reason and "unknown" in plan.reason

    def test_disabled_by_configuration(self) -> None:
        compactor = Compactor(
            strategy=PruneOnlyCompaction(), policy=CompactionPolicy(enabled=False)
        )
        assert compactor.assess(_conversation(50), _Agent(1_000)).needed is False

    def test_below_threshold(self) -> None:
        plan = _active(reserve_tokens=1_000).assess(
            _conversation(1, result_chars=100), _Agent(100_000)
        )
        assert plan.needed is False

    def test_exactly_on_the_threshold_does_not_fire(self) -> None:
        """`>` and not `>=`: on the exact threshold the request still fits."""
        # Long enough that the reserve leaves more than the tenth of the window the
        # threshold never goes below (`TestTheThresholdFloor`).
        messages = [_msg("user", _long(3_000))]
        exact = HeuristicEstimator().estimate_messages(messages)
        plan = _active(reserve_tokens=1_000).assess(messages, _Agent(exact + 1_000))
        assert plan.threshold_tokens == exact
        assert plan.needed is False

    def test_one_token_over_the_threshold_fires(self) -> None:
        messages = [_msg("user", _long(3_000))]
        exact = HeuristicEstimator().estimate_messages(messages)
        plan = _active(reserve_tokens=1_000).assess(messages, _Agent(exact + 1_000 - 1))
        assert plan.needed is True

    def test_what_travels_with_the_conversation_counts_toward_the_threshold(self) -> None:
        """Tool definitions and the turn's injected context go out with every
        request. Leaving them out of the decision is how a CLI said "compaction
        in ~0 tokens" while the next request went out uncompacted."""
        messages = [_msg("user", _long(300))]
        exact = HeuristicEstimator().estimate_messages(messages)
        agent = _Agent(exact + 1_000)  # the conversation alone sits on the threshold
        compactor = _active(reserve_tokens=1_000)
        assert compactor.assess(messages, agent).needed is False

        skills = [_msg("assistant", "the skills index")]
        tools = [{"type": "function", "function": {"name": "t", "description": "d"}}]
        assert compactor.assess(messages, agent, turn_context=skills).needed is True
        assert compactor.assess(messages, agent, tool_defs=tools).needed is True

    def test_a_long_conversation_on_a_large_window_does_not_fire(self) -> None:
        """Proof that in practice nobody notices: fifty turns with 4k-character
        outputs sit comfortably inside 200k tokens."""
        plan = _active().assess(_conversation(50), _Agent(200_000))
        assert plan.needed is False, f"{plan.current_tokens} tokens crossed the threshold"


class TestWhereItCuts:
    def test_never_between_a_call_and_its_result(self) -> None:
        """The constraint that dominates all others: a model handed the result of
        a call it cannot see receives a malformed conversation, and providers
        reject it."""
        splitter = TokenBudgetSplitter()
        estimator = HeuristicEstimator()
        for keep in range(200, 4_000, 137):
            split = splitter.split(
                _conversation(12, result_chars=500),
                policy=CompactionPolicy(keep_recent_tokens=keep),
                estimator=estimator,
            )
            if not split.tail:
                continue
            first = split.tail[0]
            assert not (first.role == "tool" or first.tool_call_id), (
                f"with keep={keep} the tail starts with an orphaned result"
            )
            if split.middle:
                assert not split.middle[-1].tool_calls, (
                    f"with keep={keep} the middle ends with an orphaned call"
                )

    def test_the_head_is_protected(self) -> None:
        split = TokenBudgetSplitter().split(
            _conversation(20),
            policy=CompactionPolicy(keep_recent_tokens=100, protect_first_n=1),
            estimator=HeuristicEstimator(),
        )
        assert split.head[0].role == "system"
        assert len(split.head) == 2  # system + first message

    def test_nothing_to_cut_means_no_middle(self) -> None:
        split = TokenBudgetSplitter().split(
            [_msg("system", "s"), _msg("user", "hello")],
            policy=CompactionPolicy(),
            estimator=HeuristicEstimator(),
        )
        assert split.has_middle is False

    def test_an_empty_list(self) -> None:
        split = TokenBudgetSplitter().split(
            [], policy=CompactionPolicy(), estimator=HeuristicEstimator()
        )
        assert (split.head, split.middle, split.tail) == ([], [], [])


class TestWhatItDoesWhenItActs:
    @pytest.mark.asyncio
    async def test_prune_only_reduces_the_tokens(self) -> None:
        messages = _conversation(20, result_chars=6_000)
        compactor = _active(reserve_tokens=1_000)
        plan = compactor.assess(messages, _Agent(20_000))
        assert plan.needed
        outcome = await compactor.apply(messages, plan)
        assert outcome.changed
        assert compactor.meter.tokens(outcome.messages) < plan.current_tokens

    @pytest.mark.asyncio
    async def test_prune_only_calls_no_model(self, respx_mock: Any) -> None:
        """The property that makes this strategy fit for the critical path:
        `respx` records no outgoing request at all."""
        messages = _conversation(20, result_chars=6_000)
        compactor = _active(reserve_tokens=1_000)
        plan = compactor.assess(messages, _Agent(20_000))
        await compactor.apply(messages, plan)
        assert len(respx_mock.calls) == 0

    @pytest.mark.asyncio
    async def test_it_does_not_touch_the_tail(self) -> None:
        messages = _conversation(20, result_chars=6_000)
        compactor = _active(reserve_tokens=1_000, keep_recent_tokens=5_000)
        plan = compactor.assess(messages, _Agent(20_000))
        outcome = await compactor.apply(messages, plan)
        last_result = [m for m in outcome.messages if m.role == "tool"][-1]
        assert "dropped to save context" not in str(last_result.content)

    @pytest.mark.asyncio
    async def test_the_originals_are_not_modified(self) -> None:
        """Additive: a copy is shortened, the source stays whole."""
        messages = _conversation(20, result_chars=6_000)
        before = [str(m.content) for m in messages]
        compactor = _active(reserve_tokens=1_000)
        plan = compactor.assess(messages, _Agent(20_000))
        await compactor.apply(messages, plan)
        assert [str(m.content) for m in messages] == before

    @staticmethod
    def _dropped_message() -> LLMMessage:
        return LLMMessage(
            role="tool",
            content="exit code: 0\n" + _long(5_000),
            tool_call_id="c",
            name="run_command",
            source_event_id="evt_42",
        )

    def test_the_placeholder_says_what_it_was(self) -> None:
        """A bare `[removed]` would make the model re-run the command."""
        pruned, count = ToolResultPruner().prune([self._dropped_message()], over_chars=200)
        assert count == 1
        text = str(pruned[0].content)
        assert "run_command" in text
        assert "exit 0" in text
        assert "2 lines" in text

    @pytest.mark.asyncio
    async def test_a_placeholder_offers_a_read_only_where_one_gives_back_what_it_replaced(
        self,
    ) -> None:
        """Rendered by the context manager, then pruned. A tool's result gives the
        call that reads it again, and a read pruned in turn gives that same read.
        The other tool-role messages, a sub-agent's task and its report, have no
        result to read: a call there could only fail."""
        agent = MagicMock()
        agent.name = "Parent"
        agent.instruction = "Delegate."
        agent.tools = [MagicMock()]
        agent.tools[0].name = "dump"
        agent.planner.use_stop = True  # a sub-agent's report comes as a STOP result
        agent.planner.forward_verbatim_enabled = False
        manager = ToolUseContextManager()
        rows = "".join(f"row {i:04d}\n" for i in range(300))
        delegation = AgentAction(name="Child", call_id="call_child", parameters={"task": rows})
        events = [
            BaseEvent(event_type=ExecutionEventType.USER_INPUT, author="user"),
            BaseEvent(
                event_type=ExecutionEventType.TOOL_START,
                author="Parent",
                action=ToolAction(call_id="call_dump", name="dump", parameters={}),
            ),
            BaseEvent(
                event_type=ExecutionEventType.TOOL_END,
                author="Parent",
                event_id="event_dump",
                action=ToolAction(
                    call_id="call_dump", name="dump", parameters={}, observation=rows
                ),
            ),
        ]

        def context() -> InteractionContext:
            return InteractionContext(
                conversation_id="c",
                user_id="u",
                agent_input=BaseEvent(event_type=ExecutionEventType.USER_INPUT, author="user"),
                conversation_history=list(events),
            )

        read = {"result_id": "event_dump", "offset": 1_000}
        window = read_tool_result(**read, tool_results=manager.tool_results(agent, context()))
        events += [
            BaseEvent(
                event_type=ExecutionEventType.TOOL_START,
                author="Parent",
                action=ToolAction(call_id="call_read", name="read_tool_result", parameters=read),
            ),
            BaseEvent(
                event_type=ExecutionEventType.TOOL_END,
                author="Parent",
                event_id="event_read",
                action=ToolAction(
                    call_id="call_read",
                    name="read_tool_result",
                    parameters=read,
                    observation=window,
                ),
            ),
            BaseEvent(event_type=ExecutionEventType.AGENT_CALL, author="Parent", action=delegation),
            BaseEvent(
                event_type=ExecutionEventType.AGENT_START,
                author="Child",
                action=delegation,
                content=[Part(text=rows)],
            ),
            BaseEvent(
                event_type=ExecutionEventType.AGENT_END, author="Child", content=[Part(text=rows)]
            ),
        ]

        messages = await manager.get_context(context(), agent)
        pruned, _ = ToolResultPruner().prune(messages, over_chars=200)

        results = manager.tool_results(agent, context())
        offered: dict[str, bool] = {}
        for original, placeholder in zip(messages, pruned, strict=True):
            if placeholder is original:
                continue
            call = re.search(
                r'read_tool_result\(result_id="([^"]+)"(?:, offset=(\d+))?\)',
                str(placeholder.content),
            )
            offered[str(original.name)] = call is not None
            if call:
                again = read_tool_result(
                    call.group(1), offset=int(call.group(2) or 0), tool_results=results
                )
                if original.name == "read_tool_result":
                    assert again == original.content, "the same read gives the same text"
                else:
                    assert again.startswith(str(original.content))
        assert offered == {"dump": True, "read_tool_result": True, "Child": False, "STOP": False}

    def test_it_does_not_prune_small_results(self) -> None:
        message = LLMMessage(role="tool", content="ok", tool_call_id="c", name="t")
        _, count = ToolResultPruner().prune([message], over_chars=200)
        assert count == 0

    def test_pruning_is_idempotent(self) -> None:
        """The placeholder is short, so a second pass leaves it alone."""
        messages = _conversation(5, result_chars=5_000)
        once, first = ToolResultPruner().prune(messages, over_chars=200)
        twice, second = ToolResultPruner().prune(once, over_chars=200)
        assert first > 0 and second == 0
        assert [str(m.content) for m in once] == [str(m.content) for m in twice]

    @pytest.mark.asyncio
    async def test_nothing_to_prune_means_no_change(self) -> None:
        """`changed=False` rather than a "changed" list identical to the input:
        otherwise the CLI would announce a recovery that never happened."""
        messages = [_msg("system", "s")] + [_msg("user", _long(400)) for _ in range(30)]
        compactor = _active(reserve_tokens=100)
        plan = compactor.assess(messages, _Agent(1_000))
        outcome = await compactor.apply(messages, plan)
        assert outcome.changed is False


class TestFailingWithoutBreaking:
    @pytest.mark.asyncio
    async def test_a_raising_strategy_does_not_kill_the_turn(self) -> None:
        """An oversized request is a smaller problem than a dead turn: the
        provider will reject it with a readable error."""

        class Broken(CompactionStrategy):
            async def compact(self, messages, **kwargs):  # type: ignore[no-untyped-def]
                raise RuntimeError("the strategy is broken")

        messages = _conversation(20, result_chars=6_000)
        compactor = Compactor(strategy=Broken(), policy=CompactionPolicy(reserve_tokens=1_000))
        plan = compactor.assess(messages, _Agent(20_000))
        outcome = await compactor.apply(messages, plan)
        assert outcome.changed is False
        assert outcome.messages == messages

    @pytest.mark.asyncio
    async def test_noop_changes_nothing(self) -> None:
        messages = _conversation(20)
        compactor = Compactor(strategy=NoOpCompaction(), policy=CompactionPolicy(reserve_tokens=1))
        plan = compactor.assess(messages, _Agent(100))
        outcome = await compactor.apply(messages, plan)
        assert outcome.messages == messages and outcome.changed is False


class TestReplacingTheStrategy:
    """The test that matters more than the others: a foreign strategy, injected
    by name, is invoked and its result arrives intact."""

    @pytest.mark.asyncio
    async def test_a_foreign_strategy_is_invoked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(CompactionStrategy, "_registry", dict(CompactionStrategy._registry))
        called: list[bool] = []

        class TestOnly(CompactionStrategy):
            type: ClassVar[str] = "test_only"

            async def compact(self, messages, **kwargs):  # type: ignore[no-untyped-def]
                called.append(True)
                return CompactionOutcome(
                    messages=[LLMMessage(role="user", content="all replaced")],
                    changed=True,
                    note="done my way",
                )

        compactor = Compactor(
            strategy=CompactionStrategy.named("test_only")(),
            policy=CompactionPolicy(reserve_tokens=1),
        )
        plan = compactor.assess(_conversation(3), _Agent(10))
        outcome = await compactor.apply(_conversation(3), plan)

        assert called, "the injected strategy was not invoked"
        assert len(outcome.messages) == 1
        assert outcome.note == "done my way"

    def test_an_unknown_name_raises(self) -> None:
        """Falling back to `noop` would give someone who mistyped a line of
        configuration the illusion of an active compaction."""
        with pytest.raises(ValueError, match="unknown compaction strategy"):
            CompactionStrategy.named("does_not_exist")

    def test_the_shipped_strategies_are_registered(self) -> None:
        assert isinstance(CompactionStrategy.named("noop")(), NoOpCompaction)
        assert isinstance(CompactionStrategy.named("prune_only")(), PruneOnlyCompaction)

    def test_a_subclass_that_sets_no_name_takes_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A subclass written to change one method inherits its parent's ``type``: it
        must not take the parent's name."""
        monkeypatch.setattr(CompactionStrategy, "_registry", dict(CompactionStrategy._registry))

        class QuieterNoOp(NoOpCompaction):
            pass

        assert CompactionStrategy.named("noop") is NoOpCompaction
        assert QuieterNoOp not in CompactionStrategy._registry.values()


class TestTheThreshold:
    def test_without_a_floor_a_reserve_over_the_window_gives_zero(self) -> None:
        """Never negative. Only the stand-in window of a rejection has no floor."""
        budget = Budget(
            context_window=100,
            reserve_tokens=16_384,
            current_tokens=1,
            estimator=HeuristicEstimator(),
        )
        assert budget.threshold_tokens == 0
        assert budget.over_threshold is True


class TestTheThresholdFloor:
    """A reserve as large as the window put the threshold at zero: every request
    compacted, no tail kept, a summary on every turn, all for no room gained."""

    @staticmethod
    def _agent(window: int, **generation_params: Any) -> Any:
        # The whole window may go to the reply: these tests are about the reserve, not
        # about `max_tokens_share` lowering it (`TestTheReserveAfterTheShare`).
        provider = VLLMProvider(
            url="http://vllm.test/v1/chat/completions",
            model_name="m",
            context_window=window,
            generation_params=generation_params,
            max_tokens_share=1.0,
        )
        return SimpleNamespace(llm_provider=provider, name="Assistant")

    @pytest.mark.parametrize("max_tokens", [32_768, 40_000, 31_000])
    def test_a_reserve_filling_the_window_leaves_a_tenth(self, max_tokens: int) -> None:
        plan = _active().assess([_msg("user", "hi")], self._agent(32_768, max_tokens=max_tokens))
        assert plan.threshold_tokens == 3_276
        assert plan.needed is False

    def test_a_reasonable_reserve_is_untouched(self) -> None:
        """At exactly a tenth left, the floor and the reserve agree."""
        plan = _active().assess([_msg("user", "hi")], self._agent(100_000, max_tokens=90_000))
        assert plan.threshold_tokens == 10_000

    def test_a_declared_reserve_gets_the_floor_too(self) -> None:
        plan = _active(reserve_tokens=200_000).assess(
            [_msg("user", "hi")], self._agent(128_000, max_tokens=2_000)
        )
        assert plan.threshold_tokens == 12_800

    def test_the_tail_is_kept_again(self) -> None:
        plan = _active().assess([_msg("user", "hi")], self._agent(32_768, max_tokens=32_768))
        assert plan.budget is not None
        assert plan.budget.tail_tokens(20_000) > 0

    def test_the_threshold_shown_is_the_one_checked(self) -> None:
        agent = self._agent(32_768, max_tokens=32_768)
        usage = _active().usage_metadata([_msg("user", "hi")], None, agent)
        assert usage[CONTEXT_USAGE_METADATA_KEY]["threshold_tokens"] == 3_276

    def test_a_rejection_still_aims_at_half_the_request(self) -> None:
        """The stand-in window after a rejection has no floor: with one, a reserve
        far larger than the request would put the target above the request itself."""
        messages = _conversation(2)
        plan = _active().overflow_plan(messages, self._agent(32_768, max_tokens=32_768))
        assert plan is not None and plan.budget is not None
        assert plan.threshold_tokens == plan.budget.current_tokens // 2

    def test_it_warns_once_naming_the_setting(self, caplog: pytest.LogCaptureFixture) -> None:
        agent = self._agent(32_768, max_tokens=32_768)
        compactor = _active()
        with caplog.at_level("WARNING", logger="domyn.agents"):
            for _ in range(3):
                compactor.assess([_msg("user", "hi")], agent)
                compactor.usage_metadata([_msg("user", "hi")], None, agent)
        warnings = [r.message for r in caplog.records if "reply reserve" in r.message]
        assert len(warnings) == 1
        assert "`max_tokens`" in warnings[0]
        assert "32768-token window" in warnings[0]
        assert "3276 tokens" in warnings[0]

    def test_a_declared_reserve_is_named_as_such(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING", logger="domyn.agents"):
            _active(reserve_tokens=200_000).assess(
                [_msg("user", "hi")], self._agent(128_000, max_tokens=2_000)
            )
        assert any("`reserve_tokens`" in r.message for r in caplog.records)

    def test_no_warning_when_the_reserve_leaves_room(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger="domyn.agents"):
            _active().assess([_msg("user", "hi")], self._agent(100_000, max_tokens=32_000))
        assert not any("reply reserve" in r.message for r in caplog.records)


class TestTheThresholdCap:
    """`max_context_tokens` compacts a request past it, however large the window."""

    _agent = staticmethod(TestTheThresholdFloor._agent)

    def test_a_larger_window_compacts_at_the_cap(self) -> None:
        plan = _active(max_context_tokens=128_000).assess(
            [_msg("user", "hi")], self._agent(1_048_576, max_tokens=32_000)
        )
        assert plan.threshold_tokens == 128_000

    def test_a_smaller_window_keeps_its_own_threshold(self) -> None:
        plan = _active(max_context_tokens=128_000).assess(
            [_msg("user", "hi")], self._agent(100_000, max_tokens=16_000)
        )
        assert plan.threshold_tokens == 84_000

    def test_a_request_over_the_cap_is_compacted(self) -> None:
        messages = _conversation(30)
        agent = self._agent(1_048_576, max_tokens=1_000)
        assert _active().assess(messages, agent).needed is False
        plan = _active(max_context_tokens=10_000).assess(messages, agent)
        assert plan.needed is True
        assert plan.threshold_tokens == 10_000

    def test_the_cap_wins_over_the_floor(self) -> None:
        """The floor stops an accident; the cap is a choice."""
        plan = _active(max_context_tokens=5_000).assess(
            [_msg("user", "hi")], self._agent(1_048_576, max_tokens=1_000)
        )
        assert plan.threshold_tokens == 5_000

    def test_the_threshold_shown_is_the_one_checked(self) -> None:
        usage = _active(max_context_tokens=128_000).usage_metadata(
            [_msg("user", "hi")], None, self._agent(1_048_576, max_tokens=32_000)
        )
        assert usage[CONTEXT_USAGE_METADATA_KEY]["threshold_tokens"] == 128_000

    def test_the_configuration_sets_it(self) -> None:
        compactor = build_compactor(CompactionConfig(max_context_tokens=128_000))
        assert compactor.policy.max_context_tokens == 128_000
        assert build_compactor(CompactionConfig()).policy.max_context_tokens is None


class TestTheCapUnderAgenticCompaction:
    """Under `agentic` the cap is what the model is asked to keep the context under: the
    automatic compaction, which chooses nothing, waits until a request would not fit
    the window."""

    _agent = staticmethod(TestTheThresholdFloor._agent)

    @staticmethod
    def _agentic(cap: int) -> Compactor:
        return Compactor(
            strategy=AgenticCompaction(), policy=CompactionPolicy(max_context_tokens=cap)
        )

    def test_the_threshold_is_what_the_window_holds(self) -> None:
        plan = self._agentic(128_000).assess(
            [_msg("user", "hi")], self._agent(1_048_576, max_tokens=32_000)
        )
        assert plan.threshold_tokens == 1_048_576 - 32_000
        assert plan.budget is not None
        assert plan.budget.target_tokens == 128_000

    def test_a_request_over_the_cap_is_not_compacted(self) -> None:
        messages = _conversation(30)
        agent = self._agent(1_048_576, max_tokens=1_000)

        assert self._agentic(10_000).assess(messages, agent).needed is False

    def test_a_request_the_window_cannot_hold_is(self) -> None:
        messages = _conversation(30)
        agent = self._agent(20_000, max_tokens=1_000)

        assert self._agentic(10_000).assess(messages, agent).needed is True

    def test_the_threshold_shown_is_the_one_checked(self) -> None:
        usage = self._agentic(128_000).usage_metadata(
            [_msg("user", "hi")], None, self._agent(1_048_576, max_tokens=32_000)
        )
        assert usage[CONTEXT_USAGE_METADATA_KEY]["threshold_tokens"] == 1_048_576 - 32_000


class TestDoNotTrustTheWindowValue:
    """The value comes from an attribute on a foreign object, and several things
    convert to an integer silently.

    This group exists because two tests fell over: their agents were `MagicMock`,
    `int(MagicMock())` is 1, and a one-token window makes every conversation too
    long. Not a production defect, but misplaced trust.
    """

    @pytest.mark.parametrize(
        "window",
        [None, 0, -1, True, False, "128000", 1.5, object()],
        ids=["none", "zero", "negative", "true", "false", "string", "float", "object"],
    )
    def test_a_non_integer_window_leaves_everything_inert(self, window: Any) -> None:
        agent = _Agent(None)
        agent.llm_provider.context_window = window
        plan = _active().assess(_conversation(50), agent)
        assert plan.needed is False
        assert plan.reason and "unknown" in plan.reason

    def test_a_test_double_does_not_switch_compaction_on(self) -> None:
        """The concrete case that broke two other tests: a fake agent must not
        make anything fire just because of how it is built."""
        from unittest.mock import MagicMock

        assert _active().assess(_conversation(10), MagicMock()).needed is False


class TestTheDefaultStrategy:
    """What a bare `Compactor()` does, which is what every planner mounts.

    It acts. The opposite was pinned here while the default was inert, on the
    reasoning that a behaviour change should be opted into; that reasoning
    ignored what the alternative at the threshold actually is — not "leave the
    conversation alone" but a rejected request and a lost turn.

    It is `agentic`, with the values `domyn run-headless` used to set on its own: it
    did better than `two_phase` when the two were evaluated.
    """

    def test_the_default_acts(self) -> None:
        compactor = Compactor()
        assert compactor.active is True
        assert compactor.strategy_name == "agentic"

    def test_the_default_falls_back_to_pruning_first(self) -> None:
        """At the threshold, where the model did not compact, `two_phase` prunes before
        it spends anything, and summarizes once pruning leaves the request above 80%
        of the threshold."""
        strategy = Compactor().strategy
        assert isinstance(strategy, AgenticCompaction)
        assert isinstance(strategy.fallback, TwoPhaseCompaction)
        assert strategy.fallback.prune_target == DEFAULT_FALLBACK_PRUNE_TARGET == 0.8

    def test_the_model_is_asked_to_keep_under_128k_whatever_the_window(self) -> None:
        plan = Compactor().assess(_conversation(10), _Agent(1_000_000))
        assert plan.budget is not None
        assert plan.budget.target_tokens == DEFAULT_TARGET_TOKENS == 128_000
        assert plan.budget.max_context_tokens is None, "the automatic compaction waits"

    def test_the_policy_sets_another_size(self) -> None:
        compactor = Compactor(policy=CompactionPolicy(max_context_tokens=64_000))
        plan = compactor.assess(_conversation(10), _Agent(1_000_000))
        assert plan.budget is not None and plan.budget.target_tokens == 64_000

    def test_an_empty_config_builds_the_same(self) -> None:
        built = build_compactor(CompactionConfig())
        assert isinstance(built.strategy, AgenticCompaction)
        assert built.strategy.target_tokens == DEFAULT_TARGET_TOKENS
        assert isinstance(built.strategy.fallback, TwoPhaseCompaction)
        assert built.strategy.fallback.prune_target == DEFAULT_FALLBACK_PRUNE_TARGET

    def test_two_phase_named_as_the_fallback_is_the_same_fallback(self) -> None:
        built = build_compactor(CompactionConfig(fallback="two_phase"))
        assert isinstance(built.strategy, AgenticCompaction)
        assert isinstance(built.strategy.fallback, TwoPhaseCompaction)
        assert built.strategy.fallback.prune_target == DEFAULT_FALLBACK_PRUNE_TARGET

    def test_two_phase_asked_for_keeps_its_own_defaults(self) -> None:
        """The defaults belong to `agentic`: a configuration an earlier setup wrote,
        naming `two_phase`, gets no cap and stops pruning at the threshold itself."""
        built = build_compactor(CompactionConfig(strategy="two_phase"))
        assert isinstance(built.strategy, TwoPhaseCompaction)
        assert built.strategy.prune_target == 1.0
        assert built.policy.max_context_tokens is None


class TestTheInertStrategy:
    """Opting out stays possible, and stays honest: a CLI announcing a compaction
    that will not happen makes its reader plan around an imaginary threshold."""

    def test_it_is_not_active_and_has_no_name(self) -> None:
        compactor = Compactor(strategy=NoOpCompaction())
        assert compactor.active is False
        assert compactor.strategy_name is None

    def test_it_says_why_it_would_do_nothing(self) -> None:
        plan = Compactor(strategy=NoOpCompaction()).assess(_conversation(50), _Agent(200_000))
        assert plan.needed is False
        assert plan.reason and "no compaction strategy" in plan.reason

    def test_the_strategy_reason_precedes_the_window_reason(self) -> None:
        """Without a strategy, configuring the window would change nothing: the
        message has to name the first thing to fix."""
        plan = Compactor(strategy=NoOpCompaction()).assess(_conversation(10), _Agent(None))
        assert plan.reason and "no compaction strategy" in plan.reason

    def test_a_strategy_that_acts_is_active_and_names_itself(self) -> None:
        compactor = Compactor(strategy=PruneOnlyCompaction())
        assert compactor.active is True
        assert compactor.strategy_name == "prune_only"


class TestOneLongTurnStillCompacts:
    """One request, then tool outputs past the tail budget: the shape of an
    agentic task. The tail used to stretch back to the request, so compaction
    found nothing to do exactly when one turn had filled the window."""

    @staticmethod
    def _long_turn(outputs: int) -> list[LLMMessage]:
        """An earlier exchange, then the last request — outside the protected
        head, where only the tail could have kept it — and its tool outputs."""
        messages = [
            _msg("system", "sys"),
            _msg("user", "an earlier question"),
            _msg("assistant", "an earlier answer"),
            _msg("user", "THE REQUEST"),
        ]
        for index in range(outputs):
            messages.append(LLMMessage(role="assistant", content=None, tool_calls=[_call()]))
            messages.append(
                LLMMessage(
                    role="tool",
                    content=f"exit code: 0\n{_long(6_000)}",
                    tool_call_id="call_1",
                    name="run_command",
                    source_event_id=f"evt_{index}",
                )
            )
        return messages

    @pytest.mark.asyncio
    async def test_its_older_outputs_are_pruned(self) -> None:
        messages = self._long_turn(8)
        compactor = _active(reserve_tokens=1_000)
        plan = compactor.assess(messages, _Agent(12_000))
        assert plan.needed, plan.reason

        outcome = await compactor.apply(messages, plan)

        assert outcome.changed, "the turn's own outputs were out of reach"
        assert "dropped to save context" not in str(outcome.messages[-1].content)
        assert any(m.content == "THE REQUEST" for m in outcome.messages)


class TestPruningDoesNotEatItsOwnPlaceholder:
    def test_a_second_pass_leaves_the_placeholder_intact(self) -> None:
        """Otherwise it writes a placeholder *about* the placeholder — "1 lines",
        no file name, no exit code — destroying the summary that made the drop
        tolerable in the first place."""
        message = LLMMessage(
            role="tool",
            content="exit code: 0\n" + _long(5_000),
            tool_call_id="c",
            name="run_command",
        )
        pruner = ToolResultPruner()
        once, _ = pruner.prune([message], over_chars=200)
        twice, count = pruner.prune(once, over_chars=1)
        assert count == 0
        assert str(twice[0].content) == str(once[0].content)
        assert "run_command" in str(twice[0].content)


def _total(metadata: dict[str, Any]) -> int:
    usage = metadata["context_usage"]
    return int(
        usage["message_tokens"] + usage["tool_definition_tokens"] + usage["correction_tokens"]
    )


def _measured(compactor: Compactor, messages: list[LLMMessage], reported: int) -> dict[str, Any]:
    """State after the provider counted ``reported`` tokens for ``messages``."""
    state: dict[str, Any] = {}
    sent = compactor.usage_metadata(messages, None, _Agent(None), state)
    compactor.meter.observe({"prompt_tokens": reported}, sent, state, "Assistant", 0)
    return state


class TestMeasuringFromTheProvidersCount:
    """The provider counts the request it answered; the next one is that count plus
    an estimate of what was added since. Measured live: chars/3 overcounts prose
    ~1.8x and undercounts UUIDs and hex ~2.4x, so either way the estimate alone
    puts the threshold in the wrong place."""

    def _setup(self, ratio: float) -> tuple[Compactor, dict[str, Any], list[LLMMessage], int]:
        compactor = _active(reserve_tokens=1_000)
        sent = _conversation(2)
        estimated = _total(compactor.usage_metadata(sent, None, _Agent(None)))
        state = _measured(compactor, sent, int(estimated * ratio))
        following = [*sent, _msg("user", "one more question")]
        return compactor, state, following, estimated

    def test_a_count_above_the_estimate_fires_where_the_estimate_would_not(self) -> None:
        compactor, state, following, estimated = self._setup(ratio=2.4)
        alone = _total(compactor.usage_metadata(following, None, _Agent(None)))
        agent = _Agent(1_000 + alone + estimated // 2)

        assert compactor.assess(following, agent).needed is False
        assert compactor.assess(following, agent, state=state).needed is True

    def test_a_count_below_the_estimate_holds_back_where_the_estimate_would_fire(self) -> None:
        compactor, state, following, estimated = self._setup(ratio=0.56)
        alone = _total(compactor.usage_metadata(following, None, _Agent(None)))
        agent = _Agent(1_000 + alone - estimated // 4)

        assert compactor.assess(following, agent).needed is True
        assert compactor.assess(following, agent, state=state).needed is False

    def test_the_indicator_and_the_threshold_still_read_one_number(self) -> None:
        compactor, state, following, _ = self._setup(ratio=2.4)
        agent = _Agent(1_000_000)
        shown = _total(compactor.usage_metadata(following, None, agent, state))
        assert shown == compactor.assess(following, agent, state=state).current_tokens

    def test_a_record_changed_without_carrying_the_count_retires_it(self) -> None:
        """The count described a rendering that changed, and nothing said how much of
        it went: a compaction carries it over, any other change leaves no base."""
        compactor, state, following, _ = self._setup(ratio=2.4)
        agent = _Agent(1_000_000)
        Ledger().add_pruned(state, "Assistant", ["evt_0"])

        retired = compactor.assess(following, agent, state=state).current_tokens
        assert retired == compactor.assess(following, agent).current_tokens

    def test_a_count_on_another_basis_is_ignored(self) -> None:
        """Anthropic's `input_tokens` with a cache in play: 4 tokens of 8,561.
        Trusted, it would read as an empty context that never compacts."""
        compactor = _active(reserve_tokens=1_000)
        sent = _conversation(2)
        state = _measured(compactor, sent, reported=4)
        agent = _Agent(1_000_000)
        assert compactor.assess(sent, agent, state=state).current_tokens == (
            compactor.assess(sent, agent).current_tokens
        )

    def test_a_count_from_another_deployment_is_ignored(self) -> None:
        """A `/model`, a conversation resumed on another model, a model the gateway
        replaced: another tokenizer counts the same text differently."""
        compactor = _active(reserve_tokens=1_000)
        sent = _conversation(2)
        url = "http://llm.test/v1/chat/completions"
        state: dict[str, Any] = {}
        usage = compactor.usage_metadata(sent, None, _Agent(None), state)
        counted_by = VLLMProvider(model_name="qwen", url=url)
        compactor.meter.observe(
            {"prompt_tokens": 2 * _total(usage)}, usage, state, "Assistant", 0, counted_by
        )

        def on(model: str) -> SimpleNamespace:
            provider = VLLMProvider(model_name=model, url=url, context_window=1_000_000)
            return SimpleNamespace(name="Assistant", llm_provider=provider)

        alone = compactor.assess(sent, on("qwen")).current_tokens
        assert compactor.assess(sent, on("qwen"), state=state).current_tokens > alone
        assert compactor.assess(sent, on("deepseek"), state=state).current_tokens == alone


class TestARequestTheModelTook:
    """Its count proves the window at least that large: an assumed window is raised to
    it, a declared one is a choice and is kept."""

    @pytest.mark.parametrize(("assumed", "kept"), [(True, 190_000), (False, 150_000)])
    def test_it_raises_an_assumed_window_only(self, assumed: bool, kept: int) -> None:
        from domyn.agents.llm.context_window import assume_context_window

        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        if assumed:
            assume_context_window(provider, 150_000)
        else:
            provider.context_window = 150_000
        compactor = _active()
        sent = {"context_usage": {"message_tokens": 200_000, "tool_definition_tokens": 0}}

        assert compactor.meter.observe(
            {"prompt_tokens": 190_000}, sent, {}, "Assistant", 0, provider
        )
        assert provider.context_window == kept

    def test_its_answer_counts_too(self) -> None:
        """The window held the request and the answer the model wrote into it."""
        from domyn.agents.llm.context_window import assume_context_window

        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        assume_context_window(provider, 150_000)
        sent = {"context_usage": {"message_tokens": 200_000, "tool_definition_tokens": 0}}
        usage = {"prompt_tokens": 190_000, "completion_tokens": 1_500}

        assert _active().meter.observe(usage, sent, {}, "Assistant", 0, provider)
        assert provider.context_window == 191_500

    def test_a_count_on_another_basis_raises_nothing(self) -> None:
        from domyn.agents.llm.context_window import assume_context_window

        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        assume_context_window(provider, 150_000)
        sent = {"context_usage": {"message_tokens": 20_000, "tool_definition_tokens": 0}}

        assert not _active().meter.observe(
            {"prompt_tokens": 190_000}, sent, {}, "Assistant", 0, provider
        )
        assert provider.context_window == 150_000


class _Logged:
    """Returns the estimates a live run logged, by how many messages a list has, so a
    test can replay that run's numbers exactly."""

    def __init__(self, by_length: dict[int, int]) -> None:
        self.by_length = by_length

    def estimate_messages(self, messages: list[LLMMessage]) -> int:
        return self.by_length[len(messages)]

    def estimate_tool_definitions(self, tool_defs: list[dict[str, Any]]) -> int:
        return 0


class TestTheCorrectionAfterACompaction:
    """The correction belongs to the text it was measured on, so a compaction that drops
    part of that text drops the same share of it. Measured with Qwen3-VL-32B through
    the gateway (window 32768, threshold 16384) on an agent reading hex tool output:
    kept whole, a summary the provider then counted at 12,036 was reported still over
    the limit; dropped whole, a pruning that kept the dense text was reported under it,
    and went out at 22,730."""

    def _budget(self, estimated: int, correction: int, logged: dict[int, int]) -> Budget:
        return Budget(
            context_window=32_768,
            reserve_tokens=16_384,
            current_tokens=estimated + correction,
            message_tokens=estimated,
            correction_tokens=correction,
            correction_base_tokens=estimated,
            estimator=_Logged({10: estimated, **logged}),
        )

    def test_a_compaction_that_kept_the_measured_text_keeps_its_correction(self) -> None:
        """Nothing was pruned: the provider counted the request that went out at 22,730."""
        budget = self._budget(10_147, 12_583, {})
        unchanged = [_msg("user", "x")] * 10
        assert budget.tokens_for(unchanged) == 22_730
        assert budget.fits(unchanged) is False

    def test_a_summary_that_dropped_most_of_it_takes_that_share_along(self) -> None:
        """Counted 12,036 by the provider; with the whole correction it read 18,624."""
        budget = self._budget(9_993, 12_656, {4: 5_968})
        assert budget.fits([_msg("user", "x")] * 4) is True

    def test_a_correction_larger_than_the_threshold_still_leaves_a_tail(self) -> None:
        """Estimated 12,000, counted 30,000. Charged as a fixed cost, the correction left
        no room under the threshold, and a summary took everything up to the last
        request."""
        budget = Budget(
            context_window=32_768,
            reserve_tokens=16_384,
            current_tokens=30_000,
            message_tokens=12_000,
            correction_tokens=18_000,
            correction_base_tokens=12_000,
            estimator=HeuristicEstimator(),
        )
        tail = budget.tail_tokens(20_000)
        assert tail > 0
        assert tail * 30_000 / 12_000 <= budget.threshold_tokens / 2

    @pytest.mark.asyncio
    async def test_the_result_reported_is_what_the_next_request_measures(self) -> None:
        """Retired by the compaction, the count left the request it produced measured on
        the estimate alone, while the compaction had judged it with the whole
        correction: two numbers for one request."""
        compactor = _active(reserve_tokens=1_000, keep_recent_tokens=1_000)
        conversation = _conversation(8)
        agent = _Agent(None)
        state: dict[str, Any] = {}
        sent = compactor.usage_metadata(conversation, None, agent, state)
        compactor.meter.observe(
            {"prompt_tokens": int(_total(sent) * 2.4)}, sent, state, "Assistant", 0
        )
        agent.llm_provider.context_window = 1_000 + _total(sent)
        plan = compactor.assess(conversation, agent, state=state)
        assert plan.needed

        compacted, done = await compactor.run(conversation, plan, state, "Assistant")

        following = compactor.assess(compacted, agent, state=state)
        assert done.metadata["changed"] is True
        assert done.metadata["tokens_after"] == following.current_tokens
        assert done.metadata["sufficient"] is (
            following.current_tokens <= following.budget.threshold_tokens
        )


def _rejection(body: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://llm.test/v1/chat/completions")
    response = httpx.Response(400, request=request, text=body)
    return httpx.HTTPStatusError("400", request=request, response=response)


class TestLearningTheWindowFromARejection:
    """Through an OpenAI-compatible gateway nothing declares the window, and the same
    weights are served with different limits; the rejection states the real one."""

    @pytest.mark.parametrize(
        ("declared", "kept"),
        [(None, 40_960), (150_000, 40_960), (32_000, 32_000)],
        ids=["undeclared", "declared-too-large", "declared-smaller-is-a-choice"],
    )
    def test_the_stated_window_is_adopted(self, declared: int | None, kept: int) -> None:
        agent = _Agent(declared)
        error = _rejection("This model's maximum context length is 40960 tokens.")
        _active().overflow_plan(_conversation(2), agent, error=error)
        assert agent.llm_provider.context_window == kept

    def test_once_learned_the_next_request_is_compacted_before_it_is_rejected(self) -> None:
        agent = _Agent(None)
        compactor = _active(reserve_tokens=1_000)
        conversation = _conversation(6)
        assert compactor.assess(conversation, agent).needed is False, "no window, no threshold"

        error = _rejection("This model's maximum context length is 2000 tokens.")
        compactor.overflow_plan(conversation, agent, error=error)

        assert compactor.assess(conversation, agent).needed is True

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_provider_built_again_for_the_next_turn_starts_from_it(self) -> None:
        """A host that builds its providers for every request: kept on the instance
        alone, the window would go with it, and the next long request would be refused
        again."""
        respx.get("http://llm.test/v1/models").mock(
            return_value=httpx.Response(200, json={"object": "list", "data": []})
        )

        def served() -> VLLMProvider:
            return VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")

        agent = SimpleNamespace(name="Assistant", llm_provider=served())
        assert await resolve_context_window(agent.llm_provider) is None, "reports nothing"

        error = _rejection("This model's maximum context length is 40960 tokens.")
        _active().overflow_plan(_conversation(2), agent, error=error)

        assert await resolve_context_window(served()) == 40_960

    def test_an_assumed_window_is_replaced_even_by_a_larger_one(self) -> None:
        """A guess is no choice: the rejection states the fact."""
        from domyn.agents.llm.context_window import assume_context_window, has_assumed_window

        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        assume_context_window(provider, 150_000)
        agent = SimpleNamespace(name="Assistant", llm_provider=provider)
        error = _rejection("This model's maximum context length is 1048576 tokens.")
        _active().overflow_plan(_conversation(2), agent, error=error)

        assert provider.context_window == 1_048_576
        assert not has_assumed_window(provider)


class TestTheReserveFollowsTheReplyCeiling:
    """A reserve smaller than the `max_tokens` the provider sends let a request
    just under the threshold ask for more than the window holds: rejected by a
    server that checks prompt plus output (vLLM before 0.32, Anthropic), or
    answered cut short by one that clamps the output (vLLM from 0.32)."""

    @staticmethod
    def _agent(window: int, **generation_params: Any) -> Any:
        # The whole window may go to the reply: these tests are about the reserve, not
        # about `max_tokens_share` lowering it (`TestTheReserveAfterTheShare`).
        provider = VLLMProvider(
            url="http://vllm.test/v1/chat/completions",
            model_name="m",
            context_window=window,
            generation_params=generation_params,
            max_tokens_share=1.0,
        )
        return SimpleNamespace(llm_provider=provider, name="Assistant")

    def test_an_unset_reserve_is_the_providers_max_tokens(self) -> None:
        messages = [_msg("user", _long(30_000))]
        exact = HeuristicEstimator().estimate_messages(messages)
        agent = self._agent(exact + 32_000, max_tokens=32_000)
        plan = _active().assess(messages, agent)
        assert plan.threshold_tokens == exact
        assert plan.needed is False
        agent.llm_provider.context_window -= 1
        assert _active().assess(messages, agent).needed is True

    def test_a_smaller_max_tokens_is_reserved_as_it_is(self) -> None:
        plan = _active().assess([_msg("user", "hi")], self._agent(100_000, max_tokens=2_000))
        assert plan.threshold_tokens == 98_000

    def test_a_declared_reserve_wins(self) -> None:
        plan = _active(reserve_tokens=1_000).assess(
            [_msg("user", "hi")], self._agent(100_000, max_tokens=32_000)
        )
        assert plan.threshold_tokens == 99_000

    def test_no_ceiling_is_the_default_reserve(self) -> None:
        provider = VLLMProvider(url="http://vllm.test", model_name="m", context_window=100_000)
        provider.generation_params.pop("max_tokens")
        agent = SimpleNamespace(llm_provider=provider, name="Assistant")
        plan = _active().assess([_msg("user", "hi")], agent)
        assert plan.threshold_tokens == 100_000 - DEFAULT_RESERVE_TOKENS

    def test_a_mocked_provider_does_not_become_a_reserve(self) -> None:
        """`int(MagicMock())` is 1: read as a count, every request would fit."""
        provider = MagicMock()
        provider.context_window = 100_000
        agent = SimpleNamespace(llm_provider=provider, name="Assistant")
        plan = _active().assess([_msg("user", "hi")], agent)
        assert plan.threshold_tokens == 100_000 - DEFAULT_RESERVE_TOKENS

    def test_the_threshold_shown_is_the_one_checked(self) -> None:
        agent = self._agent(100_000, max_tokens=32_000)
        usage = _active().usage_metadata([_msg("user", "hi")], None, agent)
        assert usage[CONTEXT_USAGE_METADATA_KEY]["threshold_tokens"] == 68_000


class TestTheReplyCeiling:
    def test_read_from_generation_params(self) -> None:
        provider = VLLMProvider(
            url="http://vllm.test", model_name="m", generation_params={"max_tokens": 24_000}
        )
        assert provider.max_reply_tokens == 24_000

    def test_body_wins_as_it_does_on_the_wire(self) -> None:
        provider = CustomLLMProvider(
            url="http://custom.test", model_name="m", body={"max_tokens": 12_000}
        )
        assert provider.max_reply_tokens == 12_000

    def test_the_responses_api_spelling(self) -> None:
        provider = OpenAIProvider(model_name="gpt-5", api_key="k")
        assert provider.max_reply_tokens == provider.generation_params["max_output_tokens"]

    @pytest.mark.parametrize("value", [True, 0, -5, "32000", None])
    def test_only_a_positive_integer_counts(self, value: Any) -> None:
        provider = CustomLLMProvider(
            url="http://custom.test", model_name="m", body={"max_tokens": value}
        )
        assert provider.max_reply_tokens is None


class TestTheReserveAfterTheShare:
    """A model whose longest reply is its whole window (the leaderboard's Flint:
    262,144 and 262,144) compacts at half the window, not at the tenth the floor
    would leave, and the floor says nothing."""

    @staticmethod
    def _agent(**fields: Any) -> Any:
        provider = VLLMProvider(
            url="http://vllm.test/v1/chat/completions",
            model_name="flint",
            generation_params={"max_tokens": 262_144},
            **fields,
        )
        return SimpleNamespace(llm_provider=provider, name="Assistant")

    @pytest.mark.parametrize("declared", [True, False])
    def test_half_the_window_goes_to_the_prompt(
        self, declared: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        agent = self._agent(context_window=262_144) if declared else self._agent()
        if not declared:
            agent.llm_provider.context_window = 262_144
        with caplog.at_level("WARNING", logger="domyn.agents"):
            plan = _active().assess([_msg("user", "hi")], agent)
        assert plan.threshold_tokens == 131_072
        assert not any("reply reserve" in r.message for r in caplog.records)

    @pytest.mark.parametrize(
        ("request_tokens", "compacts"),
        [
            # Over the tenth floor (26,214) the whole-window reserve left: no longer
            # a reason to compact.
            (60_000, False),
            (125_000, False),
            (140_000, True),
        ],
    )
    def test_it_compacts_past_half_the_window_and_not_before(
        self, request_tokens: int, compacts: bool
    ) -> None:
        agent = self._agent(context_window=262_144)
        # Three characters to a token (`HeuristicEstimator`).
        plan = _active().assess([_msg("user", "x" * (request_tokens * 3))], agent)
        assert plan.threshold_tokens == 131_072
        assert plan.needed is compacts

    def test_an_explicit_reserve_still_wins(self) -> None:
        """The policy's own `reserve_tokens` is a choice made on purpose, kept as given."""
        agent = self._agent(context_window=262_144)
        plan = _active(reserve_tokens=200_000).assess([_msg("user", "hi")], agent)
        assert plan.threshold_tokens == 262_144 - 200_000

    def test_the_share_moves_the_threshold(self) -> None:
        agent = self._agent(context_window=262_144, max_tokens_share=0.25)
        assert _active().assess([_msg("user", "hi")], agent).threshold_tokens == 262_144 - 65_536

    @pytest.mark.asyncio
    async def test_a_window_the_provider_reports_lowers_it(self) -> None:
        agent = self._agent()
        with patch.object(VLLMProvider, "fetch_context_window", return_value=262_144):
            await resolve_context_window(agent.llm_provider)
        assert agent.llm_provider.max_reply_tokens == 131_072

    def test_a_window_a_rejection_states_lowers_it(self) -> None:
        agent = self._agent(context_window=262_144)
        adopt_stated_window(agent.llm_provider, 100_000)
        assert agent.llm_provider.max_reply_tokens == 50_000


class TestAMessageNoWindowHolds:
    """A pasted text larger than the window: no compaction shortens a request, so it
    was sent anyway, rejected, and carried by every later request of the conversation."""

    @staticmethod
    def _pasted(chars: int) -> list[LLMMessage]:
        return [
            _msg("system", "sys"),
            _msg("user", "hello", source_event_id="hello"),
            _msg("assistant", "hi", source_event_id="hi"),
            _msg("user", _long(chars), source_event_id="paste"),
        ]

    def test_only_a_request_over_the_window_on_its_own_is_found(self) -> None:
        found = _active().guard.oversized(self._pasted(40_000), _Agent(5_000))
        assert list(found) == ["paste"]
        assert found["paste"] >= 10_000

    def test_what_every_request_carries_counts(self) -> None:
        """A request that fits alone, not with the tool definitions sent beside it."""
        messages = self._pasted(12_000)
        tools = [{"type": "function", "function": {"name": "t", "description": "x" * 3_000}}]
        assert _active().guard.oversized(messages, _Agent(2_250)) == {}
        assert list(_active().guard.oversized(messages, _Agent(2_250), tools)) == ["paste"]

    def test_a_message_estimated_a_little_over_the_window_goes_out(self) -> None:
        """Prose costs as little as half its estimate: only a rejection proves it too long."""
        compactor = _active()
        messages = self._pasted(16_500)
        agent = _Agent(5_000)
        assert compactor.guard.oversized(messages, agent) == {}

    def test_an_assumed_window_refuses_nothing(self) -> None:
        """A guess is no reason to refuse: a rejection decides."""
        from domyn.agents.llm.context_window import assume_context_window

        compactor = _active()
        messages = self._pasted(40_000)
        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        assume_context_window(provider, 5_000)
        agent = SimpleNamespace(name="Assistant", llm_provider=provider)

        assert compactor.guard.oversized(messages, agent) == {}
        assert list(compactor.guard.oversized(messages, agent, window=5_000)) == ["paste"]
        assert compactor.guard.waits_for_rejection(messages, agent, None, None), (
            "compacted for nothing"
        )
        assert not compactor.guard.waits_for_rejection(self._pasted(300), agent, None, None)
        assert not compactor.guard.waits_for_rejection(messages, _Agent(5_000), None, None)

    def test_an_assumed_window_the_model_took_compacts_nothing(self) -> None:
        """Only a size the window is not below: compacted against, a paste the model had
        just taken was summarized away on the next message."""
        from domyn.agents.llm.context_window import assume_context_window, raise_assumed_window

        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        assume_context_window(provider, 5_000)
        agent = SimpleNamespace(name="Assistant", llm_provider=provider)
        raise_assumed_window(provider, 6_000)

        assert _active().guard.waits_for_rejection(self._pasted(300), agent, None, None)
        usage = _active().usage_metadata(self._pasted(300), None, agent)[CONTEXT_USAGE_METADATA_KEY]
        assert usage["threshold_tokens"] is None, "a threshold never reached"
        assert usage["strategy"] is not None

    def test_an_assumed_window_the_model_took_still_compacts_at_the_cap(self) -> None:
        """The cap is a choice, not a guess: waiting for a rejection, a session capped at
        128k grew past it once the model took one request over the assumed window."""
        from domyn.agents.llm.context_window import assume_context_window, raise_assumed_window

        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        assume_context_window(provider, 5_000)
        agent = SimpleNamespace(name="Assistant", llm_provider=provider)
        raise_assumed_window(provider, 6_000)
        messages = self._pasted(15_000)
        capped, uncapped = _active(max_context_tokens=500), _active(max_context_tokens=10_000)

        plan = capped.assess(messages, agent)
        assert plan.needed and not capped.guard.waits_for_rejection(
            messages, agent, None, None, plan.budget is not None and plan.budget.over_cap
        )
        usage = capped.usage_metadata(messages, None, agent)[CONTEXT_USAGE_METADATA_KEY]
        assert usage["threshold_tokens"] == 500

        plan = uncapped.assess(messages, agent)
        assert plan.needed and uncapped.guard.waits_for_rejection(
            messages, agent, None, None, plan.budget is not None and plan.budget.over_cap
        )
        usage = uncapped.usage_metadata(messages, None, agent)[CONTEXT_USAGE_METADATA_KEY]
        assert usage["threshold_tokens"] == 10_000, "the cap compacts, above the window too"

        larger = self._pasted(45_000)
        plan = uncapped.assess(larger, agent)
        assert plan.needed and not uncapped.guard.waits_for_rejection(
            larger, agent, None, None, plan.budget is not None and plan.budget.over_cap
        )

    def test_a_rejection_stating_no_window_makes_it_compact_again(self) -> None:
        """Taken, it would wait for the next rejection with every request that grew past
        the real window."""
        from domyn.agents.llm.context_window import assume_context_window, raise_assumed_window

        provider = VLLMProvider(model_name="m", url="http://llm.test/v1/chat/completions")
        assume_context_window(provider, 5_000)
        agent = SimpleNamespace(name="Assistant", llm_provider=provider)
        raise_assumed_window(provider, 6_000)
        compactor = _active()
        compactor.overflow_plan(self._pasted(300), agent, error=Exception("too long"), key="A")

        assert provider.context_window == 6_000
        assert not compactor.guard.waits_for_rejection(self._pasted(300), agent, None, None)
        usage = compactor.usage_metadata(self._pasted(300), None, agent)[CONTEXT_USAGE_METADATA_KEY]
        assert usage["threshold_tokens"] is not None

    def test_against_a_window_a_rejection_stated_the_estimate_is_enough(self) -> None:
        found = _active().guard.oversized(self._pasted(16_500), _Agent(None), window=5_000)
        assert list(found) == ["paste"]

    def test_over_the_window_without_any_message_none_is_to_blame(self) -> None:
        """Tool definitions alone over the window: every message would be found."""
        tools = [{"type": "function", "function": {"name": "t", "description": "x" * 30_000}}]
        assert _active().guard.oversized(self._pasted(300), _Agent(5_000), tools) == {}

    def test_over_the_window_but_not_twice_it_no_message_is_to_blame(self) -> None:
        """Measured against twice the window, a message beside them was blamed, and its
        refusal read as a request smaller than the window."""
        tools = [{"type": "function", "function": {"name": "t", "description": "x" * 22_500}}]
        assert _active().guard.oversized(self._pasted(9_000), _Agent(5_000), tools) == {}

    def test_against_half_a_rejected_request_a_message_counts_alone(self) -> None:
        """What every request carries is part of the half: added again, a greeting
        beside large tool definitions was over it."""
        tools = [{"type": "function", "function": {"name": "t", "description": "x" * 30_000}}]
        messages = self._pasted(300)
        half = (_active().meter.tokens(messages) + 10_000) // 2
        assert _active().guard.oversized(messages, _Agent(None), tools, None, half, False) == {}
        assert list(
            _active().guard.oversized(self._pasted(60_000), _Agent(None), tools, None, half, False)
        ) == ["paste"]

    def test_a_rejected_request_is_left_out_only_when_it_is_most_of_it(self) -> None:
        compactor = _active()
        state: dict[str, Any] = {}
        messages = self._pasted(300)
        rejected = compactor.meter.tokens(messages) + 10_000

        exclusion = compactor.guard.exclude_last(messages, state, "A", rejected)

        assert exclusion.error_code == ExclusionError.CONVERSATION_TOO_LONG
        assert compactor.ledger.replay(messages, state, "A", compactor.pruner) == messages, (
            "nothing is left out"
        )
        exclusion = compactor.guard.exclude_last(messages, state, "A", 100)
        assert exclusion.error_code == ExclusionError.REQUEST_TOO_LONG
        assert exclusion.request_tokens is None, "presumed: no size to quote"

    def test_without_a_window_or_a_strategy_nothing_is_found(self) -> None:
        assert _active().guard.oversized(self._pasted(30_000), _Agent(None)) == {}
        inert = Compactor(strategy=NoOpCompaction())
        assert inert.guard.oversized(self._pasted(30_000), _Agent(5_000)) == {}

    def test_a_message_left_out_is_not_left_out_again(self) -> None:
        """Its note over what the window leaves: picked again, nothing changed and the
        planner sent the same request for ever."""
        compactor = _active()
        state: dict[str, Any] = {}
        messages = [
            _msg("system", _long(3_000, "s")),
            *self._pasted(30_000)[1:],
            _msg("assistant", "ok", source_event_id="ok"),
            _msg("user", "what happened?", source_event_id="q"),
        ]
        compactor.guard.exclude(messages, {"paste": 10_000}, state, "A")
        replayed = compactor.ledger.replay(messages, state, "A", compactor.pruner)
        system, note = (int(compactor.estimator.estimate_messages([m])) for m in replayed[:4:3])

        _, exclusion = compactor.guard.exclude_oversized(
            replayed, _Agent(None), None, None, state, "A", window=system + note - 1
        )

        assert exclusion is None

    def test_left_out_it_stays_out_of_every_later_request(self) -> None:
        compactor = _active()
        state: dict[str, Any] = {}
        messages = self._pasted(30_000)
        compactor.guard.exclude(
            messages, compactor.guard.oversized(messages, _Agent(5_000)), state, "A"
        )

        later = [*self._pasted(30_000), _msg("user", "what happened?", source_event_id="q")]
        replayed = compactor.ledger.replay(later, state, "A", compactor.pruner)

        assert "not sent" in str(replayed[3].content)
        assert _long(100) not in str(replayed[3].content)
        assert replayed[3].role == "user" and replayed[4].content == "what happened?"

    @staticmethod
    def _reported(chars: int) -> list[LLMMessage]:
        """A sub-agent's report, which a caller without STOP reads as a user message."""
        return [
            _msg("system", "sys"),
            _msg("user", "read the logs", source_event_id="task"),
            _msg("user", "Agent: Reader ended.\n" + _long(chars), source_event_id="report"),
        ]

    def test_a_report_too_long_is_left_out_and_the_turn_goes_on(self) -> None:
        """Taken for the request, the report ended the caller's turn as one the user could
        shorten."""
        compactor = _active()
        state: dict[str, Any] = {}

        _, exclusion = compactor.guard.exclude_oversized(
            self._reported(30_000),
            _Agent(None),
            None,
            None,
            state,
            "A",
            5_000,
            own_requests={"task"},
        )

        assert exclusion is not None and exclusion.error_code is None
        assert list(Ledger().record(state, "A").excluded) == ["report"]

    def test_a_report_most_of_a_rejected_request_is_left_out_and_the_turn_goes_on(
        self,
    ) -> None:
        compactor = _active()
        state: dict[str, Any] = {}

        exclusion = compactor.guard.exclude_last(
            self._reported(3_000), state, "A", 1_500, own_requests={"task"}
        )

        assert exclusion.error_code is None
        assert list(Ledger().record(state, "A").excluded) == ["report"]

    def test_a_report_left_out_is_not_left_out_again(self) -> None:
        """Its note over half the request: picked again, nothing changed and the planner
        sent the same request for ever."""
        compactor = _active()
        state: dict[str, Any] = {}
        messages = self._reported(3_000)
        compactor.guard.exclude(messages, {"report": 1_000}, state, "A")
        replayed = compactor.ledger.replay(messages, state, "A", compactor.pruner)

        exclusion = compactor.guard.exclude_last(replayed, state, "A", 2, own_requests={"task"})

        assert exclusion.error_code == ExclusionError.CONVERSATION_TOO_LONG


class TestALargeOlderRequestCanBeSummarized:
    """Kept whole in the head or in the tail, an older paste was out of every phase's
    reach, and the conversation stayed over the limit for good."""

    def test_it_is_not_pulled_into_the_tail(self) -> None:
        messages = [
            _msg("system", "sys"),
            _msg("user", "hello"),
            _msg("assistant", "hi"),
            _msg("user", _long(30_000)),
            _msg("assistant", "read it"),
            _msg("user", "and now?"),
        ]
        split = TokenBudgetSplitter().split(
            messages,
            policy=CompactionPolicy(keep_recent_tokens=1_000),
            estimator=HeuristicEstimator(),
        )
        assert split.tail == messages[4:]
        assert messages[3] in split.middle

    def test_the_last_message_is_kept_whatever_its_size(self) -> None:
        messages = [_msg("system", "sys"), _msg("user", "hello"), _msg("user", _long(30_000))]
        split = TokenBudgetSplitter().split(
            messages,
            policy=CompactionPolicy(keep_recent_tokens=1_000),
            estimator=HeuristicEstimator(),
        )
        assert split.tail == messages[2:]

    def test_a_large_first_message_is_not_protected(self) -> None:
        messages = [_msg("system", "sys"), _msg("user", _long(30_000)), _msg("user", "and?")]
        split = TokenBudgetSplitter().split(
            messages,
            policy=CompactionPolicy(keep_recent_tokens=1_000, protect_first_n=1),
            estimator=HeuristicEstimator(),
        )
        assert split.head == messages[:1]


class TestTheSizeOfTheCurrentRequest:
    def test_is_counted_as_the_threshold_is(self) -> None:
        """Estimated alone, prose the provider counts at 0.6 of the estimate looked over
        the threshold, and the CLI blamed the message instead of pointing to /clear."""
        request = _msg("user", "word " * 12_000)
        messages = [_msg("system", "sys"), request]
        estimated = int(HeuristicEstimator().estimate_messages(messages))
        budget = Budget(
            context_window=24_000,
            reserve_tokens=4_000,
            current_tokens=int(estimated * 0.6),
            message_tokens=estimated,
            correction_tokens=int(estimated * 0.6) - estimated,
            correction_base_tokens=estimated,
            estimator=HeuristicEstimator(),
        )
        assert estimated > budget.threshold_tokens, "the fixture must look over on estimate"

        assert _active()._request_tokens(messages, budget) <= budget.threshold_tokens


class _Script(BaseLLMProvider):
    """Answers in order, a tool call as a ``(name, arguments)`` tuple, and rejects a
    request over ``limit`` characters as vLLM does."""

    type: str = "script"
    model_name: str = "script"
    supported_structured_outputs: list[Any] | None = None
    replies: list[Any]
    seen: list[list[LLMMessage]]
    limit: int | None = 15_000

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.seen.append(list(messages))
        if self.limit is not None and sum(len(str(m.content)) for m in messages) > self.limit:
            request = httpx.Request("POST", "http://llm.test/v1/chat/completions")
            text = "This model's maximum context length is 5000 tokens."
            response = httpx.Response(400, request=request, text=text)
            raise httpx.HTTPStatusError("400", request=request, response=response)
        reply = self.replies[min(len(self.seen), len(self.replies)) - 1]
        calls = (
            [
                LLMToolCall(
                    id="call_1",
                    type="function",
                    function=ToolCallFunction(name=reply[0], arguments=reply[1]),
                )
            ]
            if isinstance(reply, tuple)
            else []
        )
        return LLMResponse(
            content="" if calls else reply,
            generated_tokens=1,
            execution_time=0.0,
            usage={},
            tool_calls=calls,
        )

    async def generate_streaming(self, messages: Any, **kwargs: Any) -> Any:
        raise NotImplementedError
        yield  # pragma: no cover


def _scripted(
    name: str, provider: _Script, planner: str, sub_agents: list[Any] | None = None
) -> Any:
    from domyn.agents.agents import Agent
    from domyn.agents.planner_strategy import PlannerStrategyFactory

    built = PlannerStrategyFactory.from_config({"type": planner}, save_in_registry=False)
    built.compactor = Compactor(strategy=PruneOnlyCompaction())
    return Agent(
        name=name,
        description=name,
        instruction=name,
        llm_provider=provider,
        planner=built,
        sub_agents=sub_agents or [],
    )


async def _run(root: Any, question: str) -> list[BaseEvent]:
    from domyn.agents.runner import Runner

    return [
        event
        async for event in Runner().run(
            application_name="app",
            user_id="u",
            conversation_id="c",
            root=root,
            user_input=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT,
                author="user",
                content=[Part(text=question)],
            ),
        )
    ]


class TestASubAgentsReportTooLong:
    """A caller without STOP reads a sub-agent's report as a user message: taken for its
    request, a report over the window ended the caller's turn."""

    @pytest.mark.parametrize(
        "window",
        # Unknown, a rejection tells; known, it is left out before sending.
        [None, 3_000],
        ids=["rejected", "before sending"],
    )
    @pytest.mark.parametrize("planner", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_is_left_out_and_the_caller_answers(
        self, planner: str, window: int | None
    ) -> None:
        main = _Script(
            replies=[("Reader", '{"task": "read the logs"}'), "Done."],
            seen=[],
            context_window=window,
        )
        question = "what do the logs say?"
        reader = _scripted("Reader", _Script(replies=["log " * 6_000], seen=[]), planner)
        root = _scripted("Main", main, planner, [reader])

        events = await _run(root, question)

        assert not [e for e in events if e.error_code == "RequestTooLong"]
        answers = [e for e in events if e.event_type == ExecutionEventType.RESPONSE]
        assert answers and answers[-1].author == "Main"
        assert "what do the logs say?" in " ".join(str(m.content) for m in main.seen[-1])
        if window:
            # About 8k tokens, over twice the window: never sent.
            assert len(main.seen) == 2

    @pytest.mark.parametrize("planner", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_a_task_a_sub_agent_gave_another_is_not_the_callers(self, planner: str) -> None:
        """Main, Mid, Reader: Main reads the task Mid gave Reader as a user message, and
        took it for its own request."""
        main = _Script(replies=[("Mid", '{"task": "ask the reader"}'), "Done."], seen=[])
        task = json.dumps({"task": "read " * 4_000})
        mid = _Script(replies=[("Reader", task), "read"], seen=[], limit=None)
        reader = _scripted("Reader", _Script(replies=["ok"], seen=[], limit=None), planner)
        root = _scripted("Main", main, planner, [_scripted("Mid", mid, planner, [reader])])

        events = await _run(root, "what do the logs say?")

        assert not [e for e in events if e.error_code == "RequestTooLong"]
        answers = [e for e in events if e.event_type == ExecutionEventType.RESPONSE]
        assert answers and answers[-1].author == "Main"
        assert "what do the logs say?" in " ".join(str(m.content) for m in main.seen[-1])


class TestATaskGivenToAnAgentDirectly:
    @pytest.mark.parametrize("planner", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_too_long_ends_its_turn(self, planner: str) -> None:
        """Given only as ``agent_input`` to ``execute``, outside a runner: in no history,
        it was left out as an earlier message and the agent answered without it."""
        agent = _scripted("Reader", _Script(replies=["Done."], seen=[]), planner)
        text = "read " * 4_000
        task = BaseEvent(
            event_type=ExecutionEventType.AGENT_START,
            author="Reader",
            content=[Part(text=text)],
            action=AgentAction(name="Reader", parameters={"task": text}, thought=""),
        )
        context = InteractionContext(conversation_id="c", user_id="u", agent_input=task)

        events = [event async for event, _ in agent.execute(context)]

        assert [e for e in events if e.error_code == "RequestTooLong"]
        assert not [e for e in events if e.event_type == ExecutionEventType.RESPONSE]
