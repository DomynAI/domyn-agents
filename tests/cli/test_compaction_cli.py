"""What the user sees when the conversation gets compacted.

This is the half the mechanism tests do not cover, and the easiest to leave
broken: compaction can work perfectly and stay **invisible**, and then the agent
just looks forgetful for no apparent reason. Half of these tests check something
is said, the other half that nothing is said when it is not true.
"""

# No `from __future__ import annotations`: builds real agents and tools.
import io
from typing import Any

import pytest
from pydantic import Field
from rich.console import Console

from domyn.agents import BaseEvent, ExecutionEventType, Part
from domyn.agents.interfaces.cli import Theme
from domyn.agents.interfaces.cli.renderer import EventRenderer
from domyn.agents.planner_strategy import (
    CompactionPolicy,
    Compactor,
    PruneOnlyCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.two_phase import (
    TwoPhaseCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.window import (
    DEFAULT_RESERVE_TOKENS,
)


def _renderer(verbose: bool = False) -> tuple[EventRenderer, io.StringIO]:
    buffer = io.StringIO()
    console = Console(file=buffer, width=100, force_terminal=False)
    return EventRenderer(console, Theme.build(allow_animation=False), verbose=verbose), buffer


def _event(kind: ExecutionEventType, text: str = "", **metadata: Any) -> BaseEvent:
    return BaseEvent(
        event_type=kind, author="Assistant", content=[Part(text=text)], metadata=metadata
    )


class TestWhatIsVisible:
    def test_the_start_is_announced_even_without_verbose(self) -> None:
        """Not a lifecycle event to hide: this is the moment the agent loses
        information, and with a summarizing strategy it is also a pause to
        account for."""
        renderer, buffer = _renderer(verbose=False)
        renderer.begin_turn()
        renderer.render(_event(ExecutionEventType.CONTEXT_COMPACTION_START, tokens_before=124_000))
        assert "compacting context" in buffer.getvalue()

    def test_the_start_says_how_much_there_was(self) -> None:
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(_event(ExecutionEventType.CONTEXT_COMPACTION_START, tokens_before=124_000))
        assert "124k" in buffer.getvalue()

    def test_the_end_says_before_after_and_saving(self) -> None:
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(
                ExecutionEventType.CONTEXT_COMPACTED,
                tokens_before=124_000,
                tokens_after=38_000,
                changed=True,
            )
        )
        output = buffer.getvalue()
        assert "124k" in output and "38k" in output and "86k" in output

    def test_when_there_was_nothing_to_do_it_says_so(self) -> None:
        """Implying a recovery that did not happen is how people stop
        investigating a session that keeps being too large."""
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(
                ExecutionEventType.CONTEXT_COMPACTED,
                tokens_before=124_000,
                tokens_after=124_000,
                changed=False,
            )
        )
        output = buffer.getvalue()
        assert "nothing to compact" in output
        assert "->" not in output

    def test_without_numbers_it_at_least_says_it_happened(self) -> None:
        """Metadata can be missing (a third-party planner): a line without
        numbers beats no line."""
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(_event(ExecutionEventType.CONTEXT_COMPACTED))
        assert "compacted" in buffer.getvalue()


class TestInARealTurn:
    """Through the runner, because it sits between the planner and the screen."""

    @pytest.mark.asyncio
    async def test_a_tiny_window_makes_it_fire_and_say_so(self) -> None:
        from tests.cli.test_repl_session import _repl

        repl, buffer = _repl("hello")
        # A reserve so large any conversation is over the threshold while the window
        # still holds it: a request over the window is refused, not compacted.
        repl._agent.llm_provider.context_window = 10_000
        repl._agent.planner.compactor = Compactor(
            strategy=PruneOnlyCompaction(),
            policy=CompactionPolicy(reserve_tokens=9_900, keep_recent_tokens=1),
        )
        await repl.run()

        assert "compacting context" in buffer.getvalue(), "the trigger was not announced"

    @pytest.mark.asyncio
    async def test_without_a_known_window_it_neither_fires_nor_speaks(self) -> None:
        """Today's case for every provider that does not declare a window: the
        guarantee that this work does not change existing behaviour."""
        from tests.cli.test_repl_session import _repl

        repl, buffer = _repl("hello")
        repl._agent.planner.compactor = Compactor(strategy=PruneOnlyCompaction())
        assert repl._agent.llm_provider.context_window is None
        await repl.run()

        assert "compacting context" not in buffer.getvalue()

    @pytest.mark.asyncio
    async def test_the_threshold_only_arrives_when_a_compaction_will_happen(self) -> None:
        """The link between the two halves: the planner measures, and the
        measurement carries the threshold — but only when a compaction will
        actually happen.

        This test asserted the opposite and passed, because the code announced a
        threshold even with the inert strategy mounted by default. That was a
        false promise in exactly the field a user comes to read.
        """
        from tests.cli.test_repl_session import _repl

        repl, _ = _repl("hello")
        repl._agent.llm_provider.context_window = 100_000
        repl._agent.planner.compactor = Compactor(
            strategy=PruneOnlyCompaction(), policy=CompactionPolicy(reserve_tokens=8_000)
        )
        await repl.run()

        usage = repl._state.last_usage
        assert usage is not None
        assert usage.threshold_tokens == 100_000 - 8_000
        assert usage.strategy == "prune_only"
        assert usage.tokens_until_threshold is not None


class TestBothPlanners:
    """The gap that shipped a measurement which did not work.

    ``ToolUseWithThoughtPlannerStrategy`` is a **full copy** of its parent's loop,
    and the CLI uses that one (``CLI_PLANNER = "tool_use_thought"``). My tests used
    the parent, so they all passed while ``/context`` said "no request" after a
    real conversation.

    Parametrized on purpose: as long as the two loops stay duplicated, anything
    touching the context has to be verified on both.
    """

    @staticmethod
    def _planners() -> list[Any]:
        from domyn.agents.planner_strategy import (
            ToolUsePlannerStrategy,
            ToolUseWithThoughtPlannerStrategy,
        )

        return [ToolUsePlannerStrategy, ToolUseWithThoughtPlannerStrategy]

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_the_measurement_arrives_with_every_planner(self, planner_name: str) -> None:
        from domyn.agents.interfaces.cli.config import CLI_PLANNER
        from tests.cli.test_repl_session import _repl

        by_name = {cls().type: cls for cls in self._planners()}
        assert CLI_PLANNER in by_name, "the CLI's planner is not among those covered"

        repl, _ = _repl("hello")
        repl._agent.planner = by_name[planner_name]()
        await repl.run()

        usage = repl._state.last_usage
        assert usage is not None, (
            f"no measurement collected with {planner_name}: "
            "the planner -> LLM_START -> CLI path is broken"
        )
        assert usage.message_tokens > 0

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_compaction_fires_with_every_planner(self, planner_name: str) -> None:
        from tests.cli.test_repl_session import _repl

        by_name = {cls().type: cls for cls in self._planners()}
        repl, buffer = _repl("hello")
        repl._agent.planner = by_name[planner_name]()
        repl._agent.llm_provider.context_window = 10_000
        repl._agent.planner.compactor = Compactor(
            strategy=PruneOnlyCompaction(),
            policy=CompactionPolicy(reserve_tokens=9_900, keep_recent_tokens=1),
        )
        await repl.run()

        assert "compacting context" in buffer.getvalue(), (
            f"the trigger was not announced with {planner_name}"
        )

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_when_the_indicator_says_it_is_due_it_happens(self, planner_name: str) -> None:
        """The reported bug: "compaction in ~0 tokens" on screen and the next
        request went out uncompacted — the indicator counted the tool
        definitions, the trigger did not. Here the conversation alone is far
        under the threshold and the definitions alone are over it."""
        from domyn.agents.tools import FunctionTool
        from tests.cli.test_repl_session import _repl

        def lookup(query: str) -> str:
            """Look something up.

            Args:
                query: What to look up.
            """
            return query

        tool = FunctionTool(func=lookup)
        tool.description = "x" * 9_000
        by_name = {cls().type: cls for cls in self._planners()}
        repl, buffer = _repl("hello")
        repl._agent.planner = by_name[planner_name]()
        repl._agent.tools = [tool]
        # The definitions alone are over the threshold, the request under the window.
        repl._agent.llm_provider.context_window = 6_000
        repl._agent.planner.compactor = Compactor(
            strategy=PruneOnlyCompaction(), policy=CompactionPolicy(reserve_tokens=3_500)
        )
        await repl.run()

        usage = repl._state.last_usage
        assert usage is not None and usage.tokens_until_threshold == 0
        assert "compacting context" in buffer.getvalue(), (
            f"the indicator said the threshold was reached and {planner_name} did not compact"
        )


class TestWhenTheProviderRejectsTheRequestAsTooLong:
    """The estimate under-counted and the provider said so. Compacting harder and
    asking again saves the turn; asking again with nothing changed only repeats the
    rejection, and asking again forever would not end it."""

    @staticmethod
    def _repl(
        planner_name: str,
        script: tuple[str, ...],
        rejected: set[int] | range,
        context_window: int | None = 100_000,
        prune_only: bool = False,
        body: str = "This model's maximum context length is 40960 tokens.",
        rejects_over_chars: int | None = None,
        max_tokens: int | None = None,
        counted: float | None = None,
    ) -> tuple[Any, io.StringIO, Any]:
        import httpx

        from domyn.agents.planner_strategy import (
            ToolUsePlannerStrategy,
            ToolUseWithThoughtPlannerStrategy,
        )
        from tests.cli.test_repl_session import ScriptedProvider, _repl

        class Rejecting(ScriptedProvider):
            rejected: Any
            calls: int = 0
            seen: list[Any]
            generation_params: dict[str, Any] = Field(default_factory=dict)

            async def generate(self, messages: Any, **kwargs: Any) -> Any:
                self.calls += 1
                self.seen.append(list(messages))
                size = sum(len(str(m.content)) for m in messages)
                over = rejects_over_chars is not None and size > rejects_over_chars
                # Prompt plus the reply's ceiling, as a server that reserves it checks.
                reply = self.max_reply_tokens
                over = over or (reply is not None and size // 3 + reply > 40_960)
                if self.calls in self.rejected or over:
                    request = httpx.Request("POST", "http://llm.test/v1/chat/completions")
                    response = httpx.Response(400, request=request, text=body)
                    raise httpx.HTTPStatusError("400", request=request, response=response)
                answer = await super().generate(messages, **kwargs)
                if counted:
                    # The provider's own count, ``counted`` times our estimate.
                    answer.usage = {"prompt_tokens": int(size / 3 * counted)}
                return answer

        planners = {
            "tool_use": ToolUsePlannerStrategy,
            "tool_use_thought": ToolUseWithThoughtPlannerStrategy,
        }
        repl, buffer = _repl(*script)
        repl._agent.planner = planners[planner_name]()
        if prune_only:
            repl._agent.planner.compactor = Compactor(strategy=PruneOnlyCompaction())
        provider = Rejecting(
            rejected=rejected,
            context_window=context_window,
            seen=[],
            generation_params={"max_tokens": max_tokens} if max_tokens else {},
        )
        repl._agent.llm_provider = provider
        return repl, buffer, provider

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_with_nothing_to_compact_the_request_is_not_sent_again(
        self, planner_name: str
    ) -> None:
        """The same request, rejected twice: what a pasted text larger than the
        window did, at several megabytes each time."""
        repl, buffer, provider = self._repl(planner_name, ("hello",), {1})
        await repl.run()

        assert provider.calls == 1
        assert "cannot be shortened further" in buffer.getvalue()
        assert "Hello from the agent." not in buffer.getvalue()

    @pytest.mark.parametrize(
        "context_window",
        # Undeclared is the platform's case: a rejection is then the only signal.
        [100_000, None],
        ids=["declared window", "no window"],
    )
    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_it_compacts_and_the_retry_answers(
        self, planner_name: str, context_window: int | None
    ) -> None:
        # ~15k tokens answered, then the next turn is rejected: the summary (call 3)
        # takes the long message and the retry (call 4) answers.
        repl, buffer, provider = self._repl(
            planner_name, ("long " * 9_000, "hello"), {2}, context_window=context_window
        )
        await repl.run()

        assert provider.calls == 4
        assert "rejected the request as too long" in buffer.getvalue(), "the reason went unsaid"
        assert buffer.getvalue().count("Hello from the agent.") == 2

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_a_lower_max_tokens_from_the_stated_window_is_worth_the_retry(
        self, planner_name: str
    ) -> None:
        """A server checking prompt plus `max_tokens` (vLLM before 0.32): the stated window
        lowers 50,000 to 20,480, and the ~15k-token message then fits. Left out instead."""
        repl, buffer, provider = self._repl(
            planner_name, ("word " * 9_000,), set(), context_window=None, max_tokens=50_000
        )
        await repl.run()

        assert provider.calls == 2
        assert "Hello from the agent." in buffer.getvalue()

    @pytest.mark.parametrize("prune_only", [False, True], ids=["compacted", "left out"])
    @pytest.mark.asyncio
    async def test_a_retry_on_the_last_iteration_is_not_the_limit(self, prune_only: bool) -> None:
        """A retry of the same request is no iteration of its own."""
        repl, buffer, _ = self._repl(
            "tool_use",
            ("long " * (30_000 if prune_only else 9_000), "hello"),
            {2},
            prune_only=prune_only,
        )
        repl._agent.planner.max_iterations = 1
        await repl.run()

        assert "Reached maximum iterations" not in buffer.getvalue()
        assert buffer.getvalue().count("Hello from the agent.") == 2

    @pytest.mark.parametrize(
        "context_window", [100_000, None], ids=["declared window", "no window"]
    )
    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_an_earlier_message_the_rejection_proves_too_long_is_left_out(
        self, planner_name: str, context_window: int | None
    ) -> None:
        """~50k tokens answered once, then over the 40,960 the rejection states:
        nothing compacts it, so it is left out and the retry answers."""
        repl, buffer, provider = self._repl(
            planner_name,
            ("long " * 30_000, "hello"),
            {2},
            context_window=context_window,
            prune_only=True,
        )
        await repl.run()

        assert provider.calls == 3
        assert "does not fit the window: left out" in buffer.getvalue()
        assert buffer.getvalue().count("Hello from the agent.") == 2

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_a_paste_the_provider_counted_dense_is_still_left_out(
        self, planner_name: str
    ) -> None:
        """No window stated: the paste is half the request only as estimated. Measured
        against half the provider's count, 2.4 times the estimate, it was not, and the
        turn ended with the paste kept for every later request."""
        repl, buffer, provider = self._repl(
            planner_name,
            ("long " * 30_000, "hello"),
            {2},
            context_window=None,
            prune_only=True,
            body="prompt is too long",
            counted=2.4,
        )
        await repl.run()

        assert provider.calls == 3
        assert "does not fit the window: left out" in buffer.getvalue()
        assert buffer.getvalue().count("Hello from the agent.") == 2

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_short_messages_are_never_to_blame(self, planner_name: str) -> None:
        """Rejected with nothing to compact and no window stated: the system prompt and
        tool definitions are most of the request, and against half of it, added to them,
        every message was over. Left out, the conversation lost them for good."""
        repl, buffer, provider = self._repl(
            planner_name,
            ("hi there", "what is 2+2?", "and now?"),
            {2},
            context_window=None,
            prune_only=True,
            body="prompt is too long",
        )
        await repl.run()
        out = " ".join(buffer.getvalue().split())

        assert provider.calls == 3
        assert "Start a new conversation" in out and "left out" not in out
        sent = " ".join(str(m.content) for m in provider.seen[-1])
        assert "hi there" in sent and "what is 2+2?" in sent and "not sent" not in sent

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_a_rejection_stating_no_window_quotes_none(self, planner_name: str) -> None:
        """Half the rejected request stands in for the window: no fact to tell the user."""
        repl, buffer, provider = self._repl(
            planner_name, ("long " * 30_000,), {1}, context_window=None, body="prompt is too long"
        )
        await repl.run()
        out = " ".join(buffer.getvalue().split())

        assert provider.calls == 1
        assert "it was not sent" in out and "window holds" not in out

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_a_request_rejected_for_the_room_its_answer_needs_is_left_out(
        self, planner_name: str
    ) -> None:
        """Under the 40,960 stated, the ~33k-token paste is rejected for the reserve the
        answer needs (vLLM before 0.32): the paste is left out, not the conversation,
        so the next message is answered."""
        repl, buffer, provider = self._repl(
            planner_name,
            ("long " * 20_000, "ciao"),
            set(),
            context_window=40_960,
            rejects_over_chars=(40_960 - 16_000) * 3,
        )
        await repl.run()
        out = " ".join(buffer.getvalue().split())

        assert "was not sent" in out
        assert "Start a new conversation" not in out
        assert "/clear" not in out and "this message alone" in out
        assert out.count("Hello from the agent.") == 1
        last = " ".join(str(m.content) for m in provider.seen[-1])
        assert "long long" not in last and "not sent" in last

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_rejected_again_after_compacting_the_request_is_left_out(
        self, planner_name: str
    ) -> None:
        """The summary of the first paste changed the request, and the retry was rejected
        too: the paste is left out rather than the turn ending on the provider's error, and
        kept in the conversation to be rejected again."""
        repl, buffer, provider = self._repl(
            planner_name, ("long " * 9_000, "long " * 20_000), {2, 4}
        )
        await repl.run()
        out = " ".join(buffer.getvalue().split())

        assert provider.calls == 4
        assert "was not sent" in out and "LLM error" not in out

    @pytest.mark.parametrize("assumed", [False, True], ids=["no window", "assumed window"])
    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_a_paste_over_twice_the_window_a_rejection_states_is_not_compacted_for(
        self, planner_name: str, assumed: bool
    ) -> None:
        """No window known, or one assumed, until the rejection states one, which the paste
        is far over: the earlier exchanges are not summarized for a request that cannot go
        out, neither before it is sent nor after."""
        from domyn.agents.llm.context_window import assume_context_window

        script = ("first " * 3_000, "second " * 3_000, "third " * 3_000, "long " * 300_000)
        repl, buffer, provider = self._repl(
            planner_name, script, set(), context_window=None, rejects_over_chars=200_000
        )
        if assumed:
            assume_context_window(provider, 100_000)
        events: list[BaseEvent] = []
        record = repl._record_usage
        repl._record_usage = lambda event: (events.append(event), record(event))
        await repl.run()
        out = " ".join(buffer.getvalue().split())

        assert provider.calls == 4, "a summary was paid for"
        assert "compacting context" not in out
        assert "it was not sent" in out
        refusals = [e for e in events if e.error_code == "RequestTooLong"]
        assert refusals and all(e.metadata.get("rejected") for e in refusals)

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_a_second_rejection_ends_the_turn(self, planner_name: str) -> None:
        repl, buffer, provider = self._repl(
            planner_name, ("long " * 30_000, "hello"), range(2, 99), prune_only=True
        )
        await repl.run()

        assert provider.calls == 3, "retried more than once"
        assert buffer.getvalue().count("Hello from the agent.") == 1


class TestAMessageLargerThanTheWindow:
    """A pasted text estimated over twice the window is refused before anything is sent, and
    left out: it used to go out anyway, be rejected, and be sent again with every
    later message of the conversation."""

    PASTE = "long " * 30_000  # ~50k tokens
    HALF = "long " * 9_000  # ~15k tokens

    @staticmethod
    def _repl(
        *script: str,
        window: int = 20_000,
        config: dict[str, Any] | None = None,
    ) -> tuple[Any, io.StringIO, Any, list[Any]]:
        from tests.cli.test_repl_session import ScriptedProvider, _repl

        class Recording(ScriptedProvider):
            seen: list[Any]

            async def generate(self, messages: Any, **kwargs: Any) -> Any:
                self.seen.append(list(messages))
                return await super().generate(messages, **kwargs)

        repl, buffer = _repl(*script, config=config)
        repl._agent.llm_provider = Recording(name="main", context_window=window, seen=[])
        usages: list[Any] = []
        record = repl._record_usage

        def spy(event: BaseEvent) -> None:
            record(event)
            if event.event_type is ExecutionEventType.LLM_START:
                usages.append(repl._state.pending_usage.get(event.interaction_id or ""))

        repl._record_usage = spy  # type: ignore[method-assign]
        return repl, buffer, repl._agent.llm_provider, usages

    @pytest.mark.asyncio
    async def test_it_is_refused_unsent_and_the_conversation_goes_on(self) -> None:
        repl, buffer, provider, _ = self._repl(self.PASTE, "ciao")
        await repl.run()
        out = buffer.getvalue()

        assert len(provider.seen) == 1, "only the second message reached the model"
        assert "it was not sent" in out and "error_occurred" not in out
        assert "compacting context" not in out, "nothing is compacted around it"
        assert out.count("Hello from the agent.") == 1
        sent = " ".join(str(m.content) for m in provider.seen[0])
        assert "long long" not in sent and "not sent" in sent

    @pytest.mark.asyncio
    async def test_a_message_estimated_a_little_over_the_window_is_sent(self) -> None:
        """Prose costs as little as half its estimate: the model may well take it, and
        only a rejection proves it too long."""
        repl, buffer, provider, _ = self._repl("long " * 15_000)  # ~25k estimated
        await repl.run()

        assert len(provider.seen) == 1
        assert "not sent" not in buffer.getvalue()
        assert "Hello from the agent." in buffer.getvalue()

    @pytest.mark.asyncio
    async def test_an_older_paste_is_summarized_so_the_next_one_fits(self) -> None:
        repl, buffer, provider, usages = self._repl(self.HALF, self.HALF)
        await repl.run()

        # The first paste, the summary that replaces it, the second paste.
        assert len(provider.seen) == 3
        assert buffer.getvalue().count("Hello from the agent.") == 2
        assert all(u.total_tokens <= u.context_window for u in usages)

    @pytest.mark.asyncio
    async def test_a_declared_window_says_where_to_change_it(self) -> None:
        config = {"llm_providers": [{"name": "main", "context_window": 20_000}]}
        repl, buffer, _, _ = self._repl(self.PASTE, config=config)
        await repl.run()
        assert "is `context_window` in" in buffer.getvalue()

    @pytest.mark.asyncio
    async def test_the_hint_names_the_key_the_entry_uses(self) -> None:
        config = {"llm_providers": [{"name": "main", "max_model_len": 20_000}]}
        repl, buffer, _, _ = self._repl(self.PASTE, config=config)
        await repl.run()
        assert "is `max_model_len` in" in buffer.getvalue()

    @pytest.mark.asyncio
    async def test_a_window_a_rejection_lowered_gives_no_config_hint(self) -> None:
        """Raising the declaration would not lift the window the rejection stated."""
        config = {"llm_providers": [{"name": "main", "context_window": 100_000}]}
        repl, buffer, _, _ = self._repl(self.PASTE, config=config)
        await repl.run()
        assert "it was not sent" in " ".join(buffer.getvalue().split())
        assert "raise it there" not in buffer.getvalue()

    def test_a_sub_agent_refused_gets_the_hint_of_its_own_window(self) -> None:
        from domyn.agents import Agent
        from tests.cli.test_repl_session import ScriptedProvider

        config = {
            "llm_providers": [
                {"name": "main", "context_window": 100_000},
                {"name": "sub", "context_window": 20_000},
            ]
        }
        repl, _, _, _ = self._repl(config=config, window=100_000)
        repl._agent.llm_provider.name = "main"
        sub = Agent(
            name="Helper",
            description="helps",
            instruction="Help.",
            llm_provider=ScriptedProvider(name="sub", context_window=20_000),
        )
        repl._agent.sub_agents.append(sub)
        repl._record_usage(
            BaseEvent(
                event_type=ExecutionEventType.ERROR_OCCURRED,
                author="Helper",
                error_code="RequestTooLong",
            )
        )
        assert repl._refused_agent == "Helper"
        assert "20,000 tokens" in str(repl._declared_window_hint(repl._refused_agent))

    def test_an_author_outside_the_tree_gets_no_window_hint(self) -> None:
        """The root's window is not the one that refused: no hint rather than a wrong one."""
        config = {"llm_providers": [{"name": "main", "context_window": 100_000}]}
        repl, _, _, _ = self._repl(config=config, window=100_000)
        repl._agent.llm_provider.name = "main"
        assert repl._declared_window_hint("Elsewhere") is None

    @staticmethod
    async def _resolved(provider: Any, reported: int | None, monkeypatch: Any) -> None:
        """``provider``'s window as the CLI resolves it, the endpoint reporting
        ``reported``."""
        from domyn.agents.interfaces.cli import config as cli_config

        async def resolve(p: Any) -> int | None:
            if reported is not None:
                p.context_window = reported
            return reported

        monkeypatch.setattr(cli_config, "resolve_context_window", resolve)
        provider.context_window = None
        await cli_config.apply_context_window(provider)

    @pytest.mark.asyncio
    async def test_an_assumed_window_refuses_nothing_before_the_model_answers(
        self, monkeypatch: Any
    ) -> None:
        """A guess is no reason to refuse: the model may hold far more, and a rejection
        would say so."""
        repl, buffer, provider, _ = self._repl("long " * 200_000, config={"llm_providers": []})
        await self._resolved(provider, None, monkeypatch)
        await repl.run()
        assert len(provider.seen) == 1
        assert "it was not sent" not in " ".join(buffer.getvalue().split())

    @pytest.mark.asyncio
    async def test_a_reported_window_of_the_assumed_size_is_not_called_assumed(
        self, monkeypatch: Any
    ) -> None:
        from domyn.agents.interfaces.cli.config import DEFAULT_CONTEXT_WINDOW

        repl, buffer, provider, _ = self._repl("long " * 200_000, config={"llm_providers": []})
        await self._resolved(provider, DEFAULT_CONTEXT_WINDOW, monkeypatch)
        await repl.run()
        assert "it was not sent" in " ".join(buffer.getvalue().split())
        assert "is assumed" not in buffer.getvalue()

    def test_a_refusal_after_a_rejection_gives_no_window_hint(self) -> None:
        """The model has just rejected a request under the window in use: "if the model
        takes more" would point the wrong way."""
        repl, _, _, _ = self._repl(config={"llm_providers": []})
        repl._record_usage(
            BaseEvent(
                event_type=ExecutionEventType.ERROR_OCCURRED,
                author="Assistant",
                error_code="RequestTooLong",
                metadata={"rejected": True},
            )
        )
        assert repl._refused_agent is None


class TestTheShareShownIsOfWhatTheModelTook:
    """The indicator and `/context` show one number: the request the model answered, at
    the provider's count, against a window no smaller than that unless it is declared."""

    PROSE = "long " * 15_000  # ~25k estimated

    @staticmethod
    def _repl(window: int, counted: int, assumed: bool) -> tuple[Any, io.StringIO, Any]:
        from domyn.agents.llm import LLMResponse
        from domyn.agents.llm.context_window import assume_context_window
        from tests.cli.test_repl_session import ScriptedProvider, _repl

        class Counting(ScriptedProvider):
            async def generate(self, messages: Any, **kwargs: Any) -> Any:
                return LLMResponse(
                    content=self.answer,
                    generated_tokens=1,
                    execution_time=0.0,
                    usage={"prompt_tokens": counted},
                )

        repl, buffer = _repl(TestTheShareShownIsOfWhatTheModelTook.PROSE, "/context")
        provider = Counting(name="main", context_window=window)
        if assumed:
            assume_context_window(provider, window)
        repl._agent.llm_provider = provider
        return repl, buffer, provider

    @pytest.mark.asyncio
    async def test_an_assumed_window_grows_to_what_the_model_took(self) -> None:
        repl, buffer, provider = self._repl(window=20_000, counted=22_000, assumed=True)
        await repl.run()

        assert provider.context_window == 22_000
        out = buffer.getvalue()
        assert "context used: 100%" in out and "100% used" in out

    @pytest.mark.asyncio
    async def test_a_declared_window_is_kept_and_both_read_past_it(self) -> None:
        repl, buffer, provider = self._repl(window=20_000, counted=22_000, assumed=False)
        await repl.run()

        assert provider.context_window == 20_000
        out = buffer.getvalue()
        assert "context used: 110%" in out and "110% used" in out

    def test_a_request_the_model_did_not_answer_is_not_shown(self) -> None:
        """Rejected, it does not describe the conversation: left out, or not taken."""
        from domyn.agents.planner_strategy.context_management.compaction.usage import ContextUsage
        from tests.cli.test_repl_session import _repl

        repl, _ = _repl()

        def sent(tokens: int) -> BaseEvent:
            usage = ContextUsage(message_tokens=tokens, context_window=100_000)
            return BaseEvent(
                event_type=ExecutionEventType.LLM_START,
                author="Assistant",
                metadata={"context_usage": usage.model_dump()},
            )

        repl._record_usage(sent(1_000))
        repl._record_usage(BaseEvent(event_type=ExecutionEventType.LLM_END, author="Assistant"))
        repl._record_usage(sent(150_000))
        repl._record_usage(
            BaseEvent(
                event_type=ExecutionEventType.ERROR_OCCURRED,
                author="Assistant",
                error_code="RequestTooLong",
                metadata={"rejected": True},
            )
        )
        assert repl._state.last_usage is not None
        assert repl._state.last_usage.total_tokens == 1_000

    def test_two_copies_of_one_agent_called_together_keep_their_own(self) -> None:
        from domyn.agents.planner_strategy.context_management.compaction.usage import ContextUsage
        from tests.cli.test_repl_session import _repl

        repl, _ = _repl()

        def event(kind: ExecutionEventType, call: str, tokens: int | None = None) -> BaseEvent:
            usage = ContextUsage(message_tokens=tokens or 0, context_window=100_000)
            return BaseEvent(
                event_type=kind,
                author="Helper",
                interaction_id=call,
                metadata={"context_usage": usage.model_dump()} if tokens else {},
            )

        repl._record_usage(event(ExecutionEventType.LLM_START, "first", 1_000))
        repl._record_usage(event(ExecutionEventType.LLM_START, "second", 2_000))
        repl._record_usage(event(ExecutionEventType.LLM_END, "first"))
        assert repl._state.last_usage is not None
        assert repl._state.last_usage.total_tokens == 1_000
        repl._record_usage(event(ExecutionEventType.LLM_END, "second"))
        assert repl._state.last_usage.total_tokens == 2_000


class TestAnAssumedWindowTheModelWentPast:
    """A request the model took proves the window is at least that large, not that it is
    that large: nothing is compacted against it before a rejection says where it is."""

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_the_paste_it_took_is_in_the_next_request(self, planner_name: str) -> None:
        from domyn.agents.llm import LLMResponse
        from domyn.agents.llm.context_window import assume_context_window
        from domyn.agents.planner_strategy import (
            ToolUsePlannerStrategy,
            ToolUseWithThoughtPlannerStrategy,
        )
        from tests.cli.test_repl_session import ScriptedProvider, _repl

        class Counting(ScriptedProvider):
            seen: list[Any]

            async def generate(self, messages: Any, **kwargs: Any) -> Any:
                self.seen.append(list(messages))
                size = sum(len(str(m.content)) for m in messages)
                return LLMResponse(
                    content=self.answer,
                    generated_tokens=50,
                    execution_time=0.0,
                    usage={"prompt_tokens": size // 3, "completion_tokens": 50},
                )

        paste = "DOCSTART " + "lorem ipsum dolor " * 5_000  # ~30k estimated
        repl, _ = _repl(paste, "what is in the doc?")
        planners = {
            "tool_use": ToolUsePlannerStrategy,
            "tool_use_thought": ToolUseWithThoughtPlannerStrategy,
        }
        repl._agent.planner = planners[planner_name]()
        provider = Counting(name="main", context_window=20_000, seen=[])
        assume_context_window(provider, 20_000)
        repl._agent.llm_provider = provider
        await repl.run()

        assert len(provider.seen) == 2, "a summary was paid for"
        assert all("DOCSTART" in str([m.content for m in seen]) for seen in provider.seen)

    @pytest.mark.asyncio
    async def test_max_context_tokens_still_compacts(self) -> None:
        """The cap is a choice, not a guess: it holds past a window the model took."""
        from domyn.agents.llm import LLMResponse
        from domyn.agents.llm.context_window import assume_context_window, window_is_lower_bound
        from tests.cli.test_repl_session import ScriptedProvider, _repl

        class Counting(ScriptedProvider):
            seen: list[Any]

            async def generate(self, messages: Any, **kwargs: Any) -> Any:
                self.seen.append(list(messages))
                size = sum(len(str(m.content)) for m in messages)
                return LLMResponse(
                    content=self.answer,
                    generated_tokens=50,
                    execution_time=0.0,
                    usage={"prompt_tokens": size // 3, "completion_tokens": 50},
                )

        paste = "DOCSTART " + "lorem ipsum dolor " * 5_000  # ~30k estimated
        repl, _ = _repl(paste, "what is in the doc?")
        # A cap that compacts: `two_phase`'s. Under `agentic`, the default, it is the
        # size the model is asked to keep the context under instead.
        repl._agent.planner.compactor.strategy = TwoPhaseCompaction()
        repl._agent.planner.compactor.policy.max_context_tokens = 5_000
        provider = Counting(name="main", context_window=20_000, seen=[])
        assume_context_window(provider, 20_000)
        repl._agent.llm_provider = provider
        await repl.run()

        assert window_is_lower_bound(provider)
        assert "DOCSTART" not in str([m.content for m in provider.seen[-1]]), "not compacted"

    @pytest.mark.asyncio
    async def test_no_compaction_is_announced_against_it(self) -> None:
        """After a /clear in the same process, below the window: no threshold to show."""
        from domyn.agents.llm import LLMResponse
        from domyn.agents.llm.context_window import assume_context_window
        from tests.cli.test_repl_session import ScriptedProvider, _repl

        class Counting(ScriptedProvider):
            counts: list[int]

            async def generate(self, messages: Any, **kwargs: Any) -> Any:
                return LLMResponse(
                    content=self.answer,
                    generated_tokens=1,
                    execution_time=0.0,
                    usage={"prompt_tokens": self.counts.pop(0)},
                )

        # The first request raises the window to 100k; the second fills 80% of it.
        prose = "long " * 15_000
        repl, buffer = _repl(prose, "/clear", prose, "/context")
        provider = Counting(name="main", context_window=20_000, counts=[100_000, 80_000])
        assume_context_window(provider, 20_000)
        repl._agent.llm_provider = provider
        await repl.run()

        out = buffer.getvalue()
        assert "context used: 80%" in out
        assert "auto-compact" not in out
        assert "when the model rejects a request" in out


class TestSayingWhenPruningIsNoLongerEnough:
    """A compaction that pruned plenty and is still over the limit has to say so.

    Otherwise the next thing the person sees is a rejected request, with nothing
    connecting it to the line that just told them the context was compacted.
    """

    def test_the_warning_appears(self) -> None:
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(
                ExecutionEventType.CONTEXT_COMPACTED,
                tokens_before=195_967,
                tokens_after=189_318,
                changed=True,
                sufficient=False,
                threshold_tokens=133_616,
            )
        )
        out = buffer.getvalue()
        assert "still over the limit" in out
        assert "189.3k" in out, "the numbers must still be there"

    def test_a_sufficient_compaction_carries_no_warning(self) -> None:
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(
                ExecutionEventType.CONTEXT_COMPACTED,
                tokens_before=140_000,
                tokens_after=30_000,
                changed=True,
                sufficient=True,
                threshold_tokens=133_616,
            )
        )
        assert "still over the limit" not in buffer.getvalue()

    def test_an_event_without_the_flag_is_not_treated_as_a_failure(self) -> None:
        """Older events, and the manual path, carry no `sufficient` key."""
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(
                ExecutionEventType.CONTEXT_COMPACTED,
                tokens_before=140_000,
                tokens_after=30_000,
                changed=True,
            )
        )
        assert "still over the limit" not in buffer.getvalue()

    def test_nothing_to_compact_comes_first_and_the_warning_still_follows(self) -> None:
        """ "Nothing was done" is read first, but it is not the whole story: when
        the request is still over the limit, the next line the person sees is a
        rejection, and only the warning connects the two. Seen live after a
        provider rejected a request nothing could be dropped from."""
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(ExecutionEventType.CONTEXT_COMPACTED, changed=False, sufficient=False)
        )
        out = buffer.getvalue()
        assert "nothing to compact" in out
        assert "still over the limit" in out
        assert out.index("nothing to compact") < out.index("still over the limit")

    def test_a_message_alone_over_the_limit_is_not_sent_to_clear(self) -> None:
        """A new conversation would not help a message that alone is over the limit."""
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(
                ExecutionEventType.CONTEXT_COMPACTED,
                changed=False,
                sufficient=False,
                threshold_tokens=24_960,
                request_tokens=34_800,
            )
        )
        out = " ".join(buffer.getvalue().split())
        assert "this message alone" in out
        assert "/clear" not in out

    def test_after_a_rejection_the_planner_says_how_it_goes_on(self) -> None:
        renderer, buffer = _renderer()
        renderer.begin_turn()
        renderer.render(
            _event(
                ExecutionEventType.CONTEXT_COMPACTED,
                changed=False,
                sufficient=False,
                rejected=True,
            )
        )
        assert "still over the limit" not in buffer.getvalue()


class TestMeasuringFromTheProvidersCountInARealSession:
    """Through the runner, two turns: the count of the first request has to survive
    the turn boundary in the conversation state, and both planner loops have to
    record it — they are copies of each other."""

    @staticmethod
    def _repl(planner_name: str, *, counted: bool) -> tuple[Any, io.StringIO]:
        from domyn.agents.planner_strategy import (
            HeuristicEstimator,
            ToolUsePlannerStrategy,
            ToolUseWithThoughtPlannerStrategy,
        )
        from tests.cli.test_repl_session import ScriptedProvider, _repl

        class DenseCounting(ScriptedProvider):
            """Counts three times what chars/3 estimates, as UUIDs and hex do, on a
            window that fits the estimate and not the count. Sized on the first
            request, since its absolute size depends on the agent's preamble."""

            counted: bool = True

            async def generate(self, messages: Any, **kwargs: Any) -> Any:
                estimator = HeuristicEstimator()
                estimate = estimator.estimate_messages(messages)
                estimate += estimator.estimate_tool_definitions(kwargs.get("tools") or [])
                if self.context_window is None:
                    self.context_window = DEFAULT_RESERVE_TOKENS + 2 * estimate
                response = await super().generate(messages, **kwargs)
                if self.counted:
                    response.usage = {"prompt_tokens": 3 * estimate, "completion_tokens": 5}
                return response

        planners = {
            "tool_use": ToolUsePlannerStrategy,
            "tool_use_thought": ToolUseWithThoughtPlannerStrategy,
        }
        repl, buffer = _repl("first", "second")
        repl._agent.planner = planners[planner_name]()
        repl._agent.llm_provider = DenseCounting(counted=counted)
        return repl, buffer

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_the_second_request_is_measured_on_the_first_ones_count(
        self, planner_name: str
    ) -> None:
        repl, buffer = self._repl(planner_name, counted=True)
        await repl.run()
        assert "compacting context" in buffer.getvalue()

    @pytest.mark.parametrize("planner_name", ["tool_use", "tool_use_thought"])
    @pytest.mark.asyncio
    async def test_without_a_count_the_estimate_alone_decides(self, planner_name: str) -> None:
        """The control: same window, same estimate, no count — no compaction."""
        repl, buffer = self._repl(planner_name, counted=False)
        await repl.run()
        assert "compacting context" not in buffer.getvalue()
