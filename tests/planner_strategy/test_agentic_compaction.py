"""The model chooses what to compact: ``compact_context`` and ``AgenticCompaction``.

The model names the calls to compact by number: every response that called tools has
one, shown on each of its results, and it never changes. Their outputs are pruned, or
everything from the first call to the results of the last is summarized, with the
summaries beside it, the reasoning included; either is recorded by event id, so every
later rendering puts it back whatever the conversation has become.
"""

# No `from __future__ import annotations`: builds real agents.
import json
import re
from datetime import UTC, datetime, timedelta, timezone
from itertools import pairwise
from typing import Any, ClassVar

import pytest
from pydantic import ConfigDict, Field

from domyn.agents.agents import Agent
from domyn.agents.core import BaseEvent, ExecutionEventType, Part
from domyn.agents.llm.base import (
    BaseLLMProvider,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    ToolCallFunction,
)
from domyn.agents.planner_strategy import PlannerStrategyFactory
from domyn.agents.planner_strategy.context_management.agentic import (
    COMPACT_CONTEXT,
    CompactionRefusedError,
    call_numbers,
    choose_calls,
    compact_context,
    describe_message,
    format_elapsed,
    numbered_responses,
    offered_compaction_tools,
    result_times,
    select_span,
    with_call_numbers,
)
from domyn.agents.planner_strategy.context_management.budget import HeuristicEstimator
from domyn.agents.planner_strategy.context_management.compaction import (
    REASONING_SUMMARY_END,
    REASONING_SUMMARY_MARKER,
    SUMMARY_MARKER,
    SUMMARY_SOURCE_PREFIX,
    AgenticCompaction,
    Budget,
    CompactionConfig,
    CompactionPlan,
    CompactionPolicy,
    CompactionRecord,
    Compactor,
    ContextSizes,
    PruneOnlyCompaction,
    SummaryOrigin,
    SummarySpan,
    TwoPhaseCompaction,
    _summary_message,
    absorb_adjacent_summaries,
    build_compactor,
    forget_copy,
    read_record,
    record_summary,
    restore_summaries,
    with_detached_reasoning,
)
from domyn.agents.runner import Runner
from domyn.agents.tools import FunctionTool
from domyn.agents.tools.base import FUNCTION_RESERVED_PARAMS

AGENT = "Solo"


# --- building conversations ---------------------------------------------------


def _user(text: str, source: str) -> LLMMessage:
    return LLMMessage(role="user", content=text, source_event_id=source)


def _assistant(text: str, source: str, reasoning: str | None = None) -> LLMMessage:
    return LLMMessage(
        role="assistant", content=text, source_event_id=source, reasoning_content=reasoning
    )


def _call(call_id: str, source: str, path: str) -> LLMMessage:
    return LLMMessage(
        role="assistant",
        tool_calls=[
            LLMToolCall(
                id=call_id,
                type="function",
                function=ToolCallFunction(name="look", arguments=json.dumps({"path": path})),
            )
        ],
        source_event_id=source,
    )


def _result(call_id: str, source: str, text: str) -> LLMMessage:
    return LLMMessage(
        role="tool", content=text, tool_call_id=call_id, name="look", source_event_id=source
    )


def _view() -> list[LLMMessage]:
    """A conversation: two requests, each answered after a tool call, then a third."""
    return [
        LLMMessage(role="system", content="sys"),
        _user("first request about the parser", "u1"),
        _call("c1", "s1", "parser.py"),
        _result("c1", "e1", "def parse(): pass  # parser source"),
        _assistant("The parser is a stub.", "a1"),
        _user("second request about the lexer", "u2"),
        _call("c2", "s2", "lexer.py"),
        _result("c2", "e2", "def lex(): pass  # lexer source"),
        _assistant("The lexer is a stub too.", "a2"),
        _user("third request, the latest", "u3"),
    ]


def _select(
    view: list[LLMMessage],
    first: int,
    last: int,
    *,
    rendered: list[LLMMessage] | None = None,
    record: CompactionRecord | None = None,
    **kwargs: Any,
) -> Any:
    """``select_span`` for calls ``first`` to ``last``, numbered on ``rendered`` (the
    conversation before any compaction is put back; ``view`` when not given)."""
    chosen = choose_calls(numbered_responses(rendered or view), first, last, None)
    return select_span(
        view,
        chosen,
        record=record or CompactionRecord(),
        limit=kwargs.pop("limit", len(view)),
        **kwargs,
    )


# --- the record -----------------------------------------------------------------


class TestTheRecordHoldsSeveralSummaries:
    def test_a_record_with_one_summary_reads_as_a_list_of_one(self) -> None:
        record = CompactionRecord.model_validate(
            {
                "summary": "old",
                "summarized_event_ids": ["a", "b"],
                "reasoning_summary": "thought",
                "generation": 3,
            }
        )

        (span,) = record.summaries
        assert (span.text, span.event_ids, span.reasoning) == ("old", ["a", "b"], "thought")
        assert record.generation == 3
        assert (record.summary, record.reasoning_summary) == ("old", "thought")

    def test_a_record_without_a_summary_reads_as_none(self) -> None:
        record = CompactionRecord.model_validate({"summary": None, "summarized_event_ids": []})

        assert record.summaries == []

    def test_summaries_apart_are_both_kept(self) -> None:
        state: dict[str, Any] = {}
        record_summary(state, AGENT, "first", ["u1", "s1"])

        record = record_summary(state, AGENT, "second", ["u2", "s2"], origin=SummaryOrigin.MODEL)

        assert [s.text for s in record.summaries] == ["first", "second"]
        assert record.summaries[1].origin is SummaryOrigin.MODEL

    def test_a_summary_named_among_the_sources_is_absorbed_with_its_events(self) -> None:
        state: dict[str, Any] = {}
        first = record_summary(state, AGENT, "first", ["u1", "s1"]).summaries[0]

        record = record_summary(state, AGENT, "both", [f"{SUMMARY_SOURCE_PREFIX}{first.id}", "u2"])

        (span,) = record.summaries
        assert span.text == "both"
        assert span.event_ids == ["u1", "s1", "u2"]

    def test_a_summary_whose_events_are_covered_is_absorbed(self) -> None:
        state: dict[str, Any] = {}
        record_summary(state, AGENT, "first", ["u1"])

        record = record_summary(state, AGENT, "wider", ["u1", "u2"])

        assert [s.text for s in record.summaries] == ["wider"]

    def test_every_change_bumps_the_generation(self) -> None:
        state: dict[str, Any] = {}
        record_summary(state, AGENT, "first", ["u1"])
        record_summary(state, AGENT, "second", ["u2"])

        assert read_record(state, AGENT).generation == 2

    def test_the_id_given_is_the_one_kept(self) -> None:
        state: dict[str, Any] = {}

        record = record_summary(state, AGENT, "first", ["u1"], summary_id="abc")

        assert record.summaries[0].id == "abc"


class TestRestoringSeveralSummaries:
    def test_each_summary_is_put_where_its_events_were(self) -> None:
        spans = [
            SummarySpan(id="x", text="about the parser", event_ids=["u1", "s1", "e1", "a1"]),
            SummarySpan(id="y", text="about the lexer", event_ids=["u2", "s2", "e2", "a2"]),
        ]

        out = restore_summaries(_view(), spans)

        assert [m.content for m in out] == [
            "sys",
            f"{SUMMARY_MARKER}\nabout the parser",
            f"{SUMMARY_MARKER}\nabout the lexer",
            "third request, the latest",
        ]
        assert [m.source_event_id for m in out[1:3]] == ["summary:x", "summary:y"]

    def test_two_reasoning_summaries_before_one_reply_are_both_given_to_it(self) -> None:
        view = [*_view(), _assistant("answer", "a3", reasoning="mine")]
        spans = [
            SummarySpan(text="p", reasoning="first thought", event_ids=["u1", "s1", "e1", "a1"]),
            SummarySpan(text="l", reasoning="second thought", event_ids=["u2", "s2", "e2", "a2"]),
        ]

        out = restore_summaries(view, spans)

        assert out[-1].reasoning_content == (
            f"{REASONING_SUMMARY_MARKER}\nfirst thought\n\nsecond thought\n"
            f"{REASONING_SUMMARY_END}\n\nmine"
        )

    def test_replay_puts_back_every_summary(self) -> None:
        state: dict[str, Any] = {}
        record_summary(state, AGENT, "about the parser", ["u1", "s1", "e1", "a1"])
        record_summary(state, AGENT, "about the lexer", ["u2", "s2", "e2", "a2"])

        out = Compactor().replay(_view(), state, AGENT)
        again = Compactor().replay(out, state, AGENT)

        assert sum(SUMMARY_MARKER in str(m.content) for m in out) == 2
        assert [m.content for m in again] == [m.content for m in out]


class TestAbsorbingSummariesAlongside:
    def _with_summary(self) -> list[LLMMessage]:
        return [
            LLMMessage(role="system", content="sys"),
            _summary_message("about the parser", "x"),
            _user("second request about the lexer", "u2"),
            _assistant("The lexer is a stub too.", "a2"),
            _summary_message("about the tests", "y"),
            _user("third request, the latest", "u3"),
        ]

    def test_a_summary_on_either_side_is_taken_in(self) -> None:
        assert absorb_adjacent_summaries(self._with_summary(), 2, 4) == (1, 5)

    def test_the_system_prompt_is_never_taken(self) -> None:
        view = [LLMMessage(role="system", content="sys"), _user("q", "u1")]

        assert absorb_adjacent_summaries(view, 1, 2) == (1, 2)

    def test_the_reasoning_of_a_summary_whose_carrier_is_outside_is_read(self) -> None:
        view = [*self._with_summary(), _assistant("answer", "a3")]
        record = CompactionRecord(
            summaries=[
                SummarySpan(id="x", text="p", reasoning="parser thought", event_ids=["u1"]),
                SummarySpan(id="y", text="t", reasoning="tests thought", event_ids=["u9"]),
            ]
        )

        read = with_detached_reasoning(view, 1, 5, record)

        # The parser summary's reasoning is on `a2`, inside: read there, not twice.
        assert read[0].reasoning_content is None
        # The tests summary's reasoning is on `a3`, outside: given to it.
        assert read[3].reasoning_content == "tests thought"
        assert view[4].reasoning_content is None, "the original was changed"


# --- choosing the calls ----------------------------------------------------------


class TestNumberingTheCalls:
    def test_each_response_that_called_tools_has_a_number(self) -> None:
        responses = numbered_responses(_view())

        assert [r.number for r in responses] == [1, 2]
        assert [r.call_ids for r in responses] == [["c1"], ["c2"]]
        assert responses[0].sources == {"s1", "e1"}
        assert responses[0].named() == "call 1 (look)"

    def test_the_calls_of_one_response_share_it(self) -> None:
        both = LLMMessage(
            role="assistant",
            tool_calls=[*_call("c1", "s1", "a").tool_calls, *_call("c2", "s1", "b").tool_calls],  # type: ignore[misc]
            source_event_id="s1",
        )
        messages = [_user("q", "u1"), both, _result("c1", "e1", "a"), _result("c2", "e2", "b")]

        assert call_numbers(messages) == {"c1": 1, "c2": 1}
        (response,) = numbered_responses(messages)
        assert response.named() == "call 1 (look, look)"
        assert response.sources == {"s1", "e1", "e2"}


class TestChoosingTheCalls:
    def test_from_call_first_to_call_last(self) -> None:
        chosen = choose_calls(numbered_responses(_view()), 1, 2, None)

        assert [r.number for r in chosen.responses] == [1, 2]
        assert chosen.warnings == []
        assert chosen.named() == "call 1 (look) to call 2 (look)"

    def test_first_after_last_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="comes after"):
            choose_calls(numbered_responses(_view()), 2, 1, None)

    def test_a_start_before_call_1_starts_there(self) -> None:
        chosen = choose_calls(numbered_responses(_view()), 0, 1, None)

        assert (chosen.first, chosen.last) == (1, 1)
        (warning,) = chosen.warnings
        assert "no call 0" in warning

    def test_a_range_wholly_before_call_1_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="no call 0"):
            choose_calls(numbered_responses(_view()), 0, 0, None)

    def test_an_end_past_the_last_call_ends_there(self) -> None:
        chosen = choose_calls(numbered_responses(_view()), 1, 7, None)

        assert (chosen.first, chosen.last) == (1, 2)
        (warning,) = chosen.warnings
        assert warning == "call 7 does not exist, so it ends at call 2 (look)"

    def test_an_end_at_this_call_ends_before_it(self) -> None:
        chosen = choose_calls(numbered_responses(_view()), 1, 2, own=2)

        assert (chosen.first, chosen.last) == (1, 1)
        (warning,) = chosen.warnings
        assert warning == "call 2 is not before this one, so it ends at call 1 (look)"

    def test_a_range_wholly_after_this_call_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="Only calls before this one"):
            choose_calls(numbered_responses(_view()), 2, 2, own=2)

    def test_without_an_earlier_call_it_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="no earlier call"):
            choose_calls(numbered_responses(_view()), 1, 1, own=1)

    def test_a_message_is_described_in_a_few_words(self) -> None:
        view = _view()

        assert describe_message(view[1]) == "the user's message 'first request about the parser'"
        assert describe_message(view[2]) == "your call to look"
        assert describe_message(view[3]).startswith("the result of look 'def parse()")
        assert describe_message(view[4]) == "your message 'The parser is a stub.'"
        assert describe_message(_summary_message("s", "x")) == "an earlier summary"


class TestTheStretchOfASummary:
    def test_from_the_first_call_to_the_last_result(self) -> None:
        selection = _select(_view(), 1, 1)

        assert (selection.begin, selection.end) == (2, 4)
        assert (selection.first, selection.last) == (1, 1)
        assert selection.event_ids == ["s1", "e1"]

    def test_the_messages_between_calls_are_included(self) -> None:
        selection = _select(_view(), 1, 2)

        # The answer and the second request between the two calls go too; the first
        # request, before call 1, and the answer after call 2 stay.
        assert (selection.begin, selection.end) == (2, 8)
        assert selection.event_ids == ["s1", "e1", "a1", "u2", "s2", "e2"]

    def test_over_the_latest_request_the_longer_side_is_taken(self) -> None:
        view = [
            *_view(),
            _call("c3", "s3", "tests.py"),
            _result("c3", "e3", "def test(): pass"),
        ]

        selection = _select(view, 2, 3)

        # Call 2 and the answer after it (6..9) before the request, call 3 (10..12)
        # after it: the before side is longer.
        assert (selection.begin, selection.end) == (6, 9)
        assert (selection.first, selection.last) == (2, 2)
        (warning,) = selection.warnings
        assert "'third request, the latest' is the user's latest request" in warning
        assert "only the part before it" in warning
        assert (
            "a range cannot include the user's latest request, but the calls after it can "
            "still be summarized with a range of their own"
        ) in warning

    def test_never_past_this_call(self) -> None:
        selection = _select(_view(), 1, 2, limit=6)

        assert selection.end <= 6


class TestSummariesInTheStretch:
    def _record(self) -> CompactionRecord:
        return CompactionRecord(
            summaries=[SummarySpan(id="x", text="about the parser", event_ids=["s1", "e1"])]
        )

    def _view(self) -> list[LLMMessage]:
        return restore_summaries(_view(), self._record().summaries)

    def test_a_call_already_summarized_alone_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="already in an earlier summary"):
            _select(self._view(), 1, 1, rendered=_view(), record=self._record())

    def test_a_range_from_a_summarized_call_absorbs_its_summary(self) -> None:
        view = self._view()

        selection = _select(view, 1, 2, rendered=_view(), record=self._record())

        assert view[selection.begin].source_event_id == "summary:x"
        assert selection.event_ids[0] == "summary:x"
        assert (selection.first, selection.last) == (1, 2)
        assert any("folded" in note for note in selection.notes)

    def test_a_summary_right_before_is_absorbed(self) -> None:
        rendered = [m for m in _view() if m.source_event_id not in ("a1", "u2")]
        view = restore_summaries(rendered, self._record().summaries)

        selection = _select(view, 2, 2, rendered=rendered, record=self._record())

        assert selection.event_ids == ["summary:x", "s2", "e2"]
        assert any("summary next to it" in note for note in selection.notes)

    def test_a_range_with_messages_before_the_summary_is_not_widened(self) -> None:
        selection = _select(self._view(), 2, 2, rendered=_view(), record=self._record())

        assert selection.event_ids == ["s2", "e2"]


# --- through a runner -----------------------------------------------------------

THOUGHT = "I looked at both files."


def look(path: str) -> str:
    """Look at a path."""
    return f"contents of {path} " + "with plenty of detail. " * 30


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> LLMToolCall:
    return LLMToolCall(
        id=call_id,
        type="function",
        function=ToolCallFunction(name=name, arguments=json.dumps(arguments)),
    )


def _calls(*calls: LLMToolCall, reasoning: str | None = None) -> LLMResponse:
    return LLMResponse(
        content="",
        generated_tokens=1,
        execution_time=0.0,
        tool_calls=list(calls),
        reasoning_content=reasoning,
    )


def _answer(text: str) -> LLMResponse:
    return LLMResponse(content=text, generated_tokens=1, execution_time=0.0)


class _Script(BaseLLMProvider):
    """Answers with ``replies`` in turn, summaries included, and records every request."""

    type: str = "script"
    name: str = "script"
    model_name: str = "script"
    supported_structured_outputs: list[Any] | None = None
    reasoning_content_key: ClassVar[str | None] = "reasoning_content"
    model_config = ConfigDict(arbitrary_types_allowed=True)

    replies: list[LLMResponse | Exception] = Field(default_factory=list)
    requests: list[list[LLMMessage]] = Field(default_factory=list)

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.requests.append([m.model_copy(deep=True) for m in messages])
        reply = self.replies[len(self.requests) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def generate_streaming(self, messages: list[LLMMessage], **kwargs: Any) -> Any:
        yield await self.generate(messages, **kwargs)


def _agent(provider: BaseLLMProvider, compactor: dict[str, Any] | None = None) -> Agent:
    return Agent(
        name=AGENT,
        description="the agent",
        instruction="answer",
        llm_provider=provider,
        tools=[FunctionTool(func=look)],
        stream=False,
        planner=PlannerStrategyFactory.from_config(
            {"type": "tool_use_thought", "compactor": compactor or {"strategy": "agentic"}},
            save_in_registry=False,
        ),
    )


async def _turn(runner: Runner, agent: Agent, text: str, conversation: str) -> list[BaseEvent]:
    ask = BaseEvent(
        event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text=text)]
    )
    return [
        e
        async for e in runner.run(
            application_name="agentic",
            user_id="u",
            conversation_id=conversation,
            root=agent,
            user_input=ask,
        )
    ]


def _first_turn() -> list[LLMResponse]:
    return [
        _calls(
            _tool_call("c1", "look", {"path": "a.txt", "reasoning": "look at a"}),
            _tool_call("c2", "look", {"path": "b.txt", "reasoning": "look at b"}),
            reasoning=THOUGHT,
        ),
        _answer("Both files are long lists."),
    ]


def _compact_call(
    first: int,
    last: int,
    focus: str = "",
    summarize: bool | None = True,
    call_id: str = "k1",
) -> LLMResponse:
    """A ``compact_context`` call; ``summarize`` ``None`` leaves the argument out."""
    arguments: dict[str, Any] = {"first": first, "last": last, "reasoning": "free context"}
    if focus:
        arguments["focus"] = focus
    if summarize is not None:
        arguments["summarize"] = summarize
    return _calls(_tool_call(call_id, "compact_context", arguments))


SUMMARIZED = "<summary>\nThe user asked for a.txt and b.txt; both were read.\n</summary>\n" + (
    "<reasoning>\nI had read both files.\n</reasoning>"
)


def _texts(messages: list[LLMMessage]) -> str:
    return "\n".join(str(m.content) for m in messages)


class TestTheToolThroughARunner:
    @pytest.mark.asyncio
    async def test_the_stretch_is_replaced_from_the_next_step_on(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 1),
                _answer(SUMMARIZED),
                _answer("Done."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "conv")

        events = await _turn(runner, agent, "now tidy up", "conv")

        summarizer_request, after = provider.requests[3], provider.requests[4]
        assert "contents of a.txt" in _texts(summarizer_request)
        assert "contents of a.txt" not in _texts(after)
        assert f"{SUMMARY_MARKER}\nThe user asked for a.txt and b.txt" in _texts(after)
        assert "now tidy up" in _texts(after), "the latest request was summarized"
        (end,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        observation = str(end.action.observation)
        assert "Summarized call 1 (look, look) (3 messages)" in observation
        assert "every call keeps its number" in observation
        assert re.search(r"About [\d,]+ tokens saved, \d+% of the context\.", observation)

    @pytest.mark.asyncio
    async def test_pruning_replaces_the_tool_outputs_and_keeps_the_messages(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                # No `summarize`: pruning is the default.
                _compact_call(1, 1, summarize=None),
                _answer("Done."),
                _answer("ok"),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "pruned")

        events = await _turn(runner, agent, "now tidy up", "pruned")
        await _turn(runner, agent, "anything else?", "pruned")

        assert len(provider.requests) == 5, "pruning asked a model"
        for after in provider.requests[3:]:
            assert "contents of a.txt" not in _texts(after)
            assert "contents of b.txt" not in _texts(after)
            assert "Both files are long lists." in _texts(after)
            assert SUMMARY_MARKER not in _texts(after)
            assert sum("output dropped" in str(m.content) for m in after) == 2
        (end,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        observation = str(end.action.observation)
        assert "Pruned 2 tool outputs of call 1 (look, look)" in observation
        assert "Every call keeps its number." in observation
        assert re.search(r"About [\d,]+ tokens saved, \d+% of the context\.", observation)

    @pytest.mark.asyncio
    async def test_pruning_calls_already_pruned_changes_nothing(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 1, summarize=False),
                _compact_call(1, 1, summarize=False, call_id="k2"),
                _answer("Done."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "nothing")

        events = await _turn(runner, agent, "now tidy up", "nothing")

        assert not [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        ends = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        assert "Nothing was pruned in call 1 (look, look)" in str(ends[1].action.observation)

    @pytest.mark.asyncio
    async def test_a_range_past_this_call_is_cut_and_the_model_told(self) -> None:
        # Call 2 is the compaction itself.
        provider = _Script(
            replies=[*_first_turn(), _compact_call(1, 9), _answer(SUMMARIZED), _answer("Done.")]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "clamped")

        events = await _turn(runner, agent, "now tidy up", "clamped")

        assert not [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        (end,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        observation = str(end.action.observation)
        assert "Summarized call 1 (look, look) (3 messages)" in observation
        assert "Not the calls you named (1 to 9)" in observation
        assert "call 9 is not before this one, so it ends at call 1 (look, look)" in observation

    @pytest.mark.asyncio
    async def test_later_turns_get_the_summary_back(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 1),
                _answer(SUMMARIZED),
                _answer("Done."),
                _answer("Still here."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "later")
        await _turn(runner, agent, "now tidy up", "later")

        await _turn(runner, agent, "and now?", "later")

        last = provider.requests[-1]
        assert sum(SUMMARY_MARKER in str(m.content) for m in last) == 1
        assert "contents of a.txt" not in _texts(last)
        # The call that made it and its result are still there, after the summary.
        assert any(
            m.tool_calls and m.tool_calls[0].function.name == "compact_context" for m in last
        )

    @pytest.mark.asyncio
    async def test_the_reasoning_summary_goes_to_the_next_reply(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 1),
                _answer(SUMMARIZED),
                _answer("Done."),
                _answer("Still here."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "reasoning")
        await _turn(runner, agent, "now tidy up", "reasoning")
        await _turn(runner, agent, "and now?", "reasoning")

        carrying = [
            m for m in provider.requests[-1] if REASONING_SUMMARY_MARKER in str(m.reasoning_content)
        ]
        assert len(carrying) == 1
        assert "I had read both files." in str(carrying[0].reasoning_content)

    @pytest.mark.asyncio
    async def test_focus_reaches_the_summarizer(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 1, focus="keep the file names"),
                _answer(SUMMARIZED),
                _answer("Done."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "focus")
        await _turn(runner, agent, "now tidy up", "focus")

        assert "keep the file names" in _texts(provider.requests[3])

    @pytest.mark.asyncio
    async def test_a_refusal_reaches_the_model_and_records_nothing(self) -> None:
        provider = _Script(replies=[*_first_turn(), _compact_call(5, 1), _answer("Fine.")])
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "refused")

        events = await _turn(runner, agent, "now tidy up", "refused")

        (error,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        assert "comes after" in str(error.error_message or error.action.observation)
        info = await runner.conversation_manager.get_conversation("agentic", "u", "refused")
        assert not read_record(info.state, AGENT).summaries

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("failure", "named"),
        [(_answer(""), "ValueError"), (TimeoutError("slow"), "TimeoutError")],
        ids=["empty summary", "timeout"],
    )
    async def test_a_failed_summary_falls_back_to_pruning_and_says_so(
        self, failure: LLMResponse | Exception, named: str
    ) -> None:
        provider = _Script(
            replies=[*_first_turn(), _compact_call(1, 1), failure, _answer("Fine."), _answer("ok")]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "failed")

        events = await _turn(runner, agent, "now tidy up", "failed")
        await _turn(runner, agent, "anything else?", "failed")

        assert not [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        (end,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        observation = str(end.action.observation)
        assert f"the summary could not be written ({named})" in observation
        assert "pruned instead" in observation
        assert "Pruned 2 tool outputs of call 1 (look, look)" in observation
        assert "Every call keeps its number." in observation
        for after in provider.requests[4:]:
            assert SUMMARY_MARKER not in _texts(after)
            assert "contents of a.txt" not in _texts(after)
            assert "Both files are long lists." in _texts(after)
        info = await runner.conversation_manager.get_conversation("agentic", "u", "failed")
        assert not read_record(info.state, AGENT).summaries

    @pytest.mark.asyncio
    async def test_a_failed_summary_with_nothing_to_prune_records_nothing(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 1, summarize=False),
                _compact_call(1, 1, call_id="k2"),
                TimeoutError("slow"),
                _answer("Fine."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "nothing to prune")

        events = await _turn(runner, agent, "now tidy up", "nothing to prune")

        (error,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        message = str(error.error_message or error.action.observation)
        assert "Nothing was compacted: the summary could not be written (TimeoutError)" in message
        assert "none of the outputs of call 1 (look, look) is long enough" in message
        info = await runner.conversation_manager.get_conversation(
            "agentic", "u", "nothing to prune"
        )
        record = read_record(info.state, AGENT)
        assert not record.summaries
        assert len(record.pruned_event_ids) == 2, "the earlier pruning changed"

    @pytest.mark.asyncio
    async def test_two_calls_in_one_response_run_in_order_and_the_second_absorbs_the_first(
        self,
    ) -> None:
        both = _calls(
            _tool_call(
                "k1",
                "compact_context",
                {"first": 1, "last": 1, "summarize": True, "reasoning": "r"},
            ),
            _tool_call(
                "k2",
                "compact_context",
                # The numbers do not change with the first call's summary.
                {"first": 1, "last": 2, "summarize": True, "reasoning": "r"},
            ),
        )
        provider = _Script(
            replies=[
                *_first_turn(),
                _calls(_tool_call("c3", "look", {"path": "c.txt", "reasoning": "look at c"})),
                _answer("C is short."),
                both,
                _answer("<summary>About a and b.</summary>"),
                _answer("<summary>About a, b and c.</summary>"),
                _answer("Done."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "two")
        await _turn(runner, agent, "now read c.txt", "two")

        events = await _turn(runner, agent, "tidy up", "two")

        # The second summary was written from a stretch holding the first.
        assert "About a and b." in _texts(provider.requests[6])
        ends = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        assert "folded into the new one" in str(ends[1].action.observation)
        info = await runner.conversation_manager.get_conversation("agentic", "u", "two")
        (span,) = read_record(info.state, AGENT).summaries
        assert span.text == "About a, b and c."
        last = provider.requests[-1]
        assert sum(SUMMARY_MARKER in str(m.content) for m in last) == 1
        assert "contents of" not in _texts(last)

    @pytest.mark.asyncio
    async def test_the_tool_is_offered_with_its_concurrency_key(self) -> None:
        provider = _Script(replies=[_answer("hi")])
        await _turn(Runner(), _agent(provider), "hello", "offered")

        assert COMPACT_CONTEXT.concurrency_key == "context"
        assert "context_compaction" in FUNCTION_RESERVED_PARAMS
        assert "context_compaction" not in json.dumps(COMPACT_CONTEXT.tool_definition)


class TestWhenTheToolIsOffered:
    def _definitions(self, agent: Agent) -> list[str]:
        manager = agent.planner.context_manager

        class _Context:
            handoff_targets_description: ClassVar[list[Any]] = []
            state: ClassVar[dict[str, Any]] = {}

        return [
            d["function"]["name"]
            for d in manager.get_tool_definitions(agent, _Context())  # type: ignore[arg-type]
        ]

    def test_under_agentic(self) -> None:
        assert "compact_context" in self._definitions(_agent(_Script()))

    @pytest.mark.parametrize("strategy", ["two_phase", "prune_only", "noop"])
    def test_not_under_the_others(self, strategy: str) -> None:
        agent = _agent(_Script(), {"strategy": strategy})

        assert "compact_context" not in self._definitions(agent)
        assert offered_compaction_tools(agent) == []

    def test_not_to_an_agent_without_tools(self) -> None:
        agent = _agent(_Script())
        agent.tools = []

        assert "compact_context" not in self._definitions(agent)

    def test_not_when_the_agent_has_its_own_by_that_name(self) -> None:
        agent = _agent(_Script())

        async def compact_context(note: str) -> str:
            """Mine."""
            return note

        mine = FunctionTool(func=compact_context)
        agent.tools.append(mine)

        assert self._definitions(agent).count("compact_context") == 1
        assert agent.get_tool_by_name("compact_context") is mine

    def test_the_agent_resolves_its_name(self) -> None:
        assert _agent(_Script()).get_tool_by_name("compact_context") is COMPACT_CONTEXT
        assert (
            _agent(_Script(), {"strategy": "two_phase"}).get_tool_by_name("compact_context") is None
        )

    @pytest.mark.asyncio
    async def test_without_its_object_it_refuses(self) -> None:
        with pytest.raises(CompactionRefusedError):
            await compact_context(1, 2)


# --- the context in the tags ------------------------------------------------------


def _tagged(message: LLMMessage) -> str:
    content = message.content
    text = content[0]["text"] if isinstance(content, list) else str(content)  # type: ignore[index]
    return text.split("\n")[0]


def _context_total(tag: str) -> int:
    found = re.search(r"context so far ~([\d,]+) tokens", tag)
    assert found is not None, tag
    return int(found.group(1).replace(",", ""))


class _Counting(_Script):
    """Reports a prompt count ``factors[i]`` times the estimate of request ``i``'s
    messages, so the correction changes from one request to the next."""

    factors: list[float] = Field(default_factory=list)

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        reply = await super().generate(messages, **kwargs)
        factor = self.factors[len(self.requests) - 1]
        counted = int(HeuristicEstimator().estimate_messages(messages) * factor)
        return reply.model_copy(update={"usage": {"prompt_tokens": counted}})


class TestTheContextInTheTags:
    def test_the_size_to_aim_for_and_where_it_compacts(self) -> None:
        sizes = ContextSizes(target_tokens=128_000, limit_tokens=180_000)

        assert sizes.describe(104_000) == (
            "context so far ~104,000 tokens, try to keep it under 128,000 · "
            "compacted automatically at 180,000"
        )
        assert ContextSizes(limit_tokens=180_000).describe(5) == (
            "context so far ~5 tokens · compacted automatically at 180,000"
        )
        assert ContextSizes(target_tokens=9).describe(5) == (
            "context so far ~5 tokens, try to keep it under 9"
        )

    def test_the_correction_goes_with_the_text_it_was_measured_on(self) -> None:
        sizes = ContextSizes(correction_tokens=1_000, correction_base_tokens=4_000)

        assert sizes.total(2_000) == 2_500, "half the text, half the correction"
        assert sizes.total(4_000) == 5_000
        assert sizes.total(6_000) == 7_000, "what was added since has no correction"
        assert ContextSizes(correction_tokens=-50).total(20) == 0

    def test_each_result_says_the_context_up_to_it(self) -> None:
        estimator = HeuristicEstimator()
        messages = [
            LLMMessage(role="system", content="s"),
            LLMMessage(role="user", content="list a"),
            _call("c1", "s1", "a"),
            _result("c1", "e1", "x" * 3_000),
            LLMMessage(role="user", content="and b"),
            _call("c2", "s2", "b"),
            _result("c2", "e2", "y" * 30),
        ]
        sizes = ContextSizes(tool_definition_tokens=500, limit_tokens=50_000)

        out = with_call_numbers(list(messages), call_numbers(messages), estimator, sizes)

        first, second = _tagged(out[3]), _tagged(out[6])
        assert first.startswith("[call 1 · context so far ~")
        assert second.startswith("[call 2 · context so far ~")
        assert _context_total(first) == 500 + estimator.estimate_messages(messages[:4])
        assert _context_total(second) == 500 + estimator.estimate_messages(messages)
        assert first.endswith("compacted automatically at 50,000]")

    def test_a_tag_is_written_again_while_what_precedes_it_is_unchanged(self) -> None:
        estimator = HeuristicEstimator()
        messages = [
            LLMMessage(role="user", content="list a"),
            _call("c1", "s1", "a"),
            _result("c1", "e1", "out"),
        ]
        tags: dict[str, Any] = {}
        before = ContextSizes(limit_tokens=10_000)
        with_call_numbers(list(messages), call_numbers(messages), estimator, before, tags)

        # A new count and another threshold: the tag already sent stays as it was.
        after = ContextSizes(correction_tokens=900, correction_base_tokens=100, limit_tokens=20_000)
        longer = [
            *messages,
            LLMMessage(role="user", content="more"),
            _call("c2", "s2", "b"),
            _result("c2", "e2", "x"),
        ]
        out = with_call_numbers(list(longer), call_numbers(longer), estimator, after, tags)

        assert _tagged(out[2]).endswith("compacted automatically at 10,000]")
        assert _tagged(out[5]).endswith("compacted automatically at 20,000]")
        assert set(tags) == {"e1", "e2"}

        # Something before it changed: the cache is lost from there anyway, so it is
        # written again, and a result no longer in the request is forgotten.
        changed = [LLMMessage(role="user", content="list a, please"), *longer[1:3]]
        out = with_call_numbers(list(changed), call_numbers(changed), estimator, after, tags)

        assert _tagged(out[2]).endswith("compacted automatically at 20,000]")
        assert set(tags) == {"e1"}

    def test_the_time_into_the_turn(self) -> None:
        start = datetime(2026, 1, 1, 9, 0, 0)

        def event(event_id: str, turn: str | None, seconds: int) -> BaseEvent:
            return BaseEvent(
                event_type=ExecutionEventType.TOOL_END,
                author=AGENT,
                event_id=event_id,
                turn_id=turn,
                timestamp=start + timedelta(seconds=seconds),
            )

        aware = event("aware", "t1", 0).model_copy(
            update={"timestamp": datetime(2026, 1, 1, 10, tzinfo=UTC)}
        )
        times = result_times(
            [
                event("a", "t1", 0),
                event("b", "t1", 725),
                event("c", "t2", 900),
                event("d", "t2", 945),
                event("e", None, 5),
                aware,
            ]
        )

        assert times == {
            "a": timedelta(0),
            "b": timedelta(seconds=725),
            "c": timedelta(0),
            "d": timedelta(seconds=45),
        }
        assert [format_elapsed(timedelta(seconds=n)) for n in (45, 725, 3_780)] == [
            "45s",
            "12m 05s",
            "1h 03m",
        ]

        messages = [
            LLMMessage(role="user", content="list a"),
            _call("c1", "s1", "a"),
            _result("c1", "b", "x"),
        ]
        out = with_call_numbers(
            list(messages), call_numbers(messages), HeuristicEstimator(), times=times
        )
        assert _tagged(out[2]).startswith("[call 1 · 12m 05s into the turn · context so far ~")

    def test_a_copy_forgets_its_tags_with_its_record(self) -> None:
        state: dict[str, Any] = {}
        Compactor(strategy=AgenticCompaction()).tags(state, f"{AGENT}#copy:i1")["e1"] = [1, "x"]

        assert forget_copy(state, AGENT, "i1")
        assert state["context_tags"] == {}

    @pytest.mark.asyncio
    async def test_through_a_runner_with_the_size_to_aim_for(self) -> None:
        provider = _Script(replies=[*_first_turn()])
        provider.context_window = 100_000
        agent = _agent(provider, {"strategy": "agentic", "max_context_tokens": 5_000})

        await _turn(Runner(), agent, "list a and b", "aim")

        tags = [_tagged(m) for m in provider.requests[1] if m.role == "tool"]
        assert len(tags) == 2
        assert all(re.match(r"\[call 1 · \d+s into the turn · context so far ~", t) for t in tags)
        threshold = agent.planner.compactor.assess(provider.requests[1], agent).threshold_tokens  # type: ignore[attr-defined]
        for tag in tags:
            assert (
                f", try to keep it under 5,000 · compacted automatically at {threshold:,}]" in tag
            )
        assert _context_total(tags[0]) < _context_total(tags[1])

    @pytest.mark.asyncio
    async def test_without_a_known_window_it_says_the_size_alone(self) -> None:
        provider = _Script(replies=[*_first_turn()])
        await _turn(Runner(), _agent(provider), "list a and b", "unknown")

        tags = [_tagged(m) for m in provider.requests[1] if m.role == "tool"]
        assert tags and all(tag.endswith(" tokens]") for tag in tags)

    @pytest.mark.asyncio
    async def test_a_new_count_changes_no_request_already_sent(self) -> None:
        provider = _Counting(
            replies=[
                *_first_turn(),
                _calls(_tool_call("c3", "look", {"path": "c.txt", "reasoning": "look at c"})),
                _answer("Done."),
            ],
            factors=[1.5, 2.0, 2.5, 3.0],
        )
        provider.context_window = 100_000
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "counted")

        await _turn(runner, agent, "now read c", "counted")

        for earlier, later in pairwise(provider.requests):
            assert [m.model_dump() for m in later[: len(earlier)]] == [
                m.model_dump() for m in earlier
            ]
        # The latest result carries the provider's correction: more than the estimate.
        last = provider.requests[-1]
        latest = _context_total(_tagged([m for m in last if m.role == "tool"][-1]))
        assert latest > HeuristicEstimator().estimate_messages(last)


# --- the call numbers -----------------------------------------------------------


class TestTheCallNumbers:
    def test_each_result_carries_its_number_and_the_context_up_to_it(self) -> None:
        estimator = HeuristicEstimator()
        both = LLMMessage(
            role="assistant",
            content="reading both",
            reasoning_content="I need a and b.",
            tool_calls=[*_call("c1", "s1", "a").tool_calls, *_call("c2", "s1", "b").tool_calls],  # type: ignore[misc]
            source_event_id="s1",
        )
        messages = [
            LLMMessage(role="system", content="s"),
            LLMMessage(role="user", content="list a and b"),
            both,
            _result("c1", "e1", "x" * 3_000),
            _result("c2", "e2", [{"type": "text", "text": "y"}]),  # type: ignore[arg-type]
            LLMMessage(role="assistant", content="done"),
        ]
        out = with_call_numbers(list(messages), call_numbers(messages), estimator)

        first = re.match(r"\[call 1 · context so far ~([\d,]+) tokens\]\n", str(out[3].content))
        assert first is not None
        assert int(first.group(1).replace(",", "")) == estimator.estimate_messages(messages[:4])
        second = re.match(
            r"\[call 1 · context so far ~([\d,]+) tokens\]$",
            out[4].content[0]["text"],  # type: ignore[index]
        )
        assert second is not None
        assert int(second.group(1).replace(",", "")) == estimator.estimate_messages(messages[:5])
        for index in (0, 1, 2, 5):
            assert out[index] is messages[index], "a message other than a result was changed"
        assert str(messages[3].content).startswith("xxx"), "the original was changed"

    @pytest.mark.asyncio
    async def test_the_numbers_are_the_ones_the_tool_reads_and_never_change(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _calls(_tool_call("c3", "look", {"path": "c.txt", "reasoning": "look at c"})),
                _compact_call(1, 1),
                _answer(SUMMARIZED),
                _answer("Done."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "tagged")

        await _turn(runner, agent, "now read c and tidy up", "tagged")

        request = provider.requests[3]
        results = [m for m in request if m.role == "tool"]
        assert [str(m.content)[: len("[call 1 · ")] for m in results] == ["[call 1 · "] * 2 + [
            "[call 2 · "
        ]
        assert all(m.role == "tool" or "[call" not in str(m.content) for m in request)
        assert "[call" not in _texts(provider.requests[4]), "the summarizer read the tags"
        after = provider.requests[5]
        assert SUMMARY_MARKER in _texts(after)
        tagged = [str(m.content).split("]")[0] for m in after if m.role == "tool"]
        # Call 2 keeps its number once call 1 is summarized; 3 is the compaction.
        assert [tag.split(" · ")[0] for tag in tagged] == ["[call 2", "[call 3"]

    @pytest.mark.asyncio
    async def test_a_request_starts_as_the_one_before_it(self) -> None:
        # What a provider caches is the start of a request: the tags of the messages
        # already sent must not change when more are added.
        provider = _Script(replies=[*_first_turn(), _answer("Fine.")])
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "cached")

        await _turn(runner, agent, "anything else?", "cached")

        for earlier, later in pairwise(provider.requests):
            assert [m.model_dump() for m in later[: len(earlier)]] == [
                m.model_dump() for m in earlier
            ]

    @pytest.mark.asyncio
    async def test_not_under_another_strategy(self) -> None:
        provider = _Script(replies=[*_first_turn()])
        await _turn(Runner(), _agent(provider, {"strategy": "two_phase"}), "list a and b", "x")

        assert all("[call" not in _texts(request) for request in provider.requests)


# --- configuration --------------------------------------------------------------


class TestConfiguration:
    def test_agentic_defaults_to_two_phase_at_the_threshold(self) -> None:
        compactor = build_compactor(CompactionConfig(strategy="agentic"))

        assert isinstance(compactor.strategy, AgenticCompaction)
        assert isinstance(compactor.strategy.fallback, TwoPhaseCompaction)
        assert compactor.strategy_name == "agentic"

    def test_its_fallback(self) -> None:
        compactor = build_compactor(CompactionConfig(strategy="agentic", fallback="prune_only"))

        assert isinstance(compactor.strategy, AgenticCompaction)
        assert isinstance(compactor.strategy.fallback, PruneOnlyCompaction)

    def test_an_unknown_or_agentic_fallback_is_two_phase(self) -> None:
        for name in ("nonsense", "agentic"):
            strategy = build_compactor(CompactionConfig(strategy="agentic", fallback=name)).strategy

            assert isinstance(strategy, AgenticCompaction)
            assert isinstance(strategy.fallback, TwoPhaseCompaction)

    def test_reasoning_applies_to_both_summarizers(self) -> None:
        strategy = build_compactor(
            CompactionConfig(strategy="agentic", reasoning="ignore")
        ).strategy

        assert isinstance(strategy, AgenticCompaction)
        assert isinstance(strategy.fallback, TwoPhaseCompaction)
        assert strategy.summarizer.reasoning == "ignore"
        assert strategy.fallback.summarizer.reasoning == "ignore"

    def test_the_agentic_options_are_ignored_elsewhere(self) -> None:
        compactor = build_compactor(CompactionConfig(strategy="prune_only", fallback="noop"))

        assert isinstance(compactor.strategy, PruneOnlyCompaction)

    def test_it_replays_with_the_fallbacks_pruner(self) -> None:
        strategy = AgenticCompaction()

        assert strategy.pruner is strategy.fallback.pruner  # type: ignore[attr-defined]
        assert AgenticCompaction(fallback=PruneOnlyCompaction()).pruner is not None


# --- automatic summaries beside the model's ---------------------------------------


class _Summarizes:
    context_window = 6_000
    reasoning_key_in_use = None

    def __init__(self) -> None:
        self.seen: list[list[LLMMessage]] = []

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.seen.append(list(messages))
        return LLMResponse(
            content="An automatic summary.", generated_tokens=1, execution_time=0.0, usage={}
        )


class TestTheAutomaticPathAbsorbsTheModels:
    @pytest.mark.asyncio
    async def test_a_model_summary_inside_or_beside_its_middle_is_taken_in(self) -> None:
        state: dict[str, Any] = {}
        record_summary(
            state, AGENT, "the model's summary", ["q0", "a0"], origin=SummaryOrigin.MODEL
        )
        conversation = [LLMMessage(role="system", content="sys")]
        for index in range(30):
            conversation.append(_user(f"question {index} " + "detail. " * 40, f"q{index}"))
            conversation.append(_assistant(f"answer {index} " + "length. " * 60, f"a{index}"))
        provider = _Summarizes()

        class _Agent:
            llm_provider = provider
            name = AGENT

        compactor = Compactor(
            strategy=TwoPhaseCompaction(),
            policy=CompactionPolicy(reserve_tokens=1_000, keep_recent_tokens=1_000),
        )
        replayed = compactor.replay(conversation, state, AGENT)
        plan = compactor.assess(replayed, _Agent())
        out, _ = await compactor.run(replayed, plan, state, AGENT)

        (span,) = read_record(state, AGENT).summaries
        assert span.text == "An automatic summary."
        assert {"q0", "a0"} <= set(span.event_ids)
        assert sum(SUMMARY_MARKER in str(m.content) for m in out) == 1
        assert "the model's summary" in _texts(provider.seen[0])
