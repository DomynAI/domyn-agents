"""The model chooses what to summarize: ``compact_context`` and ``AgenticCompaction``.

The model names a stretch by the numbers of its first and last message; the stretch
is widened to whole tool calls and to the summaries beside it, summarized by the
strategy's summarizer, the reasoning included, and recorded by event id, so every
later rendering puts the summary back whatever the conversation has become.
"""

# No `from __future__ import annotations`: builds real agents.
import json
import re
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
    compact_context,
    describe_message,
    offered_compaction_tools,
    select_span,
    with_message_numbers,
    with_usage_notice,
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
    PruneOnlyCompaction,
    SummaryOrigin,
    SummarySpan,
    TwoPhaseCompaction,
    _summary_message,
    absorb_adjacent_summaries,
    build_compactor,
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


def _select(view: list[LLMMessage], first: int, last: int, **kwargs: Any) -> tuple[int, int]:
    selection = select_span(view, first, last, limit=kwargs.pop("limit", len(view)), **kwargs)
    return selection.begin, selection.end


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


# --- choosing the stretch -------------------------------------------------------


class TestFindingTheStretch:
    # In `_view()` the number the model counts is the position: the system prompt is 0.

    def test_from_message_first_to_message_last(self) -> None:
        assert _select(_view(), 1, 4) == (1, 5)

    def test_the_numbers_are_reported(self) -> None:
        selection = select_span(_view(), 5, 8, limit=10)

        assert (selection.first_number, selection.last_number) == (5, 8)

    def test_one_message_is_a_stretch(self) -> None:
        assert _select(_view(), 4, 4) == (4, 5)

    def test_first_after_last_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="comes after"):
            _select(_view(), 4, 1)

    def test_a_start_before_the_first_message_starts_there(self) -> None:
        selection = select_span(_view(), 0, 4, limit=10)

        assert (selection.begin, selection.end) == (1, 5)
        assert selection.first_number == 1
        (warning,) = selection.warnings
        assert "no message 0" in warning

    def test_a_stretch_wholly_before_the_first_message_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="no message 0"):
            _select(_view(), 0, 0)

    def test_without_a_system_prompt_the_first_message_is_1(self) -> None:
        assert _select(_view()[1:], 1, 4) == (0, 4)

    def test_an_end_past_the_call_ends_before_it(self) -> None:
        selection = select_span(_view(), 1, 7, limit=6)

        assert (selection.begin, selection.end) == (1, 6)
        assert (selection.first_number, selection.last_number) == (1, 5)
        (warning,) = selection.warnings
        assert "message 7 is not before this call" in warning
        assert "message 5 (the user's message 'second request" in warning

    def test_a_stretch_wholly_after_the_call_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="message 5") as refused:
            _select(_view(), 6, 7, limit=6)

        assert "second request" in str(refused.value)

    def test_the_recalled_memory_is_counted_but_never_summarized(self) -> None:
        assert _select(_view(), 2, 5, injected=1) == (1, 5)
        selection = select_span(_view(), 1, 5, limit=10, injected=1)

        assert (selection.begin, selection.end) == (1, 5)
        assert "recalled memory" in selection.warnings[0]

    def test_a_stretch_within_the_limits_has_no_warning(self) -> None:
        assert select_span(_view(), 1, 4, limit=10).warnings == []

    def test_a_message_is_described_in_a_few_words(self) -> None:
        view = _view()

        assert describe_message(view[1]) == "the user's message 'first request about the parser'"
        assert describe_message(view[2]) == "your call to look"
        assert describe_message(view[3]).startswith("the result of look 'def parse()")
        assert describe_message(view[4]) == "your message 'The parser is a stub.'"
        assert describe_message(_summary_message("s", "x")) == "an earlier summary"


class TestWideningToWholeCalls:
    def test_a_start_on_a_result_goes_back_to_its_call(self) -> None:
        assert _select(_view(), 3, 4) == (2, 5)

    def test_an_end_on_a_call_goes_on_to_its_result(self) -> None:
        selection = select_span(_view(), 5, 6, limit=10)

        assert (selection.begin, selection.end) == (5, 8)
        assert (selection.first_number, selection.last_number) == (5, 7)
        assert any("whole tool calls" in note for note in selection.notes)

    def test_an_end_on_the_latest_request_ends_before_it(self) -> None:
        selection = select_span(_view(), 5, 9, limit=10)

        assert (selection.begin, selection.end) == (5, 9)
        (warning,) = selection.warnings
        assert "message 9 (the user's message 'third request" in warning
        assert "only the part before it" in warning

    def test_the_latest_request_alone_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match=r"Message 9 .* latest request"):
            _select(_view(), 9, 9)

    def test_over_the_latest_request_the_longer_side_is_taken(self) -> None:
        view = [
            *_view(),
            _call("c3", "s3", "tests.py"),
            _result("c3", "e3", "def test(): pass"),
            _assistant("Looked at the tests.", "a3"),
        ]

        selection = select_span(view, 7, 12, limit=13)

        # 7..8 before the request, 10..12 after it: the after side is longer.
        assert (selection.begin, selection.end) == (10, 13)
        (warning,) = selection.warnings
        assert "only the part after it" in warning
        assert "the rest stays as it was" in warning

    def test_more_requests_can_be_kept(self) -> None:
        selection = select_span(_view(), 5, 8, limit=10, keep_last_user_messages=2)

        assert (selection.begin, selection.end) == (6, 9)
        assert "message 5 (the user's message 'second request" in selection.warnings[0]


class TestSummariesInTheStretch:
    def _view(self) -> list[LLMMessage]:
        return [
            LLMMessage(role="system", content="sys"),
            _summary_message("about the parser", "x"),
            _user("second request about the lexer", "u2"),
            _assistant("The lexer is a stub too.", "a2"),
            _user("third request about the tests", "u3"),
            _assistant("The tests pass.", "a3"),
            _user("fourth request, the latest", "u4"),
        ]

    def test_a_summary_right_before_is_absorbed(self) -> None:
        selection = select_span(self._view(), 2, 3, limit=7)

        assert (selection.begin, selection.end) == (1, 4)
        assert selection.event_ids == ["summary:x", "u2", "a2"]
        assert any("summary next to it" in note for note in selection.notes)

    def test_a_summary_inside_is_absorbed(self) -> None:
        selection = select_span(self._view(), 1, 3, limit=7)

        assert (selection.begin, selection.end) == (1, 4)
        assert any("folded" in note for note in selection.notes)

    def test_a_summary_alone_is_refused(self) -> None:
        with pytest.raises(CompactionRefusedError, match="already a summary"):
            select_span(self._view(), 1, 1, limit=7)

    def test_a_stretch_with_a_summary_between_is_not_widened(self) -> None:
        selection = select_span(self._view(), 4, 5, limit=7)

        assert (selection.begin, selection.end) == (4, 6)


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


def _compact_call(first: int, last: int, focus: str = "", llm_summary: bool = True) -> LLMResponse:
    arguments: dict[str, Any] = {"first": first, "last": last, "reasoning": "free context"}
    if focus:
        arguments["focus"] = focus
    if not llm_summary:
        arguments["llm_summary"] = False
    return _calls(_tool_call("k1", "compact_context", arguments))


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
                _compact_call(1, 5),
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
        assert "Summarized messages 1 to 5 (5 messages)" in observation
        assert "from the user's message 'USER INPUT: list a and b'" in observation
        assert "to your message 'Both files are long lists.'" in observation
        assert re.search(r"About [\d,]+ tokens saved, \d+% of the context\.", observation)

    @pytest.mark.asyncio
    async def test_pruning_replaces_the_tool_outputs_and_keeps_the_messages(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 5, llm_summary=False),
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
        assert "Pruned 2 tool outputs of messages 1 to 5 (5 messages)" in observation
        assert "The messages keep their numbers." in observation
        assert re.search(r"About [\d,]+ tokens saved, \d+% of the context\.", observation)

    @pytest.mark.asyncio
    async def test_pruning_a_stretch_without_tool_outputs_changes_nothing(self) -> None:
        provider = _Script(
            replies=[*_first_turn(), _compact_call(5, 5, llm_summary=False), _answer("Done.")]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "nothing")

        events = await _turn(runner, agent, "now tidy up", "nothing")

        assert not [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        assert "contents of a.txt" in _texts(provider.requests[3])
        (end,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        assert "Nothing was pruned in message" in str(end.action.observation)

    @pytest.mark.asyncio
    async def test_a_stretch_over_the_request_is_cut_and_the_model_told(self) -> None:
        # Message 6 is "now tidy up", the latest request; 7 carries the call itself.
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 9),
                _answer(SUMMARIZED),
                _answer("Done."),
            ]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "clamped")

        events = await _turn(runner, agent, "now tidy up", "clamped")

        assert not [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        assert "now tidy up" in _texts(provider.requests[4])
        (end,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_END]
        observation = str(end.action.observation)
        assert "Summarized messages 1 to 5 (5 messages)" in observation
        assert "Not the stretch you named (messages 1 to 9)" in observation
        assert "message 9 is not before this call" in observation
        assert "message 6 (the user's message 'USER INPUT: now tidy up')" in observation
        assert "only the part before it was summarized" in observation

    @pytest.mark.asyncio
    async def test_later_turns_get_the_summary_back(self) -> None:
        provider = _Script(
            replies=[
                *_first_turn(),
                _compact_call(1, 5),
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
                _compact_call(1, 5),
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
                _compact_call(1, 5, focus="keep the file names"),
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
            replies=[*_first_turn(), _compact_call(1, 5), failure, _answer("Fine."), _answer("ok")]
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
        assert "Pruned 2 tool outputs of messages 1 to 5 (5 messages)" in observation
        assert "The messages keep their numbers." in observation
        for after in provider.requests[4:]:
            assert SUMMARY_MARKER not in _texts(after)
            assert "contents of a.txt" not in _texts(after)
            assert "Both files are long lists." in _texts(after)
        info = await runner.conversation_manager.get_conversation("agentic", "u", "failed")
        assert not read_record(info.state, AGENT).summaries

    @pytest.mark.asyncio
    async def test_a_failed_summary_with_nothing_to_prune_records_nothing(self) -> None:
        provider = _Script(
            replies=[*_first_turn(), _compact_call(5, 5), TimeoutError("slow"), _answer("Fine.")]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "nothing to prune")

        events = await _turn(runner, agent, "now tidy up", "nothing to prune")

        (error,) = [e for e in events if e.event_type == ExecutionEventType.TOOL_ERROR]
        message = str(error.error_message or error.action.observation)
        assert "Nothing was compacted: the summary could not be written (TimeoutError)" in message
        assert "no tool output long enough to prune" in message
        assert "contents of a.txt" in _texts(provider.requests[-1])
        info = await runner.conversation_manager.get_conversation(
            "agentic", "u", "nothing to prune"
        )
        record = read_record(info.state, AGENT)
        assert not record.summaries
        assert not record.pruned_event_ids

    @pytest.mark.asyncio
    async def test_two_calls_in_one_response_run_in_order_and_the_second_absorbs_the_first(
        self,
    ) -> None:
        both = _calls(
            _tool_call(
                "k1",
                "compact_context",
                {"first": 1, "last": 5, "reasoning": "r"},
            ),
            _tool_call(
                "k2",
                "compact_context",
                # Counted on the request: the first call's summary is not there yet.
                {"first": 6, "last": 9, "reasoning": "r"},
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
        assert "summary next to it" in str(ends[1].action.observation)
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


# --- the usage line -----------------------------------------------------------


def _plan(
    current: int, threshold: int = 10_000, needed: bool = False, target: int | None = None
) -> CompactionPlan:
    budget = Budget(
        context_window=threshold + 1_000,
        reserve_tokens=1_000,
        current_tokens=current,
        target_tokens=target,
        estimator=HeuristicEstimator(),
    )
    return CompactionPlan(needed=needed, budget=budget)


_OFFERED = [COMPACT_CONTEXT.tool_definition]


class TestTheUsageLine:
    def test_from_the_share_of_the_threshold(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        notice = compactor.request_notice(_plan(8_500), _OFFERED)

        assert notice is not None
        assert "8,500 of 10,000 tokens (85%)" in notice
        assert "compact_context" in notice

    def test_not_below_it(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        assert compactor.request_notice(_plan(7_900), _OFFERED) is None

    def test_the_share_is_configurable(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction(usage_notice_share=0.5))

        assert compactor.request_notice(_plan(5_100), _OFFERED) is not None

    def test_not_when_a_compaction_runs_on_this_request(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        assert compactor.request_notice(_plan(12_000, needed=True), _OFFERED) is None

    def test_not_when_the_tool_is_not_offered(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        assert compactor.request_notice(_plan(9_000), []) is None

    def test_with_a_target_it_counts_against_the_target(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        notice = compactor.request_notice(_plan(4_200, target=5_000), _OFFERED)

        assert notice is not None
        assert "about 4,200 tokens used, 84% of the 5,000 to keep the context under" in notice
        assert "compacted" not in notice
        assert compactor.request_notice(_plan(3_900, target=5_000), _OFFERED) is None

    def test_past_the_target_it_keeps_saying_so(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        notice = compactor.request_notice(_plan(7_000, target=5_000), _OFFERED)

        assert notice is not None
        assert "140% of the 5,000" in notice

    def test_a_target_above_the_threshold_is_the_threshold(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        notice = compactor.request_notice(_plan(8_500, target=50_000), _OFFERED)

        assert notice is not None
        assert "8,500 of 10,000 tokens (85%)" in notice

    def test_it_reads_as_a_suggestion_against_short_stretches(self) -> None:
        compactor = Compactor(strategy=AgenticCompaction())

        for plan in (_plan(8_500), _plan(4_200, target=5_000)):
            notice = compactor.request_notice(plan, _OFFERED)
            assert notice is not None
            assert "Call compact_context" not in notice
            assert "would save few tokens is not worth compacting" in notice

    def test_not_under_another_strategy(self) -> None:
        assert Compactor().request_notice(_plan(9_000), _OFFERED) is None

    def test_it_joins_the_last_user_message(self) -> None:
        messages = [LLMMessage(role="system", content="s"), LLMMessage(role="user", content="q")]
        original = messages[-1]

        out = with_usage_notice(messages, "[usage]")

        assert [m.role for m in out] == ["system", "user"]
        assert out[-1].content == "q\n\n[usage]"
        assert original.content == "q", "the original was changed"

    def test_it_is_a_message_of_its_own_after_tool_results(self) -> None:
        messages = [_call("c1", "s1", "x"), _result("c1", "e1", "out")]

        out = with_usage_notice(messages, "[usage]")

        assert (out[-1].role, out[-1].content) == ("user", "[usage]")

    @pytest.mark.asyncio
    async def test_it_ends_a_request_near_the_threshold_and_is_never_stored(self) -> None:
        provider = _Script(replies=[_answer("one"), _answer("two")])
        provider.context_window = 100_000
        agent = _agent(provider, {"strategy": "agentic", "usage_notice_share": 0.001})
        runner = Runner()

        await _turn(runner, agent, "hello", "notice")
        await _turn(runner, agent, "again", "notice")

        assert "[Context usage" in str(provider.requests[0][-1].content)
        second = provider.requests[1]
        assert sum("[Context usage" in str(m.content) for m in second) == 1
        assert "[Context usage" in str(second[-1].content)


# --- the message numbers -------------------------------------------------------


class TestTheMessageNumbers:
    def test_user_messages_and_tool_results_carry_their_number_and_size(self) -> None:
        estimator = HeuristicEstimator()
        messages = [
            LLMMessage(role="system", content="s"),
            LLMMessage(role="user", content="list a"),
            _call("c1", "s1", "a"),
            _result("c1", "e1", "x" * 3_000),
            _result("c2", "e2", [{"type": "text", "text": "y"}]),  # type: ignore[arg-type]
            LLMMessage(role="assistant", content="done"),
            LLMMessage(role="user", content="next"),
        ]
        sizes = [estimator.estimate_messages([m]) for m in messages]

        out = with_message_numbers(list(messages), estimator)

        assert out[0].content == "s"
        assert out[1].content == f"[message 1 · ~{sizes[1]:,} tokens]\nlist a"
        assert out[2] is messages[2], "the model's own message was changed"
        assert str(out[3].content).startswith(f"[message 3 · ~{sizes[3]:,} tokens]\nxxx")
        assert out[4].content[0] == {"type": "text", "text": f"[message 4 · ~{sizes[4]:,} tokens]"}
        assert out[5] is messages[5]
        assert str(out[6].content).startswith("[message 6 · ")
        assert messages[1].content == "list a", "the original was changed"

    @pytest.mark.asyncio
    async def test_the_numbers_are_the_ones_the_tool_reads_and_never_stored(self) -> None:
        provider = _Script(
            replies=[*_first_turn(), _compact_call(1, 5), _answer(SUMMARIZED), _answer("Done.")]
        )
        runner, agent = Runner(), _agent(provider)
        await _turn(runner, agent, "list a and b", "tagged")

        await _turn(runner, agent, "now tidy up", "tagged")

        request = provider.requests[2]
        assert str(request[1].content).startswith("[message 1 · ")
        assert "USER INPUT: list a and b" in str(request[1].content)
        assert str(request[3].content).startswith("[message 3 · ")
        assert "contents of a.txt" in str(request[3].content)
        assert str(request[6].content).startswith("[message 6 · ")
        assert "now tidy up" in str(request[6].content)
        assert "[message" not in _texts(provider.requests[3]), "the summarizer read the tags"
        after = provider.requests[4]
        assert str(after[1].content).startswith("[message 1 · ")
        assert SUMMARY_MARKER in str(after[1].content)
        assert str(after[2].content).startswith("[message 2 · ")
        assert "now tidy up" in str(after[2].content)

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

        assert all("[message" not in _texts(request) for request in provider.requests)


# --- configuration --------------------------------------------------------------


class TestConfiguration:
    def test_agentic_defaults_to_two_phase_at_the_threshold(self) -> None:
        compactor = build_compactor(CompactionConfig(strategy="agentic"))

        assert isinstance(compactor.strategy, AgenticCompaction)
        assert isinstance(compactor.strategy.fallback, TwoPhaseCompaction)
        assert compactor.strategy_name == "agentic"

    def test_its_fallback_and_share(self) -> None:
        compactor = build_compactor(
            CompactionConfig(strategy="agentic", fallback="prune_only", usage_notice_share=0.6)
        )

        assert isinstance(compactor.strategy, AgenticCompaction)
        assert isinstance(compactor.strategy.fallback, PruneOnlyCompaction)
        assert compactor.strategy.usage_notice_share == 0.6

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

    def test_a_share_out_of_range_is_refused(self) -> None:
        with pytest.raises(ValueError):
            CompactionConfig(strategy="agentic", usage_notice_share=1.5)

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
