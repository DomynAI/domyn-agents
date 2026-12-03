"""`BaseEvent.parent_event_id`: the stream of a turn rebuilds into a tree.

An end points to its start, what a model response produced points to that
response's `LLM_END`, an `LLM_START` to the agent's own start and a sub-agent's
start to the call that started it. These tests read the tree back from the events
alone, as a consumer does, and pin it for the shapes that made a flat list
ambiguous: sub-agents running at once, a question to the user in the middle (after
a restart too), a hand-off with no batch, two copies of one agent, sub-agents of
sub-agents, and several turns in one conversation.
"""

# No `from __future__ import annotations`: builds real agents and tools.
import asyncio
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from domyn.agents.agents import Agent
from domyn.agents.conversation_manager import ConversationInfo, SqliteConversationManager
from domyn.agents.core import BaseEvent, ExecutionEventType, ToolAction
from domyn.agents.runner import Runner, RunnerState
from domyn.agents.runner.lineage import EventLineage
from tests.runner.test_parallel_handoffs import (
    APP,
    PLANNERS,
    USER,
    _approve,
    _ask,
    _planner,
    _run,
    _Script,
    _sub,
    _team,
)
from tests.trace_check import problems

T = ExecutionEventType


def _label(event: BaseEvent) -> str:
    return f"{event.event_type.name} {event.author}"


def outline(events: list[BaseEvent]) -> str:
    """The tree as indented lines, siblings in the order they happened, except that
    siblings of different authors are put in a fixed order: two sub-agents running
    at once interleave differently from run to run."""
    by_parent: dict[str | None, list[BaseEvent]] = defaultdict(list)
    for event in events:
        by_parent[event.parent_event_id].append(event)
    lines: list[str] = []

    def walk(event: BaseEvent, depth: int) -> None:
        lines.append("  " * depth + _label(event))
        for child in sorted(by_parent.get(event.event_id, []), key=lambda c: c.author):
            walk(child, depth + 1)

    for root in by_parent.get(None, []):
        walk(root, 0)
    return "\n".join(lines)


def check_the_rules(
    events: list[BaseEvent], roots: int = 1, root_author: str = "MainAgent"
) -> None:
    """The rules every trace obeys (`tests/trace_check.py`), and one tree per turn."""
    assert not problems(events)
    orphans = [e for e in events if e.parent_event_id is None]
    assert [_label(e) for e in orphans] == [f"AGENT_START {root_author}"] * roots
    assert len({e.event_id for e in events}) == len(events)


async def _turn_with_a_question(
    planner: str, parallel: bool, answer: BaseEvent | None = None
) -> list[BaseEvent]:
    """MainAgent calls Alpha and Beta; Alpha asks to write a file, and is answered."""
    root, _, _ = _team(planner, parallel=parallel, delays=(0.0, 0.0), writes=(True, False))
    runner = Runner()
    conversation = f"c_lineage_{planner}_{parallel}"
    first = await _run(runner, root, conversation)
    return first + await _run(runner, root, conversation, answer or _approve())


QUESTION_TREE = """\
AGENT_START MainAgent
  LLM_START MainAgent
    LLM_END MainAgent
      AGENT_CALL MainAgent
        AGENT_START Alpha
          LLM_START Alpha
            LLM_END Alpha
              TOOL_START Alpha
                TOOL_NEEDS_FEEDBACK Alpha
                TOOL_END Alpha
          LLM_START Alpha
            LLM_END Alpha
          AGENT_END Alpha
      AGENT_CALL MainAgent
        AGENT_START Beta
          LLM_START Beta
            LLM_END Beta
          AGENT_END Beta
  LLM_START MainAgent
    LLM_END MainAgent
      RESPONSE MainAgent
  AGENT_END MainAgent"""


class TestTheTreeOfATurn:
    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.parametrize("parallel", [True, False])
    @pytest.mark.asyncio
    async def test_sub_agents_and_a_question_in_the_middle(
        self, planner: str, parallel: bool
    ) -> None:
        # At once or one after the other, the tree is the same: it says who called
        # whom, not when. The answer to the question belongs to the call it answers
        # although it comes in a run of its own.
        events = await _turn_with_a_question(planner, parallel)

        check_the_rules(events)
        assert outline(events) == QUESTION_TREE

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_a_refused_call_still_ends_the_call_it_refuses(self, planner: str) -> None:
        events = await _turn_with_a_question(planner, parallel=True, answer=_approve(False))

        check_the_rules(events)
        refused = next(e for e in events if e.event_type == T.TOOL_END)
        start = next(e for e in events if e.event_id == refused.parent_event_id)
        assert start.event_type == T.TOOL_START and start.author == "Alpha"

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_a_hand_off_with_no_batch_points_to_its_call(self, planner: str) -> None:
        # One sub-agent asked for on its own: its start does not carry the call's id
        # (only a batch does), so the call is the only link between the two.
        root, main, _ = _team(planner, delays=(0.0, 0.0))
        main.replies = [[("Alpha", '{"task": "a"}')], "Done."]

        events = await _run(Runner(), root, f"c_lineage_single_{planner}")

        check_the_rules(events)
        start = next(e for e in events if e.event_type == T.AGENT_START and e.author == "Alpha")
        call = next(e for e in events if e.event_type == T.AGENT_CALL)
        assert "tool_batch" not in call.metadata
        assert start.parent_event_id == call.event_id

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_two_copies_of_one_agent_stay_apart(self, planner: str) -> None:
        root, main, _ = _team(planner, delays=(0.0, 0.0))
        main.replies = [[("Alpha", '{"task": "a"}'), ("Alpha", '{"task": "b"}')], "Done."]

        events = await _run(Runner(), root, f"c_lineage_copies_{planner}")

        check_the_rules(events)
        starts = [e for e in events if e.event_type == T.AGENT_START and e.author == "Alpha"]
        calls = [e for e in events if e.event_type == T.AGENT_CALL]
        assert len(starts) == len(calls) == 2
        # Each copy under its own call, and its work under it, never under the other's.
        assert {s.parent_event_id for s in starts} == {c.event_id for c in calls}
        for start in starts:
            work = [
                e for e in events if e.interaction_id == start.interaction_id and e is not start
            ]
            assert work and all(e.event_type != T.AGENT_START for e in work)

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_sub_agents_of_sub_agents(self, planner: str) -> None:
        log: list[str] = []
        inner = [_sub("Y", planner, log, writes=True)[0], _sub("Z", planner, log)[0]]
        x = Agent(
            name="X",
            description="splits its work",
            instruction="delegate",
            llm_provider=_Script(
                label="X",
                log=log,
                replies=[[("Y", '{"task": "y"}'), ("Z", '{"task": "z"}')], "X done"],
            ),
            planner=_planner(planner, parallel_handoffs=True),
            sub_agents=inner,
        )
        root = Agent(
            name="MainAgent",
            description="the agent",
            instruction="delegate",
            llm_provider=_Script(
                label="main",
                log=log,
                replies=[[("X", '{"task": "x"}'), ("Beta", '{"task": "b"}')], "Done."],
            ),
            planner=_planner(planner, parallel_handoffs=True),
            sub_agents=[x, _sub("Beta", planner, log)[0]],
        )
        runner = Runner()
        conversation = f"c_lineage_nested_{planner}"

        events = await _run(runner, root, conversation)
        events += await _run(runner, root, conversation, _approve())

        check_the_rules(events)
        # Y and Z hang from X's calls, X from the caller's: three levels of agents.
        y = next(e for e in events if e.event_type == T.AGENT_START and e.author == "Y")
        call = next(e for e in events if e.event_id == y.parent_event_id)
        assert (call.event_type, call.author) == (T.AGENT_CALL, "X")
        x_start = next(e for e in events if e.event_type == T.AGENT_START and e.author == "X")
        assert call.interaction_id == x_start.interaction_id
        assert "AGENT_START Y" in outline(events)


class TestSeveralTurnsAndRestarts:
    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_each_turn_is_a_tree_of_its_own(self, planner: str) -> None:
        root, main, _ = _team(planner, delays=(0.0, 0.0))
        main.replies = [[("Alpha", '{"task": "a"}')], "Done.", "Again."]
        runner = Runner()
        conversation = f"c_lineage_turns_{planner}"

        first = await _run(runner, root, conversation)
        second = await _run(runner, root, conversation, _ask("again"))

        check_the_rules(first + second, roots=2)
        assert {e.turn_id for e in first}.isdisjoint({e.turn_id for e in second})
        # The second turn does not hang from the first: nothing of it points back.
        before = {e.event_id for e in first}
        assert all(e.parent_event_id not in before for e in second)

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_the_answer_after_a_restart_joins_the_same_tree(
        self, planner: str, tmp_path: Path
    ) -> None:
        # A new process knows the call it answers only from what was stored.
        path = str(tmp_path / "conversations.db")
        root, _, _ = _team(planner, delays=(0.0, 0.0), writes=(True, False))
        conversation = f"c_lineage_restart_{planner}"
        first = await _run(
            Runner(conversation_manager=SqliteConversationManager(path)), root, conversation
        )

        second = await _run(
            Runner(conversation_manager=SqliteConversationManager(path)),
            root,
            conversation,
            _approve(),
        )

        check_the_rules(first + second)
        assert outline(first + second) == QUESTION_TREE

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_what_is_stored_keeps_the_tree(self, planner: str, tmp_path: Path) -> None:
        manager = SqliteConversationManager(str(tmp_path / "conversations.db"))
        root, _, _ = _team(planner, delays=(0.0, 0.0))
        conversation = f"c_lineage_stored_{planner}"
        streamed = await _run(Runner(conversation_manager=manager), root, conversation)

        info = await manager.get_conversation(APP, USER, conversation)

        assert info is not None
        stored = {e.event_id: e.parent_event_id for e in info.events_history}
        for event in streamed:
            assert stored[event.event_id] == event.parent_event_id
        # The user's own message is in the history and is not part of the agents' tree.
        inputs = [e for e in info.events_history if e.event_type == T.USER_INPUT]
        assert inputs and all(e.parent_event_id is None for e in inputs)


class TestConversationsDoNotMix:
    """One `Runner` serves many conversations at once, and a provider hands out the
    same call ids to all of them (`call_0`). The index lives on the state of one run,
    which holds one conversation's history, so nothing is shared."""

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_runs_at_the_same_time_keep_their_own_trees(self, planner: str) -> None:
        runner = Runner()
        # Same shape, same call ids ("main_1_0"...), same agent names in all of them.
        runs = [
            ("app_a", "user_1", "conv_same"),
            ("app_a", "user_2", "conv_same"),  # same conversation id, another user
            ("app_b", "user_1", "conv_same"),  # same conversation id, another app
            ("app_a", "user_1", "conv_other"),
        ]

        async def one(app: str, user: str, conversation: str) -> list[BaseEvent]:
            root, _, _ = _team(planner, delays=(0.01, 0.01))
            return [
                e
                async for e in runner.run(
                    application_name=app,
                    user_id=user,
                    conversation_id=conversation,
                    root=root,
                    user_input=_ask(),
                )
            ]

        results = await asyncio.gather(*(one(*r) for r in runs))

        ids = [{e.event_id for e in events} for events in results]
        for events, own in zip(results, ids, strict=True):
            check_the_rules(events)
            assert outline(events).count("AGENT_START MainAgent") == 1
            # Every parent is an event of the same run: none points into another's.
            assert {e.parent_event_id for e in events if e.parent_event_id} <= own
        for i, mine in enumerate(ids):
            assert all(mine.isdisjoint(other) for j, other in enumerate(ids) if j != i)


def _stored_before_the_field(path: str) -> None:
    """Rewrite every stored event as the code before `parent_event_id` wrote it: with
    no such key at all. Events are kept as JSON text in one column, so this is the
    whole difference between a conversation stored then and one stored now."""
    db = sqlite3.connect(path)
    for conversation_id, history in db.execute(
        "SELECT conversation_id, events_history FROM conversation"
    ).fetchall():
        events = [json.loads(e) for e in json.loads(history)]
        for event in events:
            event.pop("parent_event_id")
        db.execute(
            "UPDATE conversation SET events_history = ? WHERE conversation_id = ?",
            (json.dumps([json.dumps(e) for e in events]), conversation_id),
        )
    db.commit()
    db.close()


class TestConversationsStoredBeforeTheField:
    """What happens to a conversation (the CLI's `conversations.db`) that was stored
    by a version that did not know `parent_event_id`."""

    def test_an_event_without_the_key_reads_as_having_no_parent(self) -> None:
        legacy = BaseEvent(event_type=T.AGENT_START, author="A").model_dump(mode="json")
        legacy.pop("parent_event_id")

        event = BaseEvent.model_validate_json(json.dumps(legacy))

        assert event.parent_event_id is None

    def test_an_event_with_a_key_nobody_knows_yet_is_still_read(self) -> None:
        # The other direction, for whoever reads what a later version wrote.
        data = BaseEvent(event_type=T.AGENT_START, author="A").model_dump(mode="json")
        data["a_field_from_the_future"] = {"x": 1}

        assert BaseEvent.model_validate_json(json.dumps(data)).author == "A"

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_a_conversation_stored_before_resumes_and_joins_its_tree(
        self, planner: str, tmp_path: Path
    ) -> None:
        path = str(tmp_path / "conversations.db")
        root, _, _ = _team(planner, delays=(0.0, 0.0), writes=(True, False))
        conversation = f"c_lineage_legacy_{planner}"
        await _run(Runner(conversation_manager=SqliteConversationManager(path)), root, conversation)
        _stored_before_the_field(path)
        legacy = (
            await SqliteConversationManager(path).get_conversation(APP, USER, conversation)
        ).events_history  # type: ignore[union-attr]
        assert legacy and all(e.parent_event_id is None for e in legacy)

        # The answer to the question it was left on, by the version that knows the field.
        resumed = await _run(
            Runner(conversation_manager=SqliteConversationManager(path)),
            root,
            conversation,
            _approve(),
        )

        by_id = {e.event_id: e for e in legacy}
        refused = next(e for e in resumed if e.event_type == T.TOOL_END)
        # What it answers is in the old history, and is found there although nothing
        # in it ever carried a parent...
        assert by_id[refused.parent_event_id].event_type == T.TOOL_START  # type: ignore[index]
        resumed_start = next(e for e in resumed if e.event_type == T.LLM_START)
        assert by_id[resumed_start.parent_event_id].event_type == T.AGENT_START  # type: ignore[index]
        # ...and the old events stay as they were: the new ones hang from them.
        info = await SqliteConversationManager(path).get_conversation(APP, USER, conversation)
        assert info is not None
        stored = {e.event_id: e for e in info.events_history}
        assert all(stored[e.event_id].parent_event_id is None for e in legacy)
        assert all(stored[e.event_id].parent_event_id == e.parent_event_id for e in resumed)

    @pytest.mark.parametrize("planner", PLANNERS)
    @pytest.mark.asyncio
    async def test_a_turn_after_an_old_one_starts_a_tree_of_its_own(
        self, planner: str, tmp_path: Path
    ) -> None:
        path = str(tmp_path / "conversations.db")
        root, main, _ = _team(planner, delays=(0.0, 0.0))
        main.replies = [[("Alpha", '{"task": "a"}')], "Done.", "Again."]
        conversation = f"c_lineage_legacy_turns_{planner}"
        old = await _run(
            Runner(conversation_manager=SqliteConversationManager(path)), root, conversation
        )
        _stored_before_the_field(path)

        new = await _run(
            Runner(conversation_manager=SqliteConversationManager(path)),
            root,
            conversation,
            _ask("again"),
        )

        check_the_rules(new)
        # Nothing of the new turn points into the old one, whose events have no tree.
        assert {e.event_id for e in old}.isdisjoint({e.parent_event_id for e in new})


def _state(root: Agent) -> RunnerState:
    return RunnerState(
        application_name=APP,
        user_id=USER,
        conversation_id="c_state",
        conversation_info=ConversationInfo(
            application_name=APP, user_id=USER, conversation_id="c_state"
        ),
        current_agent=root,
        available_agents=[root],
        entrypoint_agent=root,
        interaction_id="i_root",
        turn_id="t_1",
    )


class TestTheRunnerKeepsWhatItIsGiven:
    def test_a_parent_set_by_the_producer_is_kept(self) -> None:
        # A relayed event arrives with the parent its producer gave it.
        root, _, _ = _team("tool_use", delays=(0.0, 0.0))
        state = _state(root)
        runner = Runner()
        start = runner._ensure_event_identifiers(
            state, BaseEvent(event_type=T.AGENT_START, author="MainAgent")
        )

        relayed = BaseEvent(
            event_type=T.LLM_START, author="MainAgent", parent_event_id="event_remote"
        )
        kept = runner._ensure_event_identifiers(state, relayed)
        plain = runner._ensure_event_identifiers(
            state, BaseEvent(event_type=T.LLM_START, author="MainAgent")
        )

        assert kept.parent_event_id == "event_remote"
        assert plain.parent_event_id == start.event_id

    def test_passing_an_event_twice_changes_nothing(self) -> None:
        # Every event goes through this twice, when it is yielded and when it is stored.
        root, _, _ = _team("tool_use", delays=(0.0, 0.0))
        state = _state(root)
        runner = Runner()
        runner._ensure_event_identifiers(
            state, BaseEvent(event_type=T.AGENT_START, author="MainAgent")
        )
        llm = runner._ensure_event_identifiers(
            state, BaseEvent(event_type=T.LLM_START, author="MainAgent")
        )

        again = runner._ensure_event_identifiers(state, llm)

        assert again.parent_event_id == llm.parent_event_id


def _event(kind: ExecutionEventType, run: str | None = "i1", call: str | None = None) -> BaseEvent:
    action = ToolAction(name="t", parameters={}, call_id=call) if call else None
    return BaseEvent(event_type=kind, author="A", interaction_id=run, action=action)


def _history() -> list[BaseEvent]:
    """An agent run `i1` that answered twice, and another, `i2`, reusing a call id."""
    return [
        _event(T.AGENT_START),  # 0
        _event(T.LLM_START),  # 1
        _event(T.LLM_END),  # 2
        _event(T.TOOL_START, call="call_0"),  # 3
        _event(T.TOOL_START, call="call_1"),  # 4
        _event(T.LLM_START),  # 5
        _event(T.LLM_END),  # 6
        _event(T.AGENT_START, run="i2"),  # 7
        _event(T.TOOL_START, run="i2", call="call_0"),  # 8
    ]


class TestEventLineage:
    """The rule on its own, on events built by hand: to it, what any planner or
    adapter emits is only a sequence of events."""

    @pytest.mark.parametrize(
        ("probe", "parent"),
        [
            # An end, from the latest start of its run.
            (_event(T.LLM_END), 5),
            (_event(T.RESPONSE_TOKEN), 5),
            # What a response produced, from the latest response.
            (_event(T.TOOL_START, call="call_2"), 6),
            (_event(T.AGENT_CALL, call="call_2"), 6),
            (_event(T.RESPONSE), 6),
            # A result, from its own call, whichever came last.
            (_event(T.TOOL_END, call="call_0"), 3),
            (_event(T.TOOL_ERROR, call="call_1"), 4),
            (_event(T.TOOL_NEEDS_FEEDBACK, call="call_0"), 3),
            (_event(T.TOOL_UPDATE, call="call_1"), 4),
            # The same call id in another run is another call.
            (_event(T.TOOL_END, run="i2", call="call_0"), 8),
            # Anything else, and what has nothing closer, from the agent's start.
            (_event(T.LLM_START), 0),
            (_event(T.AGENT_END), 0),
            (_event(T.ERROR_OCCURRED), 0),
            (_event(T.TOOL_END, call="never_made"), 0),
            (_event(T.LLM_END, run="i2"), 7),
            # Sent in, a start, or of a run that never started: none.
            (_event(T.USER_INPUT), None),
            (_event(T.TOOL_FEEDBACK), None),
            (_event(T.AGENT_START), None),
            (_event(T.LLM_START, run="i3"), None),
            (_event(T.LLM_START, run=None), None),
        ],
    )
    def test_the_parent_of_each_kind(self, probe: BaseEvent, parent: int | None) -> None:
        history = _history()
        lineage = EventLineage()

        lineage.load(history)

        expected = None if parent is None else history[parent].event_id
        assert lineage.parent_of(probe) == expected
        assert lineage.loaded
