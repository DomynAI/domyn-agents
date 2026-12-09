"""When a turn started, as `InteractionContext.turn_started_at` reads it."""

from datetime import UTC, datetime, timedelta

from domyn.agents.core import BaseEvent, ExecutionEventType
from domyn.agents.core.context import InteractionContext

_T0 = datetime(2026, 1, 1, 12, 0, 0)


def _event(minutes: int, turn_id: str | None) -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.USER_INPUT,
        author="user",
        timestamp=_T0 + timedelta(minutes=minutes),
        turn_id=turn_id,
    )


def _context(
    agent_input: BaseEvent, *, turn_id: str | None, history: list[BaseEvent]
) -> InteractionContext:
    return InteractionContext(
        conversation_id="c",
        user_id="u",
        turn_id=turn_id,
        agent_input=agent_input,
        conversation_history=history,
    )


class TestTheTurnStart:
    def test_the_earliest_event_of_the_turn(self) -> None:
        context = _context(
            _event(10, "t2"),
            turn_id="t2",
            history=[_event(0, "t1"), _event(5, "t2"), _event(7, "t2")],
        )

        assert context.turn_started_at == _T0 + timedelta(minutes=5)

    def test_events_of_earlier_turns_do_not_count(self) -> None:
        context = _context(_event(10, "t2"), turn_id="t2", history=[_event(0, "t1")])

        assert context.turn_started_at == _T0 + timedelta(minutes=10)

    def test_without_a_turn_id_its_own_input(self) -> None:
        context = _context(_event(10, None), turn_id=None, history=[_event(0, None)])

        assert context.turn_started_at == _T0 + timedelta(minutes=10)

    def test_a_timestamp_that_cannot_be_compared_is_skipped(self) -> None:
        aware = _event(0, "t2")
        aware.timestamp = aware.timestamp.replace(tzinfo=UTC)
        context = _context(_event(10, "t2"), turn_id="t2", history=[aware, _event(5, "t2")])

        assert context.turn_started_at == _T0 + timedelta(minutes=5)
