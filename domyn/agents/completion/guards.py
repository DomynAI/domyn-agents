"""Two guards for the failures that cost a run for reasons that are not the model's.

Neither is about capability. A run that repeats the same call has stopped making
progress and will spend the rest of its budget doing it; a run whose tool call
arrived as plain text never ran the call at all, and the model believes it did.
Both are cheap to detect and both are invisible in a final score, which is why
they are here rather than in a benchmark harness.
"""

import re
from collections.abc import Iterable
from typing import Any

from domyn.agents.core import BaseEvent, ExecutionEventType, Part
from domyn.agents.hooks.base import HookPhase, HookResult, HookType, InputFields
from domyn.agents.hooks.function_hook import FunctionHook

LOOP_GUARD_NAME = "loop_guard"
REPEAT_CAP = 3
"""How many identical calls in a row before the run is stopped."""
CYCLE_PERIOD = 4
"""The longest cycle of distinct calls the guard looks for."""
CYCLE_MIN_OCCURRENCES = 2

TOOL_LEAK_GUARD_NAME = "tool_leak_guard"
TOOL_LEAK_MAX_CORRECTIONS = 2

_LEAK_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"<\|?\s*DSML\s*\|?>",  # DeepSeek's own tool-call markup
        "\uff5cDSML\uff5c",  # the same, with the full-width bars DeepSeek writes
        r"<\|?python_tag\|?>",
        r"<function_calls>",
        r"<antml:invoke",
        r"<\|?tool_call\|?>",
    )
)


def _signature(event: BaseEvent) -> tuple[str, str] | None:
    """``(tool, arguments)`` for a tool call, or None for anything else."""
    if event.event_type != ExecutionEventType.TOOL_START or event.action is None:
        return None
    name = getattr(event.action, "name", None)
    if not name:
        return None
    params = getattr(event.action, "parameters", None) or {}
    try:
        key = repr(sorted(params.items()))
    except Exception:  # a value that cannot be sorted or printed is still a call
        key = repr(params)
    return str(name), key


def _repeats(signatures: Iterable[tuple[str, str]], repeat_cap: int = REPEAT_CAP) -> str | None:
    """The repeated call, when the tail of *signatures* repeats or cycles."""
    calls = list(signatures)
    if len(calls) < repeat_cap:
        return None
    last = calls[-1]
    if all(call == last for call in calls[-repeat_cap:]):
        return f"{last[0]} was called {repeat_cap} times in a row with the same arguments"
    for period in range(2, min(CYCLE_PERIOD, len(calls) // CYCLE_MIN_OCCURRENCES) + 1):
        window = calls[-period * CYCLE_MIN_OCCURRENCES :]
        head, tail = window[:period], window[period:]
        if head == tail:
            names = ", ".join(sorted({call[0] for call in head}))
            return (
                f"the same {period} call(s) repeated {CYCLE_MIN_OCCURRENCES} times "
                f"without progress ({names})"
            )
    return None


def loop_guard(*, repeat_cap: int = REPEAT_CAP) -> FunctionHook:
    """Stop a run that repeats the same calls without making progress."""

    def guard(current_event: Any, interaction_context: Any) -> HookResult:
        if not isinstance(current_event, BaseEvent):
            return HookResult()
        signature = _signature(current_event)
        if signature is None:
            return HookResult()
        history = getattr(interaction_context, "interaction_history", None) or []
        signatures = [sig for sig in (_signature(event) for event in history) if sig]
        reason = _repeats(signatures, repeat_cap)
        if reason is None:
            return HookResult()
        return HookResult(
            break_execution=True,
            emitted_content=[
                Part(text=f"Stopped: {reason}. Change the approach or stop trying this one.")
            ],
        )

    return FunctionHook(
        name=LOOP_GUARD_NAME,
        fun=guard,
        trigger=HookPhase.ON_AGENT_EVENT,
        type=HookType.LISTENER,
        input_fields=[InputFields.CURRENT_EVENT, InputFields.INTERACTION_CONTEXT],
    )


def _leaked_markup(text: str) -> str | None:
    """The markup found in *text*, when a tool call arrived as prose."""
    for pattern in _LEAK_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def tool_leak_guard(*, max_corrections: int = TOOL_LEAK_MAX_CORRECTIONS) -> FunctionHook:
    """Ask again when a tool call arrived as text instead of running.

    Some providers write their tool-call markup into the answer's text on a
    malformed turn. The call never ran, and the model has no way to notice: from
    its side it asked. Two corrections, then the run is left alone — a loop of
    corrections costs more than the turn it saves.
    """
    corrections = {"count": 0}

    def guard(interaction_history: list[Any], interaction_context: Any) -> HookResult:
        if corrections["count"] >= max_corrections:
            return HookResult(new_context=interaction_context)
        last = getattr(interaction_context, "last_event", None)
        text = ""
        if isinstance(last, BaseEvent):
            text = " ".join(str(getattr(part, "text", "") or "") for part in last.content)
        markup = _leaked_markup(text)
        if markup is None:
            return HookResult(new_context=interaction_context)
        corrections["count"] += 1
        return HookResult(
            new_context=interaction_context,
            continue_with=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT,
                author=TOOL_LEAK_GUARD_NAME,
                content=[
                    Part(
                        text=(
                            f"Your last response contained tool-call markup as plain text "
                            f"({markup}), so no tool ran. Make the intended call as a real "
                            f"tool call; this correction is offered at most "
                            f"{max_corrections} times."
                        )
                    )
                ],
            ),
        )

    return FunctionHook(
        name=TOOL_LEAK_GUARD_NAME,
        fun=guard,
        trigger=HookPhase.POST_AGENT_CALL,
        type=HookType.UPDATER,
        input_fields=[InputFields.INTERACTION_HISTORY, InputFields.INTERACTION_CONTEXT],
    )
