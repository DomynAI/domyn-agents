"""The completion gate: a run that cannot end without a submission.

An agent ends its turn when it stops calling tools, and a model that has done
half the work writes a fluent summary and stops. The gate is the answer: on
``post_agent_call``, if no submission exists, it re-enters the loop with the
facts the run can see for itself. The runner bounds how often a hook may do that
(``max_turn_continuations``, 3 by default) and this hook bounds itself again, so
a model that never submits still ends — recorded as unsubmitted, which is a
different outcome from a submission and the only honest one.

What the continuation says is deliberately not advice. It names what is missing
and what an unsubmitted ending leaves behind; it does not tell the model how to
work, which is the model's business.
"""

from typing import Any

from domyn.agents.completion.state import COMPLETION_DIR, CompletionState
from domyn.agents.core import BaseEvent, ExecutionEventType, Part
from domyn.agents.hooks.base import HookPhase, HookResult, HookType, InputFields
from domyn.agents.hooks.function_hook import FunctionHook

GATE_NAME = "completion_gate"
DEFAULT_MAX_NUDGES = 2
"""How many times the gate sends a run back to work before letting it end."""


def unsubmitted_body(findings: list[str], last: bool) -> str:
    """What every continuation says: the facts, the one ending, what is left behind."""
    parts: list[str] = []
    if findings:
        parts.append("The run checked the tree itself and found:")
        parts.extend(f"  - {finding}" for finding in findings)
        parts.append("")
    parts.append(
        "The run ends when submit is accepted and by nothing else. A run that never "
        f"submits is recorded as unsubmitted and leaves the tree as it stands "
        f"({COMPLETION_DIR}/submission.json is not written)."
    )
    if last:
        parts.append("")
        parts.append("This is the last continuation you will get.")
    return "\n".join(parts)


def completion_gate(
    state: CompletionState, *, max_nudges: int = DEFAULT_MAX_NUDGES
) -> FunctionHook:
    """The ``post_agent_call`` updater that refuses an unsubmitted ending."""

    def gate(interaction_history: list[Any], interaction_context: Any) -> HookResult:
        if state.submitted or state.nudges >= max_nudges:
            return HookResult(new_context=interaction_context)
        state.nudges += 1
        return HookResult(
            new_context=interaction_context,
            continue_with=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT,
                author=GATE_NAME,
                content=[
                    Part(
                        text=unsubmitted_body(
                            state.findings(), last=state.nudges >= max_nudges
                        )
                    )
                ],
            ),
        )

    return FunctionHook(
        name=GATE_NAME,
        fun=gate,
        trigger=HookPhase.POST_AGENT_CALL,
        type=HookType.UPDATER,
        input_fields=[InputFields.INTERACTION_HISTORY, InputFields.INTERACTION_CONTEXT],
    )
