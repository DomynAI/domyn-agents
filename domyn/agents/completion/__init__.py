"""A run that ends on a submission instead of on a summary.

An agent's turn ends when it stops calling tools. For a session with a person in
front of it that is right: the person reads the answer and says what is next. For
a run with nobody there — a benchmark, a CI job, ``domyn run-headless`` — it is
the wrong ending, because a model that has done half the work still writes a
fluent summary and stops, and nothing in the loop notices.

This package adds the missing ending:

* :class:`~domyn.agents.completion.state.CompletionState` — the baseline taken
  before the work, the checklist the model keeps, and the submission record.
* :func:`~domyn.agents.completion.submit.submit_tool` — the ``submit`` tool, the
  only ending a gated run has.
* :func:`~domyn.agents.completion.gate.completion_gate` — the ``post_agent_call``
  hook that re-enters the loop, with the facts, while no submission exists.
* :func:`~domyn.agents.completion.guards.loop_guard` and
  :func:`~domyn.agents.completion.guards.tool_leak_guard` — the two failures that
  cost a run for reasons that are not the model's.

Nothing here is a core feature: the gate is a hook because the runner already
lets a ``post_agent_call`` hook re-enter the loop (``HookResult.continue_with``),
and the tool is a function tool because a tool result is how a model is told
something it must act on. A run without these behaves exactly as before.

Mount them together::

    from domyn.agents.completion import CompletionState, completion_gate, submit_tool

    state = CompletionState(workspace)
    agent.tools.append(submit_tool(state))
    agent.post_hooks.append(completion_gate(state))
"""

from domyn.agents.completion.gate import DEFAULT_MAX_NUDGES, GATE_NAME, completion_gate
from domyn.agents.completion.guards import (
    LOOP_GUARD_NAME,
    TOOL_LEAK_GUARD_NAME,
    loop_guard,
    tool_leak_guard,
)
from domyn.agents.completion.state import (
    CHECKLIST_NAME,
    COMPLETION_DIR,
    SUBMISSION_NAME,
    CompletionState,
    Submission,
    SubmissionRefusedError,
    read_submission,
)
from domyn.agents.completion.submit import submit_tool
from domyn.agents.completion.verify import (
    Command,
    Outcome,
    Plan,
    Verification,
    Verifier,
    discover,
)

__all__ = [
    "CHECKLIST_NAME",
    "COMPLETION_DIR",
    "DEFAULT_MAX_NUDGES",
    "GATE_NAME",
    "LOOP_GUARD_NAME",
    "SUBMISSION_NAME",
    "TOOL_LEAK_GUARD_NAME",
    "Command",
    "CompletionState",
    "Outcome",
    "Plan",
    "Submission",
    "SubmissionRefusedError",
    "Verification",
    "Verifier",
    "completion_gate",
    "discover",
    "loop_guard",
    "read_submission",
    "submit_tool",
    "tool_leak_guard",
]
