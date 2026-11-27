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

Nothing here is a core feature: the tool is a function tool because a tool result
is how a model is told something it must act on, and the record is a file because
a run's paperwork should outlive the process. A run without these behaves
exactly as before.

Mount them together::

    from domyn.agents.completion import CompletionState, submit_tool

    state = CompletionState(workspace)
    agent.tools.append(submit_tool(state))
"""

from domyn.agents.completion.state import (
    CHECKLIST_NAME,
    COMPLETION_DIR,
    SUBMISSION_NAME,
    CompletionState,
    Submission,
    SubmissionRefused,
    read_submission,
)
from domyn.agents.completion.submit import submit_tool

__all__ = [
    "CHECKLIST_NAME",
    "COMPLETION_DIR",
    "SUBMISSION_NAME",
    "CompletionState",
    "Submission",
    "SubmissionRefused",
    "read_submission",
    "submit_tool",
]
