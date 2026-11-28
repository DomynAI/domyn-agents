"""The ``submit`` tool: the only way a gated run can end.

A run with a completion gate has exactly one ending, and it is this tool: the
gate keeps re-entering the loop while no submission exists, so a model that
stops talking is told what the run can see and sent back to work. Everything the
tool checks is something the run could have checked itself — the tree, the
checklist, the evidence — so a refusal is never a surprise, only a fact the
model had not looked at.

The tool answers in plain words rather than raising: a refused submission is a
tool result the model reads and acts on, not an error that ends the turn.
"""

from typing import Any

from domyn.agents.completion.state import COMPLETION_DIR, CompletionState, SubmissionRefusedError
from domyn.agents.completion.verify import Verifier


def submit_tool(state: CompletionState, verifier: Verifier | None = None) -> Any:
    """The ``submit`` tool, bound to one run's :class:`CompletionState`.

    With a *verifier*, the project's own build and tests run before the submission
    is recorded: a submission the project disagrees with is refused, and the tail of
    what the check printed is what the model is told.
    """

    def submit(reason: str, evidence: str, checklist_satisfied: bool = True) -> str:
        """Hand in the work. This is how the run ends.

        Call it once the work is done and checked. It is refused, and the run
        continues, when the tree is unchanged since the run started, when the
        checklist at .domyn/completion/checklist.md is missing or empty, or when
        the reason or the evidence is empty.

        Args:
            reason: What was done, in one line.
            evidence: The command you ran and what it printed — the check that
                tells you the work is right.
            checklist_satisfied: False only when you know an item is unmet; the
                submission is then recorded as incomplete rather than refused.
        """
        if verifier is not None:
            verification = verifier.verify()
            if not verification.ok:
                return f"Refused: independent verification: {verification.message()}. The run has not ended."
        try:
            submission = state.submit(reason, evidence, checklist_satisfied)
        except SubmissionRefusedError as exc:
            return f"Refused: {exc}. The run has not ended."
        changed = ", ".join(submission.changed[:5]) or "no files"
        more = "" if len(submission.changed) <= 5 else f" and {len(submission.changed) - 5} more"
        return (
            f"Accepted: {len(submission.changed)} file(s) changed ({changed}{more}); "
            f"recorded in {COMPLETION_DIR}/submission.json. The run can end."
        )

    from domyn.agents.tools.function_tool import FunctionTool

    return FunctionTool(func=submit)
