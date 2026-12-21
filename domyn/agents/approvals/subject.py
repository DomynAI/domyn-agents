"""Turning a call into the thing that gets approved.

A tool declares which of its arguments carry the risk, through
``FunctionTool.approval_subject``:

* ``["command"]`` — build the subject from that argument
* ``lambda **kw: ...`` — full control, for tools whose risk is a derived value
  (the *host* of a URL rather than the URL, the *parent directory* of a path)
* unset — fall back to every argument

The fallback is safe and nearly useless: a subject containing every argument
almost never matches a second time, so the user is asked every time. That is the
right default. A tool that wants standing approvals has to say what it is
willing to be approved *for*, and having to say it out loud is a feature.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from domyn.agents.core import METADATA_INITIAL_PARAMETERS, ExecutionEventType
from domyn.agents.logger import get_logger

if TYPE_CHECKING:
    from domyn.agents.approvals.models import ApprovalRequest
    from domyn.agents.core import BaseEvent

# Parameters the planner adds to a tool's schema for its own purposes, which are
# no part of what the user is approving. They must never reach a subject, for two
# independent reasons:
#
# * The value differs on every call — ``reasoning`` is the model's thought about
#   this invocation — so a subject containing one can never match twice, and a
#   remembered approval would be dead on arrival.
# * The gate and the approval see different parameter sets. The gate builds its
#   subject from the raw action, while ``_build_tool_needs_feedback`` strips
#   these before showing the call to the user, so the approved subject comes back
#   without them. Filtering in both directions is what makes the two agree.
#
# Kept separate from ``FUNCTION_RESERVED_PARAMS`` (``run_config``, ``state``, …):
# those are injected by the runtime at call time and never appear in an action's
# parameters at all, whereas these are declared in the schema the model answers.
INJECTED_PARAMS: frozenset[str] = frozenset({"reasoning"})


def visible_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """The parameters a subject may be built from: the call minus planner noise."""
    return {key: value for key, value in parameters.items() if key not in INJECTED_PARAMS}


def user_edit_note(tool_result_event: BaseEvent, has_result: bool) -> str:
    """The note for the model before the result of a call the user edited before approving
    it (*has_result* false: the note alone, saying the call gave nothing); empty for any
    other event.

    Added where the result is rendered for a model, never to the stored result: the
    note is an instruction to the model, and the stored result is what users see.
    """
    initial_parameters = tool_result_event.metadata.get(METADATA_INITIAL_PARAMETERS)
    final_action: Any = tool_result_event.action  # mypy reads `BaseEvent.action` as `None`
    if initial_parameters is None or final_action is None:
        return ""

    final_parameters = visible_parameters(final_action.parameters or {})
    initial_parameters = visible_parameters(initial_parameters)
    edits = [
        f"{key} to {json.dumps(_shortened(value), ensure_ascii=False, default=str)}"
        for key, value in final_parameters.items()
        if initial_parameters.get(key) != value
    ]
    edits += [f"no {key}" for key in initial_parameters if key not in final_parameters]
    arguments = {key: _shortened(value) for key, value in final_parameters.items()}
    final_call = f"{final_action.name}({json.dumps(arguments, ensure_ascii=False, default=str)})"
    failed = tool_result_event.event_type == ExecutionEventType.TOOL_ERROR
    if has_result:
        outcome = f", and the {'error' if failed else 'result'} below is for them."
    else:
        outcome = ", and failed with no error message." if failed else ", and returned nothing."
    # Before the result, saying the edit is the request now: after it, or without that, models
    # read the edit as a mistake and made the call again with the values of the user's message.
    note = (
        f"Note: the user edited this call before approving it, setting {' and '.join(edits)}, so "
        f"it ran as {final_call}, with the user's arguments, not yours{outcome} By editing it the "
        "user changed their request: where the edit differs from their earlier message or your "
        "task, the edit is what they want now, not a mistake, so do not go back to the values "
        "they replaced."
    )
    if failed:
        # Told to retry with the user's arguments, models fell back to their own instead.
        note += (
            " Do not call the tool again with the values they replaced, not even to work around "
            "this error: tell the user the call with their values failed and ask what to do."
        )
    else:
        note += (
            " The call is done: do not make it again. Use the user's arguments from now on, in "
            "related calls too."
        )
    return note


def _shortened(value: Any) -> Any:
    """*value*, or its start and end when long: the whole of it is in the call the model sees."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= 2_000:
        return value
    return f"{text[:1_000]}…[{len(text) - 2_000} characters not shown]…{text[-1_000:]}"


def with_user_edit_note(tool_result: Any, tool_result_event: BaseEvent) -> Any:
    """*tool_result*, after ``user_edit_note`` when *tool_result_event* is the result of a
    call the user edited before approving it; unchanged for any other event.

    *tool_result* is passed apart because it is not always the event's observation: the
    delegate relay passes the error message of a failed call. A missing or empty one gets
    the note alone.
    """
    text = (
        json.dumps(tool_result, ensure_ascii=False, default=str)
        if isinstance(tool_result, dict | list)
        else tool_result
    )
    # Only a missing result is no result: a 0 or False is the result.
    has_result = text is not None and text != ""
    note = user_edit_note(tool_result_event, has_result=has_result)
    if not note:
        return tool_result
    return f"{note}\n\n{text}" if has_result else note


def compute_subject(tool: Any, parameters: dict[str, Any]) -> str:
    """Describe what this call will do, in one line.

    Never shortened: it is the grant key, and two calls that differ past a cut
    would share one grant.

    Never raises: a tool with a broken ``approval_subject`` falls back to the
    full-parameter form, which asks more often rather than less.
    """
    spec = getattr(tool, "approval_subject", None)
    name = getattr(tool, "name", "tool")
    # Applied before every branch below, the declared ones included: a tool whose
    # approval_subject names an injected parameter would otherwise reintroduce
    # exactly the per-call variance this filter exists to remove.
    parameters = visible_parameters(parameters)

    if callable(spec):
        try:
            return _flat(str(spec(**parameters)))
        except Exception as exc:
            get_logger().warning(
                f"approval: approval_subject for '{name}' raised {type(exc).__name__}, "
                "falling back to the full parameters"
            )
            get_logger().debug(f"approval_subject detail: {exc}")

    elif isinstance(spec, list | tuple) and spec:
        parts = [f"{key}={parameters[key]}" for key in spec if key in parameters]
        if parts:
            return _flat(f"{name} {' '.join(parts)}")
        # Declared arguments that are not in this call: rather than approve a
        # subject that describes nothing, fall through to the full form.
        get_logger().debug(f"approval: none of {list(spec)} present in the call to '{name}'")

    if not parameters:
        return name
    rendered = " ".join(f"{key}={parameters[key]}" for key in sorted(parameters))
    return _flat(f"{name} {rendered}")


def _flat(text: str) -> str:
    return " ".join(str(text).split())


def compute_parts(tool: Any, parameters: dict[str, Any]) -> list[str] | None:
    """The commands this call runs, as subjects; ``None`` if the tool does not say.

    Never raises: on failure no parts, so only an exact grant covers the call.
    """
    spec = getattr(tool, "approval_parts", None)
    if not callable(spec):
        return None
    try:
        return [_flat(part) for part in spec(**parameters)]
    except Exception as exc:
        get_logger().warning(
            f"approval: approval_parts for '{getattr(tool, 'name', 'tool')}' raised "
            f"{type(exc).__name__}; only an exact grant can cover the call"
        )
        get_logger().debug(f"approval_parts detail: {exc}")
        return []


def build_request(
    tool: Any,
    parameters: dict[str, Any],
    *,
    agent_name: str | None = None,
    user_id: str | None = None,
    conversation_id: str | None = None,
) -> ApprovalRequest:
    """Assemble the request a policy judges.

    ``parameters`` must be the ones that will actually execute. Building this
    from a proposal that is later edited — the ``PARAMS_UPDATE`` flow lets a
    human change arguments before approving — would approve one thing and run
    another.
    """
    from domyn.agents.approvals.models import ApprovalRequest
    from domyn.agents.tools.base import model_arguments

    # What will execute: the runner drops the same names before calling the tool, so
    # an argument the model added (`state`, `run_config`…) is neither approved nor run.
    parameters, _ = model_arguments(tool, parameters)
    return ApprovalRequest(
        tool_name=getattr(tool, "name", "tool"),
        subject=compute_subject(tool, parameters),
        parameters=parameters,
        parts=compute_parts(tool, parameters),
        agent_name=agent_name,
        user_id=user_id,
        conversation_id=conversation_id,
    )
