"""What the runner hands a tool besides the model's arguments, and what a tool may
not touch of the conversation's state.

Two things live here, both about keeping the runner's values out of the model's
reach:

* ``ToolContext``: the call's runtime values (who, which conversation, which agent
  call, the state the tool may read) as one typed object. A tool receives it by
  declaring a parameter **annotated** ``ToolContext``, whatever its name: the
  model's arguments are JSON, so nothing the model writes can be one, and no name
  the model could send collides with it. The loose reserved names (``state``,
  ``run_config``, ``conversation_id``…) still work, and are protected by
  ``domyn.agents.tools.base.model_arguments``.
* ``RUNNER_STATE_KEYS``: the keys of ``context.state`` the runner owns (standing
  approvals, compaction records, held calls…). A tool and a tool hook are given the
  state without them (``tool_state_view``), and whatever state they return is
  applied around them (``apply_returned_state``): no tool, and no bug in a tool,
  can read or replace a standing approval.

Imports nothing of the framework, so ``tools.base`` can import it.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

# The key the runner passes the ``ToolContext`` under; a tool never declares it by
# this name, it declares a parameter annotated ``ToolContext``.
TOOL_CONTEXT_ARG = "tool_context"

# Keys of ``context.state`` written and read by the runner and the planners, never by
# a tool. Kept as literals so this module imports nothing;
# `tests/runner/test_reserved_tool_arguments.py` checks every constant they come from is listed.
RUNNER_STATE_KEYS: frozenset[str] = frozenset(
    {
        # Standing approvals for the conversation (`approvals/store.py`, STATE_KEY).
        "approved_subjects",
        # Compaction (`planner_strategy/context_management/compaction.py`, budget.py).
        "compaction_records",
        "declined_summary",
        "context_anchors",
        "context_usage",
        # The summarizing context managers' cache (`context_management/summary.py`).
        "summaries",
        # The runner's own bookkeeping (`runner/__init__.py`, `runner/branches.py`).
        "held_tool_calls",
        "running_turn",
        "waiting_branches",
        # Decision-model verdicts for the turn (`decisions/tools.py`, sensitivity.py,
        # context.py): which tools are hidden, how sensitive the turn is, what to drop.
        "tool_visibility",
        "sensitivity",
        "context_irrelevant",
    }
)


@dataclass(frozen=True)
class ToolContext:
    """The runtime values of one tool call.

    Declare a parameter annotated ``ToolContext`` to receive it::

        async def my_tool(query: str, ctx: ToolContext) -> str:
            user = ctx.user_id

    It is never part of the tool's schema, and the model cannot supply it. ``state``
    is the conversation's state as tools see it (without ``RUNNER_STATE_KEYS``); a
    tool that changes it returns it in ``ToolResult(state=...)``, as before.
    """

    conversation_id: str = ""
    user_id: str | None = None
    agent_name: str | None = None
    # The sub-agent call the tool runs in (see the runner's `agent_call_id`).
    agent_call_id: str = ""
    # The model's id for this call.
    call_id: str | None = None
    run_config: Mapping[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    call_metadata: Mapping[str, Any] = field(default_factory=dict)


def tool_state_view(state: Mapping[str, Any] | None) -> dict[str, Any]:
    """The conversation's state as a tool or a tool hook sees it: a new dict without
    the runner's keys. Values are shared, as they were with the dict itself."""
    if not state:
        return {}
    return {key: value for key, value in state.items() if key not in RUNNER_STATE_KEYS}


def apply_returned_state(
    current: MutableMapping[str, Any], returned: Mapping[str, Any] | None
) -> list[str]:
    """Make ``current`` the state a tool or a hook returned, keeping the runner's keys.

    A tool returns the whole state it was given, changed: what it left out is removed,
    as before. The runner's keys are taken from ``current`` whatever ``returned`` says,
    and the ones ``returned`` tried to set are returned, for the caller to log.
    """
    returned = returned or {}
    refused = sorted(key for key in returned if key in RUNNER_STATE_KEYS)
    kept = {key: current[key] for key in RUNNER_STATE_KEYS if key in current}
    current.clear()
    current.update({k: v for k, v in returned.items() if k not in RUNNER_STATE_KEYS})
    current.update(kept)
    return refused


_NAME = re.compile(r"(?:^|[\s\[|.,(])ToolContext(?:$|[\s\]|,)])")


def is_tool_context_annotation(annotation: Any) -> bool:
    """Whether a parameter's annotation is ``ToolContext``, optional or not.

    Annotations can be strings (``from __future__ import annotations``), so a string
    naming ``ToolContext`` counts too.
    """
    if annotation is inspect.Parameter.empty or annotation is None:
        return False
    if annotation is ToolContext:
        return True
    if isinstance(annotation, str):
        return bool(_NAME.search(annotation))
    if isinstance(annotation, types.UnionType) or typing.get_origin(annotation) is typing.Union:
        return any(is_tool_context_annotation(arg) for arg in typing.get_args(annotation))
    if typing.get_origin(annotation) is typing.Annotated:
        return is_tool_context_annotation(typing.get_args(annotation)[0])
    return False


def tool_context_params(func: Callable[..., Any]) -> list[str]:
    """The names of ``func``'s parameters annotated ``ToolContext``."""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return []
    return [
        name
        for name, parameter in parameters.items()
        if is_tool_context_annotation(parameter.annotation)
    ]


def bind_tool_context(
    func: Callable[..., Any], incoming: Mapping[str, Any], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """``kwargs`` with the ``ToolContext`` the runner passed (``TOOL_CONTEXT_ARG``) under
    each parameter of ``func`` annotated ``ToolContext``. Unchanged when there is none."""
    names = tool_context_params(func)
    if not names:
        return kwargs
    context = incoming.get(TOOL_CONTEXT_ARG)
    bound = dict(kwargs)
    for name in names:
        if isinstance(context, ToolContext):
            bound[name] = context
        elif not isinstance(bound.get(name), ToolContext):
            # Called outside the runner (tests, a direct call) without one: an empty
            # one rather than a missing argument, and never something else by its name.
            bound[name] = ToolContext()
    return bound
