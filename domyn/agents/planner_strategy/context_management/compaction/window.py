"""The model's window: how large it is, what is reserved for the answer, the
threshold that follows, and the window a rejection or a cut answer states."""

from typing import Any

from domyn.agents.llm.base import TokenUsage
from domyn.agents.llm.context_window import (
    deployment_key,
    has_assumed_window,
    positive_int,
)
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy

DEFAULT_RESERVE_TOKENS = 16_384
"""The reserve when neither the policy nor the provider sets one."""


THRESHOLD_FLOOR_DIVISOR = 10
"""The threshold is never below a tenth of the model's window (``threshold_floor``)."""


def window_from_cut_answer(provider: Any, response: Any) -> int | None:
    """The real window an answer cut by the server shows, while ``provider``'s window is
    only assumed; else `None`.

    From vLLM 0.32 an answer longer than the room the prompt leaves is cut there, with
    ``finish_reason: length``: the prompt and the answer together are then the window.
    An answer cut by ``max_tokens`` is as long as ``max_tokens``, and says nothing."""
    if not getattr(response, "truncated", False) or not has_assumed_window(provider):
        return None
    usage = TokenUsage.from_provider(getattr(response, "usage", None))
    if usage is None or not usage.input_tokens or not usage.output_tokens:
        return None
    ceiling = provider.max_reply_tokens
    if ceiling is not None and usage.output_tokens >= ceiling:
        return None
    return usage.input_tokens + usage.output_tokens


def context_window_of(agent: Any) -> int | None:
    """The window the agent's provider declares, or `None` if it declares none.

    Only a positive integer counts, because the value comes from an attribute on
    a foreign object: ``bool`` subclasses ``int``, and several objects let
    themselves be converted to one — a test double silently becomes ``1``, and a
    one-token window makes every conversation too long. An unknown window gets no
    invented threshold: better to stay inert than to infer.
    """
    return positive_int(getattr(getattr(agent, "llm_provider", None), "context_window", None))


def reply_reserve(policy: "CompactionPolicy", agent: Any) -> int:
    """The room kept for the reply: the policy's when it sets one, else the provider's
    reply ceiling, else ``DEFAULT_RESERVE_TOKENS``.

    Validated as ``context_window_of`` validates the window, for the same reason: a test
    double's attribute is a mock, and must not become a reserve.
    """
    if policy.reserve_tokens is not None:
        return policy.reserve_tokens
    return _reply_ceiling(agent) or DEFAULT_RESERVE_TOKENS


def _reply_ceiling(agent: Any) -> int | None:
    """The provider's ``max_reply_tokens``, when it is a positive integer."""
    return positive_int(getattr(getattr(agent, "llm_provider", None), "max_reply_tokens", None))


_warned_reserves: set[tuple[Any, ...]] = set()
"""The deployments, windows and reserves already warned about by ``threshold_floor``:
each once per process, as the threshold is worked out before every request."""


def threshold_floor(policy: "CompactionPolicy", agent: Any, window: int, reserve: int) -> int:
    """The least the threshold may be on the model's window: a tenth of it.

    Without it a reserve as large as the window (a ``max_tokens`` set to the server's
    ``--max-model-len``) put the threshold at zero: every request compacted, no tail
    kept (``Budget.tail_tokens``), a summary bought on every turn, and all of it for
    nothing, since no request leaves the reply that much room. The floor stops that
    compaction, not the problem: a request over ``window - reserve`` still asks for more
    than the window holds, rejected by a server that checks prompt plus output (vLLM
    before 0.32) and answered cut short by one that clamps the output (vLLM from 0.32).
    So when the floor is what the threshold comes to, it says so, once for each
    deployment, window and reserve.
    """
    floor = window // THRESHOLD_FLOOR_DIVISOR
    if window - reserve >= floor:
        return floor
    provider = getattr(agent, "llm_provider", None)
    key = (deployment_key(provider), window, reserve)
    if key in _warned_reserves:
        return floor
    _warned_reserves.add(key)
    if policy.reserve_tokens is not None:
        source, fix = "the compaction's `reserve_tokens`", "lower it"
    elif _reply_ceiling(agent) is not None:
        source, fix = "the provider's `max_tokens`", "lower it"
    else:
        source, fix = "the default reserve", "set `max_tokens` on the provider"
    get_logger().warning(
        f"the reply reserve of {reserve} tokens ({source}) leaves less than a tenth of "
        f"the {window}-token window of {getattr(provider, 'model_name', 'the model')}: "
        f"compacting at {floor} tokens instead. A request over {max(0, window - reserve)} "
        f"tokens leaves the reply less room than it asks for, and is rejected or answered "
        f"cut short; {fix}."
    )
    return floor


def compaction_threshold(
    context_window: int,
    reserve_tokens: int,
    floor_tokens: int = 0,
    max_tokens: int | None = None,
) -> int:
    """Request size beyond which we act: the window less the reserve, never below
    ``floor_tokens`` (``threshold_floor`` on the model's window) and never negative,
    and never above ``max_tokens`` (``CompactionPolicy.max_context_tokens``) when set:
    the cap is a choice, so it wins over the floor."""
    threshold = max(0, floor_tokens, context_window - reserve_tokens)
    return threshold if max_tokens is None else min(threshold, max_tokens)
