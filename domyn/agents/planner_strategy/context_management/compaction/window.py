"""The model's window: how large it is, what is reserved for the answer, the
threshold that follows, and the window a rejection or a cut answer states."""

from typing import Any

from domyn.agents.llm.base import TokenUsage
from domyn.agents.llm.context_window import (
    deployment_key,
    doubt_assumed_window,
    forget_assumed_window,
    has_assumed_window,
    remember_stated_window,
)
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy

DEFAULT_RESERVE_TOKENS = 16_384
"""The reserve when neither the policy nor the provider sets one."""


THRESHOLD_FLOOR_DIVISOR = 10
"""The threshold is never below a tenth of the model's window (``_threshold_floor``)."""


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


def _context_window(agent: Any) -> int | None:
    """The window the agent's provider declares, or `None` if it declares none.

    Only a positive integer counts, because the value comes from an attribute on
    a foreign object: ``bool`` subclasses ``int``, and several objects let
    themselves be converted to one — a test double silently becomes ``1``, and a
    one-token window makes every conversation too long. An unknown window gets no
    invented threshold: better to stay inert than to infer.
    """
    window = getattr(getattr(agent, "llm_provider", None), "context_window", None)
    if isinstance(window, int) and not isinstance(window, bool) and window > 0:
        return window
    return None


def _reserve(policy: "CompactionPolicy", agent: Any) -> int:
    """The room kept for the reply: the policy's when it sets one, else the provider's
    reply ceiling, else ``DEFAULT_RESERVE_TOKENS``.

    Validated as ``_context_window`` validates the window, for the same reason: a test
    double's attribute is a mock, and must not become a reserve.
    """
    if policy.reserve_tokens is not None:
        return policy.reserve_tokens
    return _reply_ceiling(agent) or DEFAULT_RESERVE_TOKENS


def _reply_ceiling(agent: Any) -> int | None:
    """The provider's ``max_reply_tokens``, when it is a positive integer."""
    limit = getattr(getattr(agent, "llm_provider", None), "max_reply_tokens", None)
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        return limit
    return None


_warned_reserves: set[tuple[Any, ...]] = set()
"""The deployments, windows and reserves already warned about by ``_threshold_floor``:
each once per process, as the threshold is worked out before every request."""


def _threshold_floor(policy: "CompactionPolicy", agent: Any, window: int, reserve: int) -> int:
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


def _adopt_window(agent: Any, window: int | None) -> None:
    """Make a window the provider stated in a rejection the agent's own.

    Set on the provider rather than in the conversation: a window belongs to the
    deployment, and every conversation on it benefits — and remembered for that
    deployment (``remember_stated_window``), so a provider built again for the next
    turn starts from it. Only ever lowered — a declared window larger than the real
    one is the mistake the rejection just proved; a smaller one is a choice. An assumed
    one is no choice, and is replaced whatever its size; a rejection that states none
    makes it compact again (``doubt_assumed_window``).
    """
    provider = getattr(agent, "llm_provider", None)
    if provider is None:
        return
    if not window or window <= 0:
        doubt_assumed_window(provider)
        return
    remember_stated_window(provider, window)
    declared = _context_window(agent)
    if has_assumed_window(provider):
        forget_assumed_window(provider)
    elif declared is not None and declared <= window:
        return
    try:
        provider.context_window = window
    except Exception as exc:
        # A provider that refuses the attribute keeps working as it did.
        get_logger().debug(f"context window not adopted: {type(exc).__name__}: {exc}")
        return
    get_logger().info(
        f"context window of {getattr(provider, 'model_name', 'the model')} learned from "
        f"the provider's rejection: {window} tokens (declared: {declared or 'none'})"
    )


def _threshold(
    context_window: int,
    reserve_tokens: int,
    floor_tokens: int = 0,
    max_tokens: int | None = None,
) -> int:
    """Request size beyond which we act: the window less the reserve, never below
    ``floor_tokens`` (``_threshold_floor`` on the model's window) and never negative,
    and never above ``max_tokens`` (``CompactionPolicy.max_context_tokens``) when set:
    the cap is a choice, so it wins over the floor."""
    threshold = max(0, floor_tokens, context_window - reserve_tokens)
    return threshold if max_tokens is None else min(threshold, max_tokens)
