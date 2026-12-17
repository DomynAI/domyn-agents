"""The provider's count of a request, and the correction it gives the estimate."""

from typing import Any

from pydantic import BaseModel, ValidationError

from domyn.agents.llm.context_window import deployment_key
from domyn.agents.planner_strategy.context_management.compaction.state import (
    read_anchor,
    save_anchor,
)

ANCHOR_RATIO = (0.25, 4.0)
"""Bounds on reported/estimated beyond which a count is ignored. Measured on real
providers: 0.56 for English prose, 2.4 for UUIDs and hex. Outside these a provider is
counting on another basis — a cache-excluded `input_tokens` reads 4 tokens on a
prompt of 8,561 — and trusting it would mean never compacting at all."""


def rescale(correction: int, base: int, dropped: int) -> tuple[int, int]:
    """``(correction, base)`` once ``dropped`` estimated tokens of the text measured as
    ``base`` are gone.

    The correction is the provider's count of that text minus our estimate of it, so it
    belongs to the text: dropping part of it drops the same share. Not the whole of it,
    which charges the text kept for what was dropped (a summary was bought, and "still
    over the limit" reported, for a request the provider counted 11,893 against a 16,384
    threshold); and not none of it, since what is kept is usually just as dense (a pruned
    request estimated at 9,981 was counted 22,647). Both measured on hex tool output.
    Still an estimate, and it undercounts when the text kept is denser than the text
    dropped: after a summary that took prose and kept fresh hex output verbatim, a
    request was put at 15,160 and counted 22,609, about 5,400 of it a tool output added
    since the last count (estimated only, see ``ContextMeter.observe``).
    Without a base there is nothing to scale against, and the correction is kept whole.
    """
    if base <= 0:
        return correction, base
    kept = max(0, base - max(0, dropped))
    return round(correction * kept / base), kept


def stored_deployment(provider: Any) -> list[str] | None:
    """The deployment a count belongs to, as stored: a list, which is what a tuple
    becomes once the conversation state has been saved as JSON and read back."""
    key = deployment_key(provider)
    return list(key) if key is not None else None


class ProviderCount(BaseModel):
    """The provider's count of the last request an agent sent, as kept in ``state``."""

    reported: int
    """What the provider counted."""
    estimated: int
    """What we estimated for the same text."""
    generation: int
    """The record's generation the request was rendered with (``CompactionRecord``)."""
    deployment: list[str] | None = None
    """Who counted it (``stored_deployment``)."""

    @property
    def correction(self) -> int:
        return self.reported - self.estimated

    @classmethod
    def read(cls, state: dict[str, Any] | None, key: str) -> "ProviderCount | None":
        """``key``'s count, or ``None`` when there is none or it cannot be read."""
        if not state:
            return None
        try:
            return cls.model_validate(read_anchor(state, key))
        except ValidationError:
            return None

    def save(self, state: dict[str, Any], key: str) -> None:
        save_anchor(state, key, self.model_dump())
