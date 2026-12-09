"""What a request costs, part by part: the measurement `/context` and the
indicator show, and the metadata key it travels under."""

from typing import Any

from pydantic import BaseModel, Field

from domyn.agents.llm import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.estimation import (
    HeuristicEstimator,
    TokenEstimator,
)

CONTEXT_USAGE_METADATA_KEY = "context_usage"
"""Key the measurement travels under in ``LLM_START`` metadata.

No ``_`` prefix: this is not a secret and must not be stripped on the way out —
it is telemetry a front-end has to be able to read.
"""


class ContextUsage(BaseModel):
    """What a request cost, broken into its parts.

    Tool definitions get their own line rather than being folded into the
    conversation, and that is not pedantry: they travel in a different request
    parameter, they are paid on every turn from the first, and **no compaction
    can touch them**. Summing them into the conversation would hide the one cost
    that cannot be compressed.
    """

    message_tokens: int = Field(ge=0)
    tool_definition_tokens: int = Field(default=0, ge=0)
    memory_tokens: int = Field(
        default=0,
        ge=0,
        description=(
            "Of `message_tokens`, what the recalled memories take: the total is the same "
            "with or without this, it only says where part of it went. Compaction does "
            "not touch it, like the tool definitions."
        ),
    )
    memory_entries: int = Field(
        default=0, ge=0, description="How many memories the recalled block holds."
    )
    context_window: int | None = Field(
        default=None, description="`None` when the provider does not declare it."
    )
    threshold_tokens: int | None = Field(
        default=None,
        description=(
            "Threshold beyond which the conversation will be shortened. `None` "
            "when it will not happen: usage can still be shown, but there is no "
            "distance to an event worth announcing. Must also stay `None` when a "
            "policy is configured but its strategy is inert — announcing a "
            "threshold that never fires is worse than saying nothing, because "
            "the reader plans around it."
        ),
    )
    strategy: str | None = Field(
        default=None,
        description="Name of the strategy that will act, when there is one.",
    )
    correction_tokens: int = Field(
        default=0,
        description=(
            "The provider's count of the last request minus our estimate of it: "
            "negative on prose, which the estimate overcounts, positive on token-"
            "dense text. After a compaction, the share that belongs to the text it "
            "kept. 0 without a count, or when the count came from another deployment "
            "(provider class, URL or model)."
        ),
    )

    @property
    def total_tokens(self) -> int:
        """The whole request: the number the compaction threshold is checked against."""
        return max(0, self.message_tokens + self.tool_definition_tokens + self.correction_tokens)

    @property
    def fraction_used(self) -> float | None:
        """Share of the window in use, or `None` if the window is unknown.

        `None` is not an error to paper over with a zero: it is the difference
        between "I am using nothing" and "I do not know how much I am using".
        """
        if not self.context_window:
            return None
        return self.total_tokens / self.context_window

    @property
    def tokens_until_threshold(self) -> int | None:
        """How much is left before a policy acts, never negative."""
        if self.threshold_tokens is None:
            return None
        return max(0, self.threshold_tokens - self.total_tokens)


def measure(
    messages: list[LLMMessage],
    tool_defs: list[dict[str, Any]] | None = None,
    *,
    estimator: TokenEstimator | None = None,
    context_window: int | None = None,
    threshold_tokens: int | None = None,
    strategy: str | None = None,
    correction_tokens: int = 0,
    memory_tokens: int = 0,
    memory_entries: int = 0,
) -> ContextUsage:
    """Measure a request. Changes nothing: it reads and counts."""
    estimator = estimator or HeuristicEstimator()
    return ContextUsage(
        message_tokens=estimator.estimate_messages(messages),
        tool_definition_tokens=estimator.estimate_tool_definitions(tool_defs or []),
        memory_tokens=memory_tokens,
        memory_entries=memory_entries,
        context_window=context_window,
        threshold_tokens=threshold_tokens,
        strategy=strategy,
        correction_tokens=correction_tokens,
    )
