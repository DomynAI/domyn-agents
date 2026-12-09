"""When to compact, and how much to keep."""

from pydantic import BaseModel, Field


class CompactionPolicy(BaseModel):
    """When to act, and how much to keep."""

    enabled: bool = True

    reserve_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Space reserved for the reply. The threshold is `window - reserve`. "
            "`None`, the default, reserves what the provider asks the reply to fit "
            "in (`max_reply_tokens`, its `max_tokens`), else `DEFAULT_RESERVE_TOKENS`: "
            "a fixed reserve under a larger `max_tokens` let a request just under the "
            "threshold ask for more than the window holds. Absolute rather than a "
            "percentage: it reserves what *one* reply needs, which does not scale "
            "with the window. However large it is, the threshold stays at a tenth of "
            "the window at least (`_threshold_floor`), with a warning."
        ),
    )
    max_context_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "The most a request may reach before it is compacted, whatever the "
            "window holds: the threshold is `min(window - reserve, max_context_tokens)`. "
            "`None`, the default, leaves it to the window. A model with a window far "
            "larger than the context it works well in, or is cheap to send, compacts "
            "where this says. It applies only when the window is known: without one "
            "nothing is compacted before a rejection, as before. Under a strategy that "
            "lets the model compact (`agentic`), it is the size the model is asked to "
            "keep the context under (`None`: the strategy's own, "
            "`AgenticCompaction.target_tokens`), and the automatic compaction waits for "
            "what the window holds (`CompactionStrategy.caps_threshold`)."
        ),
    )
    keep_recent_tokens: int = Field(
        default=20_000,
        gt=0,
        description=(
            "Budget for the tail kept verbatim, capped at half the room under the "
            "threshold (`Budget.tail_tokens`) so a small window can still compact."
        ),
    )
    protect_first_n: int = Field(
        default=1,
        ge=0,
        description=(
            "Head messages protected beyond the system prompt: without the first "
            "exchange the conversation loses its framing. One larger than the tail "
            "is not protected."
        ),
    )
    keep_last_user_messages: int = Field(
        default=1,
        ge=0,
        description=(
            "Real user messages a summary never replaces: the last N stay "
            "verbatim, wherever the tail is cut. An agent that lost the last "
            "request answers a summary of the request. Pruning never touches them: "
            "it only shortens tool output."
        ),
    )
    keep_recent_tool_results: int = Field(
        default=3,
        ge=0,
        description=(
            "How many of the most recent tool results a manual compaction leaves "
            "alone. The manual path counts in events rather than tokens, because "
            "it works on the history before anything is rendered — so the tail is "
            "protected by count. Three because the last couple of results are "
            "usually what the agent is actively reasoning about, and dropping "
            "those is how a compaction turns into amnesia."
        ),
    )
    prune_tool_results_over_chars: int = Field(
        default=200,
        ge=0,
        description="Below this length a tool result is not worth pruning.",
    )
