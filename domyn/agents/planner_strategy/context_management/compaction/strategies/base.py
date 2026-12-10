"""What every compaction strategy is: the replaceable part of compaction."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
    CompactionPlan,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy


class CompactionStrategy(ABC, BaseModel):
    """A way of making the conversation fit the window."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: ClassVar[str] = "abstract"

    acts: ClassVar[bool] = True
    """Whether this strategy can change anything.

    It exists because a front-end has to be able to tell the truth about *when*
    the conversation will be shortened, and "never" is a legitimate answer.
    Without it, with the inert strategy mounted by default, a CLI would announce
    a compaction that will not happen — and the reader would plan their work
    around an imaginary threshold."""

    caps_threshold: ClassVar[bool] = True
    """Whether ``CompactionPolicy.max_context_tokens`` lowers the threshold this
    strategy compacts at. ``AgenticCompaction`` says no: the model is asked to keep the
    context under the cap and compacts it itself, so the automatic compaction, which
    chooses nothing, waits until a request would not fit the window."""

    @abstractmethod
    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        """Return the list to send to the model.

        Must never raise: the caller treats a failure as "do not compress", and
        an oversized request is a smaller problem than a turn that dies inside
        context management.
        """

    def model_tools(self) -> list[Any]:
        """Tools this strategy offers the model, to compact on its own (``FunctionTool``s).

        None by default: the context manager offers what a strategy returns here
        (``ToolUseContextManager.get_tool_definitions``) and ``Agent.get_tool_by_name``
        resolves it, so a strategy that offers nothing changes no request."""
        return []

    def request_notice(self, plan: "CompactionPlan") -> str | None:
        """A line on the context's usage for the end of the request, or ``None``.

        Asked by the planner after ``assess`` with the plan it made, so the number is
        the one the threshold is checked against. ``None`` by default."""
        return None
