"""What every compaction strategy is: the replaceable part of compaction."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict

from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.estimation import TokenEstimator
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
    CompactionPlan,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy

if TYPE_CHECKING:
    from domyn.agents.planner_strategy.context_management.compaction.config import (
        CompactionConfig,
    )


class CompactionStrategy(ABC, BaseModel):
    """A way of making the conversation fit the window.

    A new one is this class and a registration (``compaction_strategy``): it builds
    itself from the configuration (``from_config``), and offers the model tools
    (``model_tools``) and changes to a request (``prepare_request``) through hooks the
    compactor calls for every strategy, so nothing else names it.
    """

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

    @classmethod
    def from_config(cls, config: "CompactionConfig") -> Self:
        """This strategy, as the configuration's ``compactor`` block describes it. The
        default reads nothing of it, and warns about the keys only ``agentic`` reads."""
        # The block is one for every strategy, so the warning is here; a strategy that
        # reads these keys too overrides this without calling it.
        if config.fallback is not None or config.usage_notice_share is not None:
            get_logger().warning(
                f"`fallback` and `usage_notice_share` apply to the `agentic` strategy only, "
                f"not to `{cls.type}`: ignored"
            )
        return cls()

    def model_tools(self) -> list[Any]:
        """Tools this strategy offers the model, to compact on its own (``FunctionTool``s).

        None by default: the context manager offers what a strategy returns here
        (``ToolUseContextManager.get_tool_definitions``) and ``Agent.get_tool_by_name``
        resolves it, so a strategy that offers nothing changes no request."""
        return []

    def offered(self, tool_defs: list[dict[str, Any]] | None) -> bool:
        """Whether one of this strategy's ``model_tools`` is among ``tool_defs``, the
        tools of a request: a line pointing to a tool the model does not have would
        only mislead it."""
        offered = {(definition.get("function") or {}).get("name") for definition in tool_defs or []}
        return any(tool.name in offered for tool in self.model_tools())

    def prepare_request(
        self,
        request: list[LLMMessage],
        rendered: list[LLMMessage],
        plan: CompactionPlan,
        tool_defs: list[dict[str, Any]] | None,
        estimator: TokenEstimator,
    ) -> list[LLMMessage]:
        """The request about to go out, with what this strategy adds to it alone, never
        stored. Asked by the compactor last, for every strategy that acts: after the
        request was measured, so the provider's count puts the additions in its
        correction, with the plan made for it (``plan``), so a number is the one the
        threshold is checked against. ``rendered`` is the conversation as rendered from
        the events, before the record was put back: what was compacted is still there.
        ``request`` unchanged by default."""
        return request
