"""What every compaction strategy is: the replaceable part of compaction."""

import builtins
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

    A new one is a subclass that sets ``type``, the name configuration gives it, which
    registers it (``named`` finds it): it builds itself from the configuration
    (``from_config``), and offers the model tools (``model_tools``) and changes to a
    request (``prepare_request``) through hooks the compactor calls for every strategy,
    so nothing else names it.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: ClassVar[str] = "abstract"

    # `builtins.type`: in this body `type` is the name above.
    _registry: ClassVar[dict[str, builtins.type["CompactionStrategy"]]] = {}

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        # Only a class that sets `type` itself: one that inherits it (a subclass of
        # `agentic` written to change one method) would take its parent's name.
        super().__pydantic_init_subclass__(**kwargs)
        name = cls.__dict__.get("type")
        if isinstance(name, str) and name:
            CompactionStrategy._registry[name] = cls

    @staticmethod
    def named(name: str) -> builtins.type["CompactionStrategy"]:
        """The strategy registered under ``name``.

        An unknown name **raises**: silently falling back to `noop` would give
        someone who mistyped a line of configuration the illusion of an active
        compaction.
        """
        # A strategy is registered when its module is imported: the built-in ones are
        # imported here, as they import this module. A new built-in goes in this list.
        from domyn.agents.planner_strategy.context_management.compaction.strategies import (  # noqa: F401
            agentic,
            noop,
            prune_only,
            two_phase,
        )

        try:
            return CompactionStrategy._registry[name]
        except KeyError:
            known = ", ".join(sorted(CompactionStrategy._registry))
            raise ValueError(f"unknown compaction strategy {name!r}; known: {known}") from None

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
