from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from domyn.agents.core import BaseAgent, InteractionContext
from domyn.agents.planner_strategy.context_management.compaction.estimation import (
    HeuristicEstimator,
)

if TYPE_CHECKING:
    from domyn.agents.tools.read_tool_result import ToolResults


class ContextManager(ABC, BaseModel):
    type: str
    name: str

    estimator: HeuristicEstimator = HeuristicEstimator()
    """How the tokens of what this manager produces are counted.

    It lives here rather than on the planner because this is the object that
    decides what enters the context: whoever builds the view is also who can
    measure it. Any future window policy leans on the same instrument."""

    model_config = ConfigDict(extra="ignore")  # or "forbid" / "allow"

    @staticmethod
    def is_forward_verbatim_enabled(agent: BaseAgent) -> bool:
        planner = getattr(agent, "planner", None)
        return bool(getattr(planner, "forward_verbatim_enabled", True))

    @abstractmethod
    async def get_context(
        self, context: InteractionContext, agent: BaseAgent, **kwargs: Any
    ) -> Any:
        """Builds context to be passed to the model"""

    def tool_results(self, agent: BaseAgent, context: InteractionContext) -> "ToolResults | None":
        """The tool results *agent* sees in *context*, as this manager shows them:
        what ``read_tool_result`` reads. ``None`` from a manager that gives no call
        to read one back."""
        return None
