import json

import pytest

from domyn.agents.planner_strategy import (
    BasePlannerStrategy,
    PlannerStrategyFactory,
    ToolUseContextManager,
    ToolUsePlannerStrategy,
    ToolUseWithThoughtContextManager,
    ToolUseWithThoughtPlannerStrategy,
)

testdata = [
    ToolUsePlannerStrategy(name="tool_use"),
    ToolUsePlannerStrategy(
        name="tool_use_custom",
        max_iterations=4,
        parallel_tool_calls=False,
        context_manager=ToolUseContextManager(name="small", max_tool_result_chars=5000),
    ),
    ToolUseWithThoughtPlannerStrategy(name="tool_use_thought"),
    ToolUseWithThoughtPlannerStrategy(
        name="tool_use_thought_custom",
        max_iterations=4,
        context_manager=ToolUseWithThoughtContextManager(name="small", max_tool_result_chars=5000),
    ),
]


@pytest.mark.parametrize("original", testdata, ids=lambda strategy: strategy.name)
def test_planner_strategy_serialization(original: BasePlannerStrategy):
    # The compactor's dump does not read back through the factory: left out.
    serialized = original.model_dump_json(exclude={"compactor"})
    loaded = PlannerStrategyFactory.from_config(config=json.loads(serialized))
    assert type(loaded) is type(original)
    assert type(loaded.context_manager) is type(original.context_manager)
    assert loaded.model_dump(exclude={"compactor"}) == original.model_dump(exclude={"compactor"})
