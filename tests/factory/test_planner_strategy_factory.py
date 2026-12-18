import pytest

from domyn.agents.loader.config import ConfigurationV1
from domyn.agents.planner_strategy import ContextManagerFactory, PlannerStrategyFactory

planner_strategies_testdata = [
    {
        "name": "basic",
        "type": "tool_use_thought",
        "max_iterations": 10,
        "parallel_tool_calls": False,
        "context_manager": {
            "name": "thought",
            "type": "thought_tool_use",
            "max_tool_result_chars": 5000,
        },
    }
]


@pytest.mark.parametrize("config", planner_strategies_testdata)
def test_planner_strategy_factory(config):
    strategy = PlannerStrategyFactory.from_config(config)
    assert strategy.type == config["type"]
    assert strategy.name == config["name"]
    assert strategy.max_iterations == config["max_iterations"]
    assert strategy.parallel_tool_calls is False
    assert strategy.context_manager.name == "thought"
    assert strategy.context_manager.max_tool_result_chars == 5000


class TestRemovedTypes:
    """The react planner and the context managers only it used are gone: a
    config still naming them is refused like any unknown type."""

    def test_react_is_an_unknown_planner(self):
        with pytest.raises(ValueError, match="Unknown planner strategy type: react"):
            PlannerStrategyFactory.from_config({"name": "react", "type": "react"})

    @pytest.mark.parametrize(
        "context_type",
        ["full_messages", "agents_summary", "old_summary", "interactions_summary"],
    )
    def test_a_summary_context_manager_is_unknown(self, context_type):
        with pytest.raises(ValueError, match=f"Unknown context manager type: {context_type}"):
            ContextManagerFactory.from_config({"name": "summary", "type": context_type})

    @pytest.mark.parametrize(
        "section, message",
        [
            (
                {"planner_strategies": [{"name": "react", "type": "react"}]},
                "Unknown planner strategy type: react",
            ),
            (
                {
                    "context_managers": [{"name": "summary", "type": "interactions_summary"}],
                    "planner_strategies": [
                        {"name": "react", "type": "tool_use", "context_manager": "summary"}
                    ],
                },
                "Unknown context manager type: interactions_summary",
            ),
        ],
    )
    def test_a_config_naming_them_does_not_load(self, section, message):
        config = {
            "version": "1.0",
            "entrypoint": "Assistant",
            "llm_providers": [
                {"name": "llm", "type": "vllm", "model_name": "m", "url": "http://llm/v1"}
            ],
            "agents": [
                {
                    "name": "Assistant",
                    "description": "d",
                    "instruction": "i",
                    "llm_provider": "llm",
                    "planner_strategy": "react",
                }
            ],
            **section,
        }
        with pytest.raises(ValueError, match=message):
            ConfigurationV1.from_dict(config)


class TestTheCompactorField:
    """`compactor` is resolved the same way `context_manager` is: through the
    factory, as part of normal config loading, not by mutating the planner
    after the fact."""

    def test_an_inline_dict_resolves_to_the_named_strategy(self):
        strategy = PlannerStrategyFactory.from_config(
            {
                "name": "tool_use_thought",
                "type": "tool_use_thought",
                "compactor": {"strategy": "prune_only"},
            }
        )
        assert strategy.compactor.strategy_name == "prune_only"

    def test_omitted_keeps_the_framework_default(self):
        strategy = PlannerStrategyFactory.from_config({"name": "tool_use", "type": "tool_use"})
        assert strategy.compactor.strategy_name == "agentic"

    def test_tool_use_also_resolves_it(self):
        strategy = PlannerStrategyFactory.from_config(
            {
                "name": "tool_use",
                "type": "tool_use",
                "compactor": {"strategy": "noop"},
            }
        )
        assert strategy.compactor.active is False
