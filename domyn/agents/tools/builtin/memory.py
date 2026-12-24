"""The tools of an ``AGENTIC`` memory: ``remember``, ``recall`` and ``forget``.

They go together. An agent that decides what to keep also reads it back a page at a
time and drops what stopped being true, so the three are built by one function, and
the agent mounts them whenever its memory manager runs in ``AGENTIC`` mode
(``Agent.model_post_init``). They are not a ``tool_bundles`` entry: a bundle is a
capability a config switches on by itself and is bound to a workspace, while these
exist only with a memory manager, which is what declares them.

Each is a thin wrapper over a :class:`BaseMemoryManager` method, which reads the
user from the call's ``run_config`` and the agent from the ``agent`` config param. What
the model is told of each is that method's docstring.
"""

from typing import Any

from domyn.agents.memory.managers import BaseMemoryManager, MemoryAsset
from domyn.agents.tools.function_tool import ConfigParam, FunctionTool


def memory_tools(manager: BaseMemoryManager, agent: Any) -> list[FunctionTool]:
    """``remember``, ``recall`` and ``forget`` over *manager*, bound to *agent*.

    *agent* is typed ``Any`` because ``agents`` imports ``tools``: naming ``Agent``
    here would close the cycle.
    """
    bound_to_agent = [ConfigParam(name="agent", value=agent)]
    return [
        FunctionTool(
            name=MemoryAsset.REMEMBER_TOOL,
            func=manager.remember,  # type: ignore[arg-type]
            config_params=bound_to_agent,
        ),
        FunctionTool(
            name=MemoryAsset.RECALL_TOOL,
            func=manager.recall,  # type: ignore[arg-type]
            config_params=bound_to_agent,
        ),
        FunctionTool(
            name=MemoryAsset.FORGET_TOOL,
            func=manager.forget,  # type: ignore[arg-type]
            config_params=bound_to_agent,
        ),
    ]
