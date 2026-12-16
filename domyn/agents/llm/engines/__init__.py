"""Running Domyn Edge on this machine: ``LocalEngine`` and the pieces it is made of.

Importing this package imports nothing heavy and starts nothing; a model is downloaded
or a server started only by calling ``LocalEngine`` methods.
"""

from domyn.agents.llm.engines.errors import LocalEngineError
from domyn.agents.llm.engines.local_engine import (
    ENGINE_NAME,
    DoesNotFitError,
    Download,
    DownloadNotAllowedError,
    EngineStatus,
    LocalEngine,
    RunningServer,
    ServerMismatchError,
    human,
)

__all__ = [
    "ENGINE_NAME",
    "DoesNotFitError",
    "Download",
    "DownloadNotAllowedError",
    "EngineStatus",
    "LocalEngine",
    "LocalEngineError",
    "RunningServer",
    "ServerMismatchError",
    "human",
]
