"""A process of its own that starts, or finds, the tiny model's server, and says what it did.

Run by ``test_real_engine.py`` several at once, to see that the lock keeps the server's start
to one between processes (``fcntl`` on POSIX, ``msvcrt`` on Windows), not only between threads.
Each writes ``ready-<n>``, waits for ``go``, then calls ``ensure_running`` and prints one JSON
line: ``{"started_here": …, "pid": …, "port": …}``.

    python -m tests.llm.engines.engine_worker <engines> <models> <first port> <folder> <n>
"""

import json
import sys
import time
from pathlib import Path

from domyn.agents.llm.engines import LocalEngine
from domyn.agents.llm.engines import local_engine as engine_module
from domyn.agents.llm.engines.fit import FitPlan
from tests.llm.engines.tiny_model import TINY_CACHE_FLAGS, TINY_CONTEXT, guarded, tiny_model


def main(engines: str, models: str, first_port: str, folder: str, number: str) -> None:
    # A llama-server of the machine's own would be used instead of the downloaded one.
    engine_module.on_path = lambda: None  # type: ignore[assignment]
    engine_module.download = guarded(engine_module.download)
    FitPlan.cache_flags = TINY_CACHE_FLAGS  # type: ignore[misc]
    start = int(first_port)
    engine = LocalEngine(
        engines_dir=Path(engines),
        models_dir=Path(models),
        model=tiny_model(),
        ports=range(start, start + 20),
    )
    shared = Path(folder)
    (shared / f"ready-{number}").write_text("1", encoding="utf-8")
    deadline = time.monotonic() + 120
    while not (shared / "go").exists():
        if time.monotonic() > deadline:
            sys.exit("never told to go")
        time.sleep(0.01)
    running = engine.ensure_running(quant="tiny", context=TINY_CONTEXT)
    print(
        json.dumps({"started_here": running.started_here, "pid": running.pid, "port": running.port})
    )


if __name__ == "__main__":
    main(*sys.argv[1:6])
