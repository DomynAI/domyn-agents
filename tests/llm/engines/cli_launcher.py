"""``domyn``, with the tiny model standing in for Domyn Edge, for ``test_real_cli.py``.

The real command line, in a process of its own: its option parsing, prompts, output and exit
codes. Only three things differ from the product: the manifest it reads (the tiny model, whose
quant and context a configuration can name), the cache it starts it with (f16: see
``TINY_CACHE_FLAGS``) and the ports it may take, so a developer's own
server on 19000-19099 is left alone. The home folder is the caller's (``HOME``, and
``USERPROFILE`` on Windows).

    python cli_launcher.py engine status
"""

import os
import sys

from domyn.agents.llm import local as local_module
from domyn.agents.llm.engines import local_engine
from domyn.agents.llm.engines.fit import FitPlan
from tests.llm.engines.tiny_model import TINY_CACHE_FLAGS, guarded, tiny_model

first_port = int(os.environ["DOMYN_TEST_PORT_START"])
local_module.load_model = tiny_model  # type: ignore[attr-defined]
local_engine.load_model = tiny_model  # type: ignore[attr-defined]
local_engine.download = guarded(local_engine.download)  # type: ignore[attr-defined]
FitPlan.cache_flags = TINY_CACHE_FLAGS  # type: ignore[misc]
local_engine.LocalEngine.__init__.__kwdefaults__["ports"] = range(first_port, first_port + 20)  # type: ignore[index]

from domyn.agents.cli.main import cli  # noqa: E402

sys.argv = ["domyn", *sys.argv[1:]]
cli()
