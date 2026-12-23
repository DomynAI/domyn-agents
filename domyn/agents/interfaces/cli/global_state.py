"""What every `domyn run` shares, whichever project or terminal it is in.

``~/.domyn/global-state.json`` holds one thing for now: when a session last started or
ended (``last_session_at``), so a tip about skipping the banner with a key can appear when sessions
come close together: the banner is always drawn, never skipped on its own.
The file is always the global one, never a project's, and holds a timestamp only: no
conversation content, no setting that could loosen a safeguard (those are `state.yaml`).
Every session, in any project, moves the same clock.

Read and written through `JsonFile`, as `update-check.json` is.
"""

import time
from pathlib import Path

from domyn.agents.core.file_utils import JsonFile
from domyn.agents.interfaces.cli import config as cli_config

GLOBAL_STATE_FILENAME = "global-state.json"
LAST_SESSION_KEY = "last_session_at"
# A session that started or ended less than this long ago has just shown the banner.
BANNER_QUIET_SECONDS = 5 * 60


def _path() -> Path:
    # Read at call time, so the tests' redirect of GLOBAL_DIR applies.
    return cli_config.GLOBAL_DIR / GLOBAL_STATE_FILENAME


_FILE = JsonFile(_path)


def session_was_recent(now: float | None = None) -> bool:
    """True when a session started or ended in the last `BANNER_QUIET_SECONDS`."""
    last = _FILE.read().get(LAST_SESSION_KEY)
    # `bool` is an `int`: a hand-written `true` is no timestamp.
    if isinstance(last, bool) or not isinstance(last, (int, float)):
        return False
    elapsed = (time.time() if now is None else now) - last
    # A clock set back leaves a time in the future, which says nothing about recency.
    return 0 <= elapsed < BANNER_QUIET_SECONDS


def touch_last_session(now: float | None = None) -> None:
    """Record that a session is starting or ending."""
    stamp = time.time() if now is None else now
    _FILE.update(lambda state: {**state, LAST_SESSION_KEY: stamp})
