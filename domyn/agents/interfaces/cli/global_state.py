"""What every `domyn run` shares, whichever project or terminal it is in.

``~/.domyn/global-state.json`` holds one thing for now: when a session last started or
ended (``last_session_at``), so the banner is skipped when one was seen a moment ago.
The file is always the global one, never a project's, and holds a timestamp only: no
conversation content, no setting that could loosen a safeguard (those are `state.yaml`).
Every session, in any project, moves the same clock.

Like `update-check.json` it is read leniently (a missing or invalid file is empty, keys
this version does not know are kept) and written atomically, and a failure to write is
logged and ignored: a banner is decoration.
"""

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from domyn.agents.interfaces.cli import config as cli_config
from domyn.agents.logger import get_logger

GLOBAL_STATE_FILENAME = "global-state.json"
LAST_SESSION_KEY = "last_session_at"
# A session that started or ended less than this long ago has just shown the banner.
BANNER_QUIET_SECONDS = 5 * 60


def _path() -> Path:
    # Read at call time, so the tests' redirect of GLOBAL_DIR applies.
    return cli_config.GLOBAL_DIR / GLOBAL_STATE_FILENAME


def _read() -> dict[str, Any]:
    try:
        state = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write(state: dict[str, Any]) -> None:
    path = _path()
    tmp: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
        os.replace(tmp, path)
    except OSError as exc:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        get_logger().debug(f"cannot save {GLOBAL_STATE_FILENAME}: {type(exc).__name__}: {exc}")


def banner_is_due(now: float | None = None) -> bool:
    """False when a session started or ended in the last `BANNER_QUIET_SECONDS`."""
    last = _read().get(LAST_SESSION_KEY)
    # `bool` is an `int`: a hand-written `true` is no timestamp.
    if isinstance(last, bool) or not isinstance(last, (int, float)):
        return True
    elapsed = (time.time() if now is None else now) - last
    # A clock set back leaves a time in the future, which says nothing about recency.
    return not 0 <= elapsed < BANNER_QUIET_SECONDS


def touch_last_session(now: float | None = None) -> None:
    """Record that a session is starting or ending."""
    _write({**_read(), LAST_SESSION_KEY: time.time() if now is None else now})
