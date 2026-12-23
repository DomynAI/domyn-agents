"""`JsonFile`: a small JSON dict kept in a file, best effort.

Made for state that is a convenience, never the record of anything: the CLI's
`update-check.json` and `global-state.json` (global, never a project's). **A change that
cannot be saved is dropped, not raised**, so do not use it for anything whose loss matters.

- reads are lenient: a missing or invalid file is ``{}``, and keys this version does not
  know are kept on write;
- a change is made to what the file holds at that moment, and the write is atomic (a
  temporary file, then ``os.replace``), so a reader never sees half a file;
- there is no lock: of two processes writing at the same instant the last one wins, and the
  other's change may be lost.
"""

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from domyn.agents.logger import get_logger


class JsonFile:
    """``path`` is a callable, read at each use, so a test's redirect of the folder applies."""

    def __init__(self, path: Callable[[], Path]) -> None:
        self._path = path

    def read(self) -> dict[str, Any]:
        try:
            data = json.loads(self._path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def update(self, change: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        """Replace the content with ``change(content)``, from what the file holds now."""
        path = self._path()
        tmp: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(change(self.read()), handle)
            os.replace(tmp, path)
        except OSError as exc:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
            get_logger().debug(f"cannot save {path.name}: {type(exc).__name__}: {exc}")
