"""Small helpers for files other processes may be using: a lock and a JSON dict.

**`file_lock`** is an exclusive lock that the operating system drops if the process dies
(``fcntl`` on POSIX, ``msvcrt`` on Windows). The one place a lock is taken, so what holds a
file for a moment (the CLI's state files) and what holds it for minutes (Domyn Edge's
download) cannot disagree about how.

**`JsonFile`** is a small JSON dict kept in a file, best effort. Made for state that is a
convenience, never the record of anything: the CLI's `update-check.json` and
`global-state.json` (global, never a project's). **A change that cannot be saved is
dropped, not raised**, so do not use it for anything whose loss matters.

- reads are lenient: a missing or invalid file is ``{}``, and keys this version does not
  know are kept on write;
- a change is read, modified and written **under a lock** (``<file>.lock`` beside it), so
  two processes changing different keys do not lose each other's;
- the write is atomic (a temporary file, then ``os.replace``), so a reader never sees half
  a file;
- a lock not obtained in ``LOCK_SECONDS`` or a file that cannot be written is logged at
  debug and ignored.
"""

import contextlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

from domyn.agents.logger import get_logger

LOCK_SECONDS = 2.0


class LockTimeoutError(OSError):
    """The lock was still held by someone else when the wait ran out."""


@contextlib.contextmanager
def file_lock(path: Path, timeout: float) -> Iterator[None]:
    """Hold ``path`` exclusively, waiting up to ``timeout`` seconds for it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        _acquire(handle, path, timeout)
        try:
            yield
        finally:
            _release(handle)


# Chosen once, when the module is imported: a test that patches `sys.platform` to check
# a message must not change which lock runs, and `fcntl` does not exist on Windows.
if sys.platform == "win32":  # pragma: no cover - Windows only
    import msvcrt

    def _try_lock(handle: BinaryIO) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(handle: BinaryIO) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(handle: BinaryIO) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: BinaryIO) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _acquire(handle: BinaryIO, path: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            _try_lock(handle)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise LockTimeoutError(f"{path} is locked") from None
            time.sleep(0.05)


def _release(handle: BinaryIO) -> None:
    with contextlib.suppress(OSError):
        _unlock(handle)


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
        """Replace the content with ``change(content)``, read and written under the lock."""
        path = self._path()
        try:
            with file_lock(path.with_name(f"{path.name}.lock"), LOCK_SECONDS):
                self._write(path, change(self.read()))
        except LockTimeoutError:
            get_logger().debug(f"cannot save {path.name}: locked")
        except OSError as exc:
            get_logger().debug(f"cannot save {path.name}: {type(exc).__name__}: {exc}")

    @staticmethod
    def _write(path: Path, data: dict[str, Any]) -> None:
        tmp: str | None = None
        try:
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
            os.replace(tmp, path)
        except OSError:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
            raise
