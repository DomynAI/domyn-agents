"""The boundary every built-in tool works inside.

One directory is the workspace, and no built-in reads or writes outside it —
except the roots explicitly added to it (see ``Workspace.extra_roots``). That
is the only structural protection these tools have — the approval gate protects
against the *unexpected*, this protects against the expected-but-wrong: a model
that reasonably decides ``~/.ssh/id_rsa`` is relevant to the task.

Containment is done by resolving both paths and comparing, never by string
prefix. ``/home/me/work`` is a prefix of ``/home/me/work-secrets`` and shares no
directory with it; ``../../etc/passwd`` has the right prefix until it is
resolved. Resolution also follows symlinks, which is the case a prefix check
cannot see at all: a link inside the workspace pointing anywhere on the disk.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


class WorkspaceError(Exception):
    """A path escapes the workspace, or cannot be used.

    Raised rather than returned so a tool cannot forget to check. The message is
    read by the model, so it says what is allowed instead of only what failed —
    an error the model can act on saves a turn.
    """


@dataclass(frozen=True)
class Workspace:
    """A resolved root, and the rules for staying inside it."""

    root: Path
    extra_roots: tuple[Path, ...] = ()
    """Directories reachable besides the root.

    They exist for files that belong to the *agent* rather than to the task: its
    skills, above all, which live outside any project workspace — in a directory
    the config names, or in `~/.domyn/builtin-skills` with the files they share. An agent
    that can read its own skill but not edit it is told where the file is and then
    refused, which is worse than not being told at all.

    This does not weaken the approval gate — writing and editing still require
    confirmation, keyed on the path — so widening reach widens what can be
    *asked for*, not what happens unasked. It does widen the structural
    boundary, so nothing belongs here that was not deliberately put here.
    """
    read_only_folders: tuple[Path, ...] = ()
    """Folders of read-only resources: nothing in them is written (:meth:`refuse_write`).

    Access is per folder, never for the workspace as a whole: its root, the skill
    folders and any other root can come from different resources, each read-only or
    not. A folder decides for what it holds, the deepest one around a path deciding,
    so a writable folder inside a read-only one is writable, and the reverse. These are
    not roots: they widen nothing, and one outside every root is never reached."""
    writable_folders: tuple[Path, ...] = ()
    """Folders of resources that may be written, which decide like read-only ones. A
    root no resource declares (a folder given with ``--skills``, a bundle's own
    ``extra_roots``) has no access of its own and takes the access of what holds it."""

    covered_roots: tuple[Path, ...] = ()
    """Roots asked for that the workspace itself contains, so they are not in ``extra_roots``.

    Nothing to widen on this machine. A backend that hides part of what the workspace
    holds (the Docker one hides the global ``~/.domyn``) needs them to put back what
    belongs to the agent, such as the installed skills.
    """

    @classmethod
    def at(
        cls,
        path: str | os.PathLike[str] | None = None,
        *,
        also: Iterable[str | os.PathLike[str]] = (),
        read_only: Iterable[str | os.PathLike[str]] = (),
        writable: Iterable[str | os.PathLike[str]] = (),
    ) -> Workspace:
        """``read_only`` and ``writable`` are the folders resources declare, each with its
        access (see `read_only_folders`); a folder both name is read-only."""
        root = Path(path or Path.cwd()).expanduser().resolve()
        asked = [Path(one).expanduser().resolve() for one in also]
        locked = tuple(dict.fromkeys(Path(one).expanduser().resolve() for one in read_only))
        open_ = tuple(
            one
            for one in dict.fromkeys(Path(one).expanduser().resolve() for one in writable)
            if one not in locked
        )
        candidates = dict.fromkeys(
            resolved for resolved in asked if resolved != root and root not in resolved.parents
        )
        # Dropped when already covered, by the root or by another extra root: a
        # redundant root would make the error message list the same place twice
        # (an install directory and each skill inside it) and `display` pick
        # arbitrarily.
        extra = tuple(
            one
            for one in candidates
            if not any(other in one.parents for other in candidates if other != one)
        )
        covered = tuple(dict.fromkeys(one for one in asked if one != root and root in one.parents))
        return cls(
            root=root,
            extra_roots=extra,
            covered_roots=covered,
            read_only_folders=locked,
            writable_folders=open_,
        )

    @property
    def roots(self) -> tuple[Path, ...]:
        """Every allowed root, the workspace first."""
        return (self.root, *self.extra_roots)

    def anchor(self, resolved: Path) -> Path | None:
        """The root a resolved path sits in or is, or ``None`` when it is in none."""
        return next(
            (root for root in self.roots if resolved == root or root in resolved.parents), None
        )

    def contains(self, resolved: Path) -> bool:
        """Whether an already **resolved** path is inside the workspace or an extra root.

        For paths that came from somewhere other than the model's own argument — the
        matches of a glob, which can name a symlink pointing anywhere. Resolve first:
        a prefix check on an unresolved path is the check the module note rules out.
        """
        return self.anchor(resolved) is not None

    def resolve(self, candidate: str | os.PathLike[str], *, must_exist: bool = False) -> Path:
        """Turn a model-supplied path into a real one inside the workspace.

        Relative paths are relative to the root, not to the process working
        directory: those two drift apart the moment anything calls ``chdir``, and
        a tool that silently resolves against the wrong one is a tool that reads
        the wrong file.
        """
        raw = Path(candidate).expanduser()
        target = raw if raw.is_absolute() else self.root / raw

        # strict=False so a path that does not exist yet still gets its symlinks
        # and `..` resolved — writing a new file has to be checked too.
        resolved = target.resolve()

        if not self.contains(resolved):
            allowed = ", ".join(str(root) for root in self.roots)
            raise WorkspaceError(
                f"'{candidate}' is outside the workspace ({allowed}). "
                "Only paths inside it can be accessed."
            )
        if must_exist and not resolved.exists():
            raise WorkspaceError(f"'{candidate}' does not exist.")
        return resolved

    def is_read_only(self, resolved: Path) -> bool:
        """Whether an already **resolved** path is in a read-only folder: the deepest
        folder a resource declares around it decides, and with none it is writable."""
        deciding = [
            (len(folder.parts), folder in self.read_only_folders)
            for folder in (*self.read_only_folders, *self.writable_folders)
            if resolved == folder or folder in resolved.parents
        ]
        return max(deciding, default=(0, False))[1]

    @property
    def read_only(self) -> bool:
        """Whether the root is in a read-only folder."""
        return self.is_read_only(self.root)

    def refuse_write(self, candidate: str | os.PathLike[str]) -> None:
        """Raise when ``candidate`` is in a read-only folder, before anything is written.

        A path outside the workspace is left to the tool, which refuses it as such. With no
        read-only folder nothing is resolved: a server's workspace (``backends/ssh``) has
        none, and its paths are not this machine's to resolve."""
        if not self.read_only_folders:
            return
        try:
            resolved = self.resolve(candidate)
        except WorkspaceError:
            return
        if self.is_read_only(resolved):
            raise WorkspaceError(
                f"'{candidate}' was not written: it is in a read-only folder. "
                "Files there can be read, not changed."
            )

    def display(self, path: Path) -> str:
        """Path as the user should see it: relative to the root when possible.

        Absolute paths in a transcript are noise, and in an approval prompt they
        are worse than noise — a long path pushes the interesting part of the
        line off the screen.

        Always with forward slashes, Windows included (``src/lib.py``,
        ``C:/Users/…``): the model passes these back to the file tools, which
        read either, and into commands, where Git Bash reads a backslash as an
        escape. It is also the approval subject, so one spelling everywhere.
        """
        for root in self.roots:
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
            # An extra root is named, because "SKILL.md" alone does not say which
            # of several places it is in — and in an approval prompt that is the
            # whole question.
            return relative.as_posix() if root == self.root else path.as_posix()
        return path.as_posix()


# Directories that are never worth walking and frequently enormous. Skipped by
# the search tools: without this, a single `grep` in a repo with a virtualenv
# spends its whole output budget on third-party code.
IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".next",
        "target",
    }
)


def is_ignored(path: Path, root: Path) -> bool:
    """Whether a path sits inside a directory not worth searching."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    return any(part in IGNORED_DIRS for part in parts)
