"""What a container can see of the host: the workspace, and very little else.

A command and a tool may write what is mounted, as they may on this machine: the
workspace, the skill folders and the conversation's own part of the session's state.
What a write must not do is run code on the host or change its policy, so these differ
from this machine:

* every git repository's ``.git`` is mounted over, whole and read-only (`git_masks`):
  a planted hook runs at the next ``git commit``, a ``core.hooksPath`` or
  ``core.fsmonitor`` entry at the next ``git status``, which IDEs run in the
  background. Masking only ``hooks`` and ``config`` was not enough: ``commondir``
  points git at another config, and on a case-insensitive disk (macOS, Windows) a
  command writing ``.git/CONFIG`` wrote the host's ``.git/config`` past its mask. A
  folder mounted read-only holds under every spelling of its name; a file does not,
  so a ``.git`` file (a worktree, a submodule) is mounted at each spelling the disk
  answers to. Git in the container reads (``status``, ``diff``, ``log``) and writes
  nothing. A mask exists only for what exists when the container is created; a
  ``.git`` appearing at a mounted root recreates it (the fingerprint).
* of the session's state, the container gets its own conversation's part: its
  background commands and browser files to write, its folder to read, ``output`` to
  write. The rest of that folder is the host's: a ``venv/bin/git`` written there would
  run on this machine the next time the conversation runs without Docker.
* the session's ``config.yaml`` is there to read and not to write: it names the code
  the host runs (tools, hooks, MCP servers) and which backend to use. Credentials and
  approvals are not mounted at all.

The state folder's own place in the container is an empty, writable folder (see
``StateFolder.scratch_home``) with those few mounts over it, so ``domyn run`` there can
keep a history of its own without seeing the real one.
"""

import itertools
import os
from collections.abc import Iterator
from pathlib import Path

from domyn.agents.core.links import is_link
from domyn.agents.tools.builtin.backends.base import BackendUnavailableError
from domyn.agents.tools.builtin.backends.docker.containers import container_home
from domyn.agents.tools.builtin.backends.docker.state import StateFolder
from domyn.agents.tools.builtin.session import HOME_DIRNAME
from domyn.agents.tools.builtin.workspace import IGNORED_DIRS, Workspace


def refuse_unsafe_workspace(root: Path) -> None:
    """Mounting ``/``, or a folder above the home folder, would hand the container
    everything in it. The home folder itself is allowed, with ``~/.domyn`` (credentials,
    approvals, history) hidden: see ``build_mounts``."""
    home = Path.home().resolve()
    if root == Path(root.anchor) or root in home.parents:
        raise BackendUnavailableError(
            f"The workspace is {root}: mounting it would hand the container everything in it.",
            fix="Run domyn from a project folder, or set `backend: local`.",
        )


def _global_home() -> Path:
    """``~/.domyn`` as the workspace and the skill roots name their paths: resolved.

    ``Workspace`` resolves every path it is given, so a home reached through a link
    (``/home -> /export/home``) has its workspace mounted at the real path, and a folder
    named by the link would match nothing there and be left open.
    """
    return (Path.home().absolute() / HOME_DIRNAME).resolve()


def _hidden_global_home(root: Path, state: StateFolder) -> Path | None:
    """``~/.domyn`` when the workspace contains it and the session does not run on it.

    It holds the credentials, the approvals and the whole history, and a workspace that
    is the home folder (or holds ``.domyn``) would mount it with the rest. The session's
    own folder, when it is that one, is already an empty scratch folder over it.
    """
    hidden = _global_home()
    inside = root == hidden or root in hidden.parents
    # Compared with the folder as named, not resolved: the scratch folder is mounted at
    # that path, and a resolved one would skip hiding the real folder behind a link.
    if not inside or hidden == state.project_dir:
        return None
    return hidden


def skill_roots(workspace: Workspace) -> list[Path]:
    """The skill folders that exist, which builtin skills run their scripts from.

    Those the workspace contains are only listed when they are in the global ``~/.domyn``,
    which the container hides: a workspace that is the home folder holds the installed
    skills, and an empty folder over them would leave the agent without its scripts.
    """
    hidden = _global_home()
    inside = [p for p in workspace.covered_roots if p == hidden or hidden in p.parents]
    return [p for p in (*workspace.extra_roots, *inside) if p.is_dir()]


def build_mounts(workspace: Workspace, state: StateFolder, conversation: str) -> list[str]:
    """The ``--mount`` arguments for a conversation's container.

    Outermost first: a mount nested under another is applied after it, which is how
    the git masks sit under the workspace.

    Each folder is mounted with the access its resource declares (`Workspace.is_read_only`):
    a read-only resource is read-only to commands as to the write tools, and a folder
    whose access differs from the one holding it is mounted again over it, with its own
    (`_access_changes`). The session's own folders stay writable wherever they are.
    """
    root = workspace.root
    state.prepare(conversation)
    mounts = _Mounts()
    home = Path(container_home())
    scratch = state.scratch_home(conversation) if state.project_dir else None
    # The folder the container's own `~/.domyn` is: the same scratch folder as the state
    # folder's place, so a `domyn run` without `--project` keeps the history of one
    # conversation and sees none of the real one. Not when the state folder is that folder
    # already, or below it (a project under `~/.domyn`): the scratch would hold itself.
    alias = home / HOME_DIRNAME
    if (
        scratch is None
        or state.project_dir == alias
        or alias in (state.project_dir or alias).parents
    ):
        alias_scratch = None
    else:
        alias_scratch = scratch
    hidden = _hidden_global_home(root, state)
    if root != home:
        # The home folder is empty and writable, with what is mounted below it: Docker
        # makes the parents of a mount as root, so without it nothing could be created
        # there (`~/.cache`, a `.local` of a tool). A workspace that *is* the home is
        # writable already, and a tmpfs would hide it.
        mounts.arguments += ["--tmpfs", f"{home}:rw,mode=1777,exec"]
    mounts.add(root, readonly=workspace.is_read_only(root))
    skills_roots = skill_roots(workspace)
    changes = _access_changes(workspace, [root, *skills_roots], hidden)
    # Before the session's folders, which may be below one of them and stay writable.
    for folder in changes.get(root, []):
        mounts.add(folder, readonly=workspace.is_read_only(folder))
    if hidden is not None and not (alias_scratch is not None and alias == hidden):
        # An empty folder where the global `~/.domyn` is: nothing of it is reachable.
        # A project of the session, which lives below it, is mounted over this one.
        # Skipped only when the scratch folder is mounted at that very place: the
        # container's home is `CONTAINER_HOME` when the real one has a colon, and then
        # the alias is elsewhere and the real folder would be left open. `--mount`, not
        # `--tmpfs`: that one splits its value at the first colon.
        mounts.arguments += [
            "--mount",
            f"type=tmpfs,{_field('target', hidden)},tmpfs-size=1048576,tmpfs-mode=0755",
        ]
    if scratch is not None and state.project_dir:
        mounts.add(scratch, readonly=False, target=state.project_dir)
    if alias_scratch is not None:
        mounts.add(alias_scratch, readonly=False, target=alias)
    if scratch is None:
        # The state is in the workspace, writable with it: every conversation's part
        # read-only, this one's mounted writable again below.
        for shared in state.shared:
            mounts.add(shared, readonly=True)
    mounts.add(state.processes_of(conversation), readonly=False)
    mounts.add(state.browser_of(conversation), readonly=False)
    mounts.add(state.conversation_home(conversation), readonly=True)
    mounts.add(state.conversation_output(conversation), readonly=False)
    if state.config is not None and _is_plain_file(state.config):
        mounts.add(state.config, readonly=True)
        if alias_scratch is not None:
            mounts.add(state.config, readonly=True, target=alias / "config.yaml")
    for masked, target in git_masks(root, hidden):
        mounts.add(masked, readonly=True, target=target)
    for skills in skills_roots:
        mounts.add(skills, readonly=workspace.is_read_only(skills))
    for skills in skills_roots:
        for folder in changes.get(skills, []):
            mounts.add(folder, readonly=workspace.is_read_only(folder))
        for masked, target in git_masks(skills, hidden):
            mounts.add(masked, readonly=True, target=target)
    return mounts.arguments


def _access_changes(
    workspace: Workspace, mounted: list[Path], hidden: Path | None
) -> dict[Path, list[Path]]:
    """The folders a resource declares below a mounted one whose access differs from
    what holds them, by the mounted folder they are in, outermost first: each is mounted
    again over it, with its own access. One under the hidden ``~/.domyn`` stays hidden,
    unless a mounted skill folder holds it."""
    declared = (*workspace.read_only_folders, *workspace.writable_folders)
    found: dict[Path, list[Path]] = {}
    for folder in sorted(set(declared), key=lambda one: len(one.parts)):
        if not _is_plain_dir(folder):
            continue
        holders = [one for one in mounted if one in folder.parents]
        if not holders:
            continue
        holder = max(holders, key=lambda one: len(one.parts))
        if (
            hidden is not None
            and holder == workspace.root
            and (folder == hidden or hidden in folder.parents)
        ):
            continue
        if workspace.is_read_only(folder) != workspace.is_read_only(folder.parent):
            found.setdefault(holder, []).append(folder)
    return found


def _field(key: str, value: object) -> str:
    """``key=value`` for a ``--mount`` spec. The spec is read as CSV, so a comma, a double
    quote or a line break in a path needs the field quoted, a quote inside it doubled
    (measured with Docker: all three mount). Left as it is otherwise."""
    text = str(value)
    if not any(c in text for c in ',"\n\r'):
        return f"{key}={text}"
    return '"' + f"{key}={text}".replace('"', '""') + '"'


class _Mounts:
    def __init__(self) -> None:
        self.arguments: list[str] = []

    def add(self, path: Path, *, readonly: bool, target: Path | None = None) -> None:
        where = target or path
        spec = f"type=bind,{_field('source', path)},{_field('target', where)}" + (
            ",readonly" if readonly else ""
        )
        self.arguments += ["--mount", spec]


GIT_SEARCH_DEPTH = 4
"""How many folders below a mounted root `git_masks` looks for a repository: the root's
own ``.git``, and those of repositories inside it (``~/repos/x`` from the home folder)."""

GIT_SEARCH_FOLDERS = 20_000
"""How many folders it opens at most, so a workspace that is the home folder costs a
fraction of a second. A repository deeper, or past the count, is not masked."""


def git_masks(root: Path, hidden: Path | None = None) -> Iterator[tuple[Path, Path]]:
    """``(source, target)`` of each read-only mount over the git repositories of ``root``.

    A ``.git`` folder is mounted whole. A ``.git`` file (a worktree or a submodule:
    ``gitdir: <path>``) is mounted at every spelling of its name the disk answers to,
    as a file mount holds only under its own name, and the folder it names too when
    that is inside ``root``. ``hidden`` (the global ``~/.domyn``, an empty folder in the
    container) is not searched.
    """
    masked: list[Path] = []
    for git in _git_entries(root, hidden):
        if _is_plain_dir(git):
            masked.append(git)
            yield git, git
        elif _is_plain_file(git):
            for spelling in _spellings(git):
                yield git, spelling
            gitdir = _gitdir_of(git)
            if (
                gitdir is not None
                and root in gitdir.parents
                and _is_plain_dir(gitdir)
                and not any(one == gitdir or one in gitdir.parents for one in masked)
            ):
                masked.append(gitdir)
                yield gitdir, gitdir


def git_at(root: Path) -> str:
    """What ``root/.git`` is, for the fingerprint: a repository created at a mounted root
    after its container (``git init``) recreates it, masked."""
    git = root / ".git"
    if is_link(git):
        return "link"
    if git.is_dir():
        return "dir"
    return "file" if git.exists() else ""


def _git_entries(root: Path, hidden: Path | None) -> Iterator[Path]:
    """Every ``.git`` at or below ``root``, down to `GIT_SEARCH_DEPTH` folders, without
    following a link or entering a ``.git`` or a folder never worth walking."""
    opened = 0
    level = [root]
    for depth in range(GIT_SEARCH_DEPTH + 1):
        below: list[Path] = []
        for folder in level:
            if opened >= GIT_SEARCH_FOLDERS:
                return
            opened += 1
            try:
                entries = sorted(os.scandir(folder), key=lambda entry: entry.name)
            except OSError:
                continue
            for entry in entries:
                if entry.name == ".git":
                    yield Path(entry.path)
                elif (
                    depth < GIT_SEARCH_DEPTH
                    and entry.name not in IGNORED_DIRS
                    and entry.is_dir(follow_symlinks=False)
                    and Path(entry.path) != hidden
                ):
                    below.append(Path(entry.path))
        level = below


def _spellings(path: Path) -> list[Path]:
    """``path`` and every other spelling of its name that leads to the same file: on a
    case-insensitive disk ``.GIT`` is ``.git``, and a write through it goes past a mount
    made under ``.git``. Only names the disk answers to, so nothing is created."""
    found = [path]
    letters = [(c.lower(), c.upper()) if c.isalpha() else (c,) for c in path.name]
    for name in ("".join(chars) for chars in itertools.product(*letters)):
        other = path.with_name(name)
        if other == path or not other.exists() or is_link(other):
            continue
        try:
            if os.path.samefile(other, path):
                found.append(other)
        except OSError:
            continue
    return found


def _gitdir_of(git_file: Path) -> Path | None:
    """The folder a ``.git`` file names (``gitdir: <path>``, relative to the file's
    folder), resolved, or ``None``."""
    try:
        first = git_file.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    if not first.startswith("gitdir:"):
        return None
    named = Path(first.removeprefix("gitdir:").strip())
    return (git_file.parent / named).resolve()


def _is_plain_dir(path: Path) -> bool:
    """A real folder: a bind mount follows a link, wherever it leads."""
    return path.is_dir() and not is_link(path)


def _is_plain_file(path: Path) -> bool:
    return path.is_file() and not is_link(path)
