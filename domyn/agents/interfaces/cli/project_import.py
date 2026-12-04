"""``domyn setup [--project <p>] --import <dir>``: a new project started from an export,
``~/.domyn/projects/<the name of dir>`` unless ``--project`` names one.

The export (``domyn export``) is a starting point, not a copy to keep in step with:
its files are copied into the new project, and its configuration becomes the default
of every question the wizard asks, which then writes the project's own
``config.yaml`` as any setup does. The wizard offers the project's own skills in
place of the built-in catalog (`setup._choose_project_skills`), and asks whether to
keep its instructions (`setup._choose_imported_instructions`).

**The skills keep their place**, every one as exported, whether it began as a
built-in or not: the export's ``builtin-skills/`` becomes the project's, where its
setup installs, and ``skills/`` stays ``skills/``, so the config's
``${DOMYN_PROJECT_DIR}/…`` paths and a skill's ``../`` references stay true. A later
setup of the project offers the built-ins in its catalog, and reinstalls the ones
ticked from the package.

**The version is compared, never enforced.** The export's ``.info`` records the
version of domyn that made it, among the rest (`ProjectImport.info`); another
version, or none recorded, is a warning before the wizard starts
(`ProjectImport.version_warning`), and the import goes on. The file describes the
export, so it is not copied into the project.

**Nothing outside the project is named.** An export can be edited after it is made, so
a config naming any path that is not ``${DOMYN_PROJECT_DIR}/…`` (`paths_outside_project`:
skills, instructions, tool and hook code, a workspace, a browser, a token store), or a
skill whose ``external_files`` lead out of it (`external_files_outside`), is
refused before anything is copied: it would have this machine read, run or write
what the export's author chose.

**Code is imported only on a yes.** A project imported is used by name, and trusted
as it is (`select_project`): the code of its ``tools`` and ``hooks`` would run every
time its agent starts, and a browser program it names (``browser.executable_path``,
``browser.binary``) at every first browser call, never asked about again. So the
import is where it is asked about, once: ``code/`` is copied with the rest, and before
the wizard `domyn setup` lists every file the project would run (`ProjectImport.code`,
from `export.executed_references`, as the project's own copies, so what is checked is
what runs), warns that they run and must be checked, and asks. On a no, or with no
terminal to ask on, the import is aborted and the project removed. A third answer
imports the rest (`ProjectImport.drop_code`): every tool and hook that runs code is
left out, with a tool a hook of that kind was shaping, and a browser program key, so
the browser uses its default; the copies under ``code/`` nothing names any more are
deleted.

**The memory setting is imported, the memories are not.** An export keeps each
agent's ``memory_manager``, its file named ``${DOMYN_PROJECT_DIR}/…`` or as the global
``~/.domyn/memory.md`` (`export._export_memory_manager`), and the files it only reads
(``read_only_sources``) the same way, so the wizard's memory question opens on the exported
choice and can change it. A project memory starts empty here, and the global one is
this machine's own. A ``memory.md`` in the export is not copied
(`is_private`), and a memory file anywhere else is refused like any outside path.

Everything else at the export's top — ``instructions/``, and any file a skill shares
from there — is copied as it is, so the config's paths into it stay true. Hidden entries,
links and the files a domyn home keeps for its owner alone (`is_private`) are not,
nor the session's working state at the top (`StateFolders`).
"""

import contextlib
import functools
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel, Field

from domyn.agents.core.links import is_link
from domyn.agents.interfaces.cli.config import (
    CONFIG_FILENAME,
    read_raw_config,
)
from domyn.agents.interfaces.cli.export import (
    CODE_DIR,
    INFO_FILENAME,
    INFO_VERSION_KEY,
    CodeReference,
    PrivatePlaces,
    executed_references,
    external_files_outside,
    installed_version,
    is_private,
    paths_outside_project,
)
from domyn.agents.tools.builtin.session import PROJECT_DIR_VAR, StateFolders


class ProjectImportError(Exception):
    """The export cannot be imported; nothing was written."""


class ProjectImport(BaseModel):
    source: Path
    """The export's folder, resolved."""
    config: dict[str, Any]
    """Its configuration, as exported: its paths name the project's files with
    ``${DOMYN_PROJECT_DIR}``, which the copy keeps true."""
    copied: list[str] = Field(default_factory=list)
    """The top-level entries copied, by name, the same in the project as in the export."""
    code: list[str] = Field(default_factory=list)
    """What in the export's configuration runs code of its own (`executed_references`),
    as ``tool 'name' code`` or ``tool bundle 'name' browser.binary``: the import goes
    on only when the user accepts it."""
    info: dict[str, str] = Field(default_factory=dict)
    """What the export's ``.info`` records (`export.export_info`), every value
    as text; empty when it has none (an export older than the file, or edited)."""

    def drop_code(self, project: Path) -> list[str]:
        """Leave out of the project everything that runs code of its own, and return
        what was left out, one line each.

        A top-level hook that runs a file goes, and so does its name from every agent;
        a tool that runs a file goes, and so does one with a hook that does (written in
        its ``hooks`` or named there), since that hook shapes its calls, its results or
        whether it is approved, and the tool without it is not the tool the export
        describes; its name goes from every agent. A browser ``executable_path`` or
        ``binary`` goes, so the browser tools use their default program. The config in
        ``project`` is written again, and the copies under ``code/`` that a dropped
        entry named are deleted: nothing names them any more."""
        config = self.config
        refs = executed_references(config)
        hooks = config.get("hooks") or []
        code_hooks = {int(ref.keys[1]) for ref in refs if ref.keys[0] == "hooks"}
        dropped_hooks = {_name_of(hooks[i]) for i in code_hooks}
        if "hooks" in config:
            config["hooks"] = [h for i, h in enumerate(hooks) if i not in code_hooks]

        said: list[str] = []
        dropped_tools: set[str] = set()
        kept_tools: list[Any] = []
        for i, entry in enumerate(config.get("tools") or []):
            reason = _why_tool_runs_code(i, entry, refs, dropped_hooks)
            if reason is None:
                kept_tools.append(entry)
            else:
                dropped_tools.add(_name_of(entry))
                said.append(f"tool {_name_of(entry)!r}{reason}")
        if "tools" in config:
            config["tools"] = kept_tools
        said.extend(f"hook {name!r}" for name in sorted(dropped_hooks))

        for ref in refs:
            if ref.keys[0] == "tool_bundles":
                _, bundle, _, key = ref.keys
                del config["tool_bundles"][bundle]["browser"][key]
                said.append(f"{ref.where} (the browser tools use their default)")

        for agent in config.get("agents") or []:
            if not isinstance(agent, dict):
                continue
            for key, dropped in (("tools", dropped_tools), ("hooks", dropped_hooks)):
                if isinstance(agent.get(key), list):
                    agent[key] = [x for x in agent[key] if _name_of(x) not in dropped]
        (project / CONFIG_FILENAME).write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        _delete_code_copies(project, [ref.written for ref in refs])
        self.code = []
        return said

    @property
    def exported_with(self) -> str | None:
        """The version of domyn that made the export, ``None`` when not recorded."""
        return self.info.get(INFO_VERSION_KEY) or None

    def version_warning(self) -> str | None:
        """What to tell the user when the export was made by another version of
        domyn than the one importing it, or does not say which; else ``None``."""
        running = installed_version()
        if self.exported_with is None:
            return (
                f"{self.source} does not say which version of domyn exported it "
                f"(no {INFO_VERSION_KEY} in {INFO_FILENAME}); this is {running}. Its "
                "configuration and built-in skills may not match what this version expects."
            )
        if self.exported_with != running:
            when = f" on {self.info['exported_at']}" if self.info.get("exported_at") else ""
            return (
                f"{self.source} was exported with domyn {self.exported_with}{when}; "
                f"this is {running}. Its configuration and built-in skills are as that "
                "version wrote them, and may not match what this one expects."
            )
        return None


def _name_of(entry: Any) -> str:
    """A tool or hook as an agent or a tool names it: the name, or the entry's own."""
    return str(entry.get("name")) if isinstance(entry, dict) else str(entry)


def _why_tool_runs_code(
    index: int, entry: Any, refs: list[CodeReference], dropped_hooks: set[str]
) -> str | None:
    """Why the tool at ``index`` runs code, as the end of a line, or ``None``."""
    for ref in refs:
        if ref.keys[:2] != ("tools", index):
            continue
        if ref.keys[2] == "hooks":
            hook = entry["hooks"][ref.keys[3]]
            return f", whose hook {_name_of(hook)!r} runs code"
        return ""
    hooks = entry.get("hooks") if isinstance(entry, dict) else None
    for hook in hooks if isinstance(hooks, list) else []:
        if isinstance(hook, str) and hook in dropped_hooks:
            return f", whose hook {hook!r} runs code"
    return None


def _delete_code_copies(project: Path, written: list[Any]) -> None:
    """Delete the files under the project's ``code/`` that ``written`` names, as
    ``${DOMYN_PROJECT_DIR}/code/…``, and the folder when it is left empty. Anything
    else is left where it is: a file in a skill's folder belongs to the skill."""
    folder = project / CODE_DIR
    if is_link(folder) or not folder.is_dir():
        return
    prefix = f"${{{PROJECT_DIR_VAR}}}/"
    for value in written:
        if not isinstance(value, str) or not value.startswith(prefix):
            continue
        relative = PurePosixPath(value.removeprefix(prefix))
        if (
            relative.parts[:1] != (CODE_DIR,)
            or ".." in relative.parts
            or "$" in value[len(prefix) :]
        ):
            continue
        path = project.joinpath(*relative.parts)
        if not is_link(path) and path.is_file():
            path.unlink()
    with contextlib.suppress(OSError):
        folder.rmdir()  # only when empty


def import_project(source: Path, project: Path) -> ProjectImport:
    """Copy the export at ``source`` into the new project folder ``project``, and
    return its configuration as the wizard's starting point.

    ``project`` must not exist, or be an empty folder: an import starts a project, it
    does not merge into one. It is built beside itself and moved into place, so a
    failure leaves nothing behind.
    """
    source = source.expanduser().resolve()
    project = project.expanduser().absolute()
    raw = _read_export(source)
    places = PrivatePlaces.now()
    if outside := paths_outside_project(raw) + external_files_outside(
        skill_files_in(source, places)
    ):
        # An export can be edited after it is made: a path out of the project would
        # have this machine read, run or write what the export's author chose.
        raise ProjectImportError(
            f"{source} names paths outside itself, which would be read on this machine:\n"
            + "".join(f"  - {line}\n" for line in outside)
            + "Nothing was imported. An export made by `domyn export` names none."
        )
    if project.resolve() == source:
        raise ProjectImportError(
            f"{source} is already a project, the one being imported. To use it where it "
            f"is, run `domyn run --project {source}`; to change its settings, run "
            f"`domyn setup --project {source}`."
        )
    if project.exists() and (not project.is_dir() or any(project.iterdir())):
        raise ProjectImportError(
            f"{project} already exists and is not an empty folder. Choose another name "
            "with --project <name>, or remove that folder first."
        )

    plan = _copy_plan(source, places)

    project.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{project.name}.", dir=project.parent))
    try:
        for origin in plan:
            target = staging / origin.name
            if origin.is_dir():
                shutil.copytree(origin, target, ignore=functools.partial(_ignore, places=places))
            else:
                shutil.copy2(origin, target)
        if project.exists():
            project.rmdir()
        staging.rename(project)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return ProjectImport(
        source=source,
        config=raw,
        info=_read_info(source),
        copied=[origin.name for origin in plan],
        code=[ref.where for ref in executed_references(raw)],
    )


def _read_export(source: Path) -> dict[str, Any]:
    if not source.is_dir():
        raise ProjectImportError(
            f"{source} is not a folder. Give the folder that `domyn export` created."
        )
    raw = read_raw_config(source / CONFIG_FILENAME)
    if raw is None:
        raise ProjectImportError(
            f"{source} has no readable {CONFIG_FILENAME}. Is it a folder created by `domyn export`?"
        )
    return raw


def _read_info(source: Path) -> dict[str, str]:
    """The export's ``.info``, every plain value as text; empty when the file is
    missing or unreadable. Anything but a mapping of plain values is ignored, as the
    file can be edited like the rest of the export."""
    try:
        raw = yaml.safe_load((source / INFO_FILENAME).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in raw.items()
        if isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value)
    }


def _copy_plan(source: Path, places: PrivatePlaces) -> list[Path]:
    """The export's top-level entries to copy, each to the same name in the project."""
    plan: list[Path] = []
    for child in sorted(source.iterdir()):
        # `code/` is copied: what the export's tools and hooks run is asked about, in
        # the project, before the wizard, and the import aborted on a no.
        # The manifest describes the export, not the project made from it. The
        # session's working state is no export's (`domyn export` writes none): one
        # put there by hand, or a project folder imported as an export, would bring
        # in another session's environments and logs.
        if child.name in (
            CONFIG_FILENAME,
            INFO_FILENAME,
            *StateFolders,
        ) or _left_behind(child, places):
            continue
        plan.append(child)
    return plan


def skill_files_in(
    source: Path, places: PrivatePlaces | None = None
) -> list[tuple[PurePosixPath, Path]]:
    """Every ``.md`` in the folder ``source`` but hidden ones, links and what is below
    them, with its place in it, for `external_files_outside`. In an export, a skill's
    place is its place in the project imported from it. A file that is not a skill
    declares no ``external_files``. ``places`` defaults to `PrivatePlaces.now`."""
    places = places or PrivatePlaces.now()
    return [
        (PurePosixPath(path.relative_to(source).as_posix()), path)
        for path in sorted(source.rglob("*.md"))
        if path.is_file()
        and not any(
            _left_behind(source.joinpath(*path.relative_to(source).parts[: i + 1]), places)
            for i in range(len(path.relative_to(source).parts))
        )
    ]


def _left_behind(path: Path, places: PrivatePlaces) -> bool:
    return path.name.startswith(".") or is_link(path) or is_private(path, places)


def _ignore(directory: str, names: list[str], *, places: PrivatePlaces) -> set[str]:
    """What `shutil.copytree` leaves out below a copied folder: what `_left_behind`
    does at the top, and bytecode."""
    return {
        name
        for name in names
        if name == "__pycache__"
        or name.endswith(".pyc")
        or _left_behind(Path(directory) / name, places)
    }
