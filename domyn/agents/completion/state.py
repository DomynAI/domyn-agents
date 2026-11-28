"""What a run handed in, and what "the work changed" means.

A run that ends because the model stopped talking is a run nobody checked. The
gate in :mod:`domyn.agents.completion.gate` can refuse that ending only if there
is something to check, and the cheapest honest check needs no knowledge of the
project: did this run change the tree at all, is there a checklist, is there
evidence. Git answers the first when the workspace is a repository; anywhere
else a fingerprint of the files does.

The record is written under ``.domyn/completion/`` inside the workspace, beside
the checklist the model keeps, so both survive the process and a reader (the
gate, a benchmark's scorer, a person) sees the same files the run saw.
"""

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

COMPLETION_DIR = ".domyn/completion"
"""Where the run keeps its checklist and its submission, inside the workspace."""

CHECKLIST_NAME = "checklist.md"
SUBMISSION_NAME = "submission.json"

_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".domyn",
    "__pycache__",
    ".venv",
    "node_modules",
    ".mypy_cache",
}

_MAX_FILES = 50_000
"""Above this, the folder is not the workspace the work happens in but a parent of it."""

_OWN_PREFIX = ".domyn/"
"""The run's own bookkeeping. A checklist is paperwork, not work on the task."""


class SubmissionRefusedError(Exception):
    """The submission does not meet the conditions, and the message says which."""


def _git(directory: Path, *args: str) -> str | None:
    """Run one git command there, or return None when git cannot answer."""
    try:
        done = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return done.stdout


def _git_changes(directory: Path) -> list[str] | None:
    """The paths git reports as changed, or None when this is not a repository.

    ``--untracked-files=all`` because a new file is a change: a run that only
    created files has done work, and the default porcelain output would hide it
    behind the directory it sits in.
    """
    if (_git(directory, "rev-parse", "--is-inside-work-tree") or "").strip() != "true":
        return None
    out = _git(directory, "status", "--porcelain", "--untracked-files=all")
    if out is None:
        return None
    paths: list[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        # "XY path" and "XY old -> new": the status is two columns, then a space.
        rest = line[3:] if len(line) > 3 else ""
        if " -> " in rest:
            rest = rest.split(" -> ", 1)[1]
        paths.append(rest.strip().strip('"'))
    return sorted(set(paths))


def _fingerprint(directory: Path) -> dict[str, tuple[int, int]]:
    """Every file's size and modification time, for a workspace git does not track."""
    seen: dict[str, tuple[int, int]] = {}
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for name in files:
            path = Path(root, name)
            try:
                stat = path.stat()
            except OSError:
                continue
            seen[str(path.relative_to(directory))] = (stat.st_size, stat.st_mtime_ns)
            if len(seen) > _MAX_FILES:
                raise ValueError(
                    f"{directory} holds more than {_MAX_FILES} files: give the completion "
                    "state the folder the work happens in, not a parent of it"
                )
    return seen


@dataclass
class Submission:
    """What a run handed in: why, on what evidence, and against which checklist."""

    reason: str
    evidence: str
    checklist_satisfied: bool
    changed: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "evidence": self.evidence,
            "checklist_satisfied": self.checklist_satisfied,
            "changed": list(self.changed),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Submission":
        return cls(
            reason=str(raw.get("reason", "")),
            evidence=str(raw.get("evidence", "")),
            checklist_satisfied=bool(raw.get("checklist_satisfied", False)),
            changed=[str(p) for p in raw.get("changed", [])],
            created_at=float(raw.get("created_at", 0.0)),
        )


class CompletionState:
    """One run's completion record: the baseline, the checklist, the submission.

    Built once per run, before the agent starts, because the baseline is only
    meaningful if it is taken before any work happens.
    """

    def __init__(self, directory: str | os.PathLike[str], *, checklist: str = CHECKLIST_NAME):
        self.directory = Path(directory).resolve()
        self.checklist_name = checklist
        self.nudges = 0
        self._submission: Submission | None = None
        self._git_baseline = _git_changes(self.directory)
        self._file_baseline = (
            None if self._git_baseline is not None else _fingerprint(self.directory)
        )

    # -- what changed ------------------------------------------------------

    def changed_paths(self) -> list[str]:
        """Paths this run created or modified, relative to the workspace root."""
        if self._git_baseline is not None:
            now = _git_changes(self.directory) or []
            changed = set(now) - set(self._git_baseline)
        else:
            now = _fingerprint(self.directory)
            baseline = self._file_baseline or {}
            changed = {p for p, stamp in now.items() if baseline.get(p) != stamp}
        return sorted(p for p in changed if not p.startswith(_OWN_PREFIX))

    # -- the checklist -----------------------------------------------------

    @property
    def completion_dir(self) -> Path:
        return self.directory / COMPLETION_DIR

    @property
    def checklist_path(self) -> Path:
        return self.completion_dir / self.checklist_name

    @property
    def submission_path(self) -> Path:
        return self.completion_dir / SUBMISSION_NAME

    def unchecked_items(self) -> list[str]:
        """The checklist lines still marked ``[ ]``."""
        try:
            text = self.checklist_path.read_text(encoding="utf-8")
        except OSError:
            return []
        return [line.strip() for line in text.splitlines() if line.strip().startswith("- [ ]")]

    # -- the submission ----------------------------------------------------

    @property
    def submitted(self) -> bool:
        return self._submission is not None

    @property
    def submission(self) -> Submission | None:
        return self._submission

    def findings(self) -> list[str]:
        """What is missing, in the words the model is told.

        Facts only: each one is something the run could have checked itself,
        and none of them says what to do about it.
        """
        missing: list[str] = []
        changed = self.changed_paths()
        if not changed:
            missing.append(
                "the tree is unchanged since the run started: no file was created or modified"
            )
        if not self.checklist_path.exists():
            missing.append(f"there is no checklist at {COMPLETION_DIR}/{self.checklist_name}")
        elif not self.checklist_path.read_text(encoding="utf-8").strip():
            missing.append(f"the checklist at {COMPLETION_DIR}/{self.checklist_name} is empty")
        return missing

    def submit(self, reason: str, evidence: str, checklist_satisfied: bool = True) -> Submission:
        """Record the submission, or refuse it with the reason why.

        Raises:
            SubmissionRefusedError: the run has nothing to hand in.
        """
        if not reason.strip():
            raise SubmissionRefusedError("the reason is empty: say what was done, in one line")
        if not evidence.strip():
            raise SubmissionRefusedError(
                "the evidence is empty: name the command you ran and what it printed"
            )
        missing = self.findings()
        if missing:
            raise SubmissionRefusedError("; ".join(missing))
        unchecked = self.unchecked_items()
        if unchecked and checklist_satisfied:
            raise SubmissionRefusedError(
                "the checklist still has unchecked items: " + "; ".join(unchecked[:5])
            )
        submission = Submission(
            reason=reason.strip(),
            evidence=evidence.strip(),
            checklist_satisfied=bool(checklist_satisfied),
            changed=self.changed_paths(),
        )
        self.completion_dir.mkdir(parents=True, exist_ok=True)
        self.submission_path.write_text(
            json.dumps(submission.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        self._submission = submission
        return submission


def read_submission(directory: str | os.PathLike[str]) -> Submission | None:
    """The submission recorded in *directory*, for a reader in another process."""
    path = Path(directory).resolve() / COMPLETION_DIR / SUBMISSION_NAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return Submission.from_dict(raw) if isinstance(raw, dict) else None
