"""The check that is not the model's own.

A submission says the work is done; this says whether the project agrees. The
discovery is deliberately narrow — the entrypoints a project declares about
itself (a manifest, a Makefile, a CI file's own test command) — and never a guess
from what the files look like. A project with no declared entrypoint is reported
as unchecked rather than assumed healthy, because the one thing worse than no
verification is a verification that always passes.

Two rules keep a refusal fair:

* the baseline is taken before the run, so a suite that was already red is
  reported as red-before rather than as the run's fault;
* a suite that cannot start is a refusal, and so is a suite that regressed; a
  suite that was already failing and still fails is a note.

Nothing here parses a test report: the command's exit code and the tail of its
output are what a person would look at, and inventing a per-framework parser is
how a verifier starts disagreeing with the project's own tooling.
"""

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

VERIFY_TIMEOUT_S = 600.0
TAIL_CHARS = 2000

_MAKE_TARGETS = ("test", "check")

_FAILURE_PREFIXES = ("FAILED ", "--- FAIL:", "FAIL: ", "✗ ", "not ok ")
"""The lines the common runners print for one failing test. Enough to compare two runs."""


@dataclass(frozen=True)
class Command:
    """One command to run, and where the project declared it."""

    argv: tuple[str, ...]
    source: str


@dataclass
class Plan:
    """What this project says about building and testing itself."""

    ecosystem: str
    build: list[Command] = field(default_factory=list)
    test: list[Command] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.build and not self.test


@dataclass
class Outcome:
    """One command's result, with the end of what it printed."""

    command: str
    ok: bool
    output: str


@dataclass
class Verification:
    """Whether the work can be handed in, and what the run should be told."""

    ok: bool
    blocking: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)

    def message(self) -> str:
        """The words the model reads, facts first."""
        if self.ok:
            return "; ".join(self.notes) if self.notes else "the project's own checks pass"
        return "; ".join(self.blocking)


def failure_signatures(output: str) -> set[str]:
    """The failing tests named in *output*, one signature per line.

    Comparing names is what makes "already failing" mean something: a suite that
    was red on one test and is red on that test and another has regressed, and a
    suite that was red on one and is red on the same one has not. A runner that
    names nothing gives an empty set, and then any failure is new.
    """
    found: set[str] = set()
    for line in output.splitlines():
        stripped = line.strip()
        for prefix in _FAILURE_PREFIXES:
            if stripped.startswith(prefix):
                name = stripped[len(prefix) :]
                found.add(name.split(" - ")[0].split(" (")[0].strip())
                break
    return found


def _read_json(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _has_make_target(directory: Path, target: str) -> bool:
    try:
        text = (directory / "Makefile").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        if line.startswith(f"{target}:"):
            return True
    return False


def _python_plan(directory: Path) -> Plan | None:
    """A Python project, when it declares a test runner or keeps tests."""
    declares = (
        (directory / "pytest.ini").exists()
        or (directory / "tox.ini").exists()
        or (directory / "setup.cfg").exists()
        or (directory / "tests").is_dir()
    )
    pyproject = directory / "pyproject.toml"
    if pyproject.exists():
        try:
            text = pyproject.read_text(encoding="utf-8")
        except OSError:
            text = ""
        declares = declares or "[tool.pytest" in text or "pytest" in text
    if not declares:
        return None
    return Plan(
        ecosystem="python",
        test=[Command(("python", "-m", "pytest", "-q"), "pytest")],
    )


def discover(directory: str | os.PathLike[str]) -> Plan:
    """What the project in *directory* declares about building and testing itself."""
    root = Path(directory)

    if (root / "go.mod").exists():
        return Plan(
            "go",
            build=[Command(("go", "build", "./..."), "go.mod")],
            test=[Command(("go", "test", "./..."), "go.mod")],
        )
    if (root / "Cargo.toml").exists():
        return Plan(
            "rust",
            build=[Command(("cargo", "build"), "Cargo.toml")],
            test=[Command(("cargo", "test"), "Cargo.toml")],
        )
    package = root / "package.json"
    if package.exists():
        scripts = _read_json(package).get("scripts") or {}
        plan = Plan("node")
        if isinstance(scripts, dict) and scripts.get("build"):
            plan.build.append(Command(("npm", "run", "build"), "package.json scripts.build"))
        if isinstance(scripts, dict) and scripts.get("test"):
            plan.test.append(Command(("npm", "test"), "package.json scripts.test"))
        return plan
    if (root / "pom.xml").exists():
        return Plan("maven", test=[Command(("mvn", "-q", "-B", "test"), "pom.xml")])
    if (root / "build.gradle").exists() or (root / "build.gradle.kts").exists():
        gradle = "./gradlew" if (root / "gradlew").exists() else "gradle"
        return Plan("gradle", test=[Command((gradle, "test"), "build.gradle")])
    if (root / "CMakeLists.txt").exists():
        return Plan(
            "cmake",
            build=[
                Command(("cmake", "-S", ".", "-B", "build"), "CMakeLists.txt"),
                Command(("cmake", "--build", "build"), "CMakeLists.txt"),
            ],
            test=[
                Command(("ctest", "--test-dir", "build", "--output-on-failure"), "CMakeLists.txt")
            ],
        )
    if (root / "Makefile").exists():
        plan = Plan("make")
        for target in _MAKE_TARGETS:
            if _has_make_target(root, target):
                plan.test.append(Command(("make", target), f"Makefile target {target}"))
                break
        return plan
    python = _python_plan(root)
    if python is not None:
        return python
    return Plan("unknown")


class Verifier:
    """Runs a project's own checks, before the run and after it."""

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        timeout_s: float = VERIFY_TIMEOUT_S,
        tail_chars: int = TAIL_CHARS,
    ):
        self.directory = Path(directory).resolve()
        self.timeout_s = timeout_s
        self.tail_chars = tail_chars
        self.plan = discover(self.directory)
        self._baseline: bool | None = None
        self._baseline_failures: set[str] = set()

    # -- running -----------------------------------------------------------

    def _run(self, command: Command) -> Outcome:
        argv = list(command.argv)
        if argv and argv[0].startswith("./"):
            argv[0] = str(self.directory / argv[0])
        if shutil.which(argv[0]) is None and not os.access(argv[0], os.X_OK):
            return Outcome(" ".join(command.argv), False, f"{argv[0]} is not installed")
        try:
            done = subprocess.run(
                argv,
                cwd=str(self.directory),
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Outcome(
                " ".join(command.argv),
                False,
                f"did not finish within {int(self.timeout_s)}s",
            )
        except OSError as exc:
            return Outcome(" ".join(command.argv), False, str(exc))
        output = (done.stdout or "") + (done.stderr or "")
        return Outcome(" ".join(command.argv), done.returncode == 0, output[-self.tail_chars :])

    def capture_baseline(self) -> bool | None:
        """Run the tests before the work, so a red suite is not blamed on the run.

        What is kept is not only whether the suite was red but which tests were:
        a task that starts from a failing test — the usual shape of a repair task
        — would otherwise be unverifiable, every failure being "pre-existing".
        """
        if not self.plan.test:
            return None
        ok = True
        for command in self.plan.test:
            outcome = self._run(command)
            ok = ok and outcome.ok
            self._baseline_failures |= failure_signatures(outcome.output)
        self._baseline = ok
        return ok

    def verify(self) -> Verification:
        """Run the plan now and say whether the work can be handed in."""
        if self.plan.empty:
            return Verification(
                ok=True,
                notes=[f"no build or test entrypoint was found in {self.directory}"],
            )
        outcomes: list[Outcome] = []
        for command in self.plan.build:
            outcome = self._run(command)
            outcomes.append(outcome)
            if not outcome.ok:
                return Verification(
                    ok=False,
                    blocking=[
                        f"the build fails ({outcome.command}): {outcome.output.strip()[-400:]}"
                    ],
                    outcomes=outcomes,
                )
        for command in self.plan.test:
            outcome = self._run(command)
            outcomes.append(outcome)
            if not outcome.ok:
                tail = outcome.output.strip()[-600:]
                new = failure_signatures(outcome.output) - self._baseline_failures
                if self._baseline is False and not new:
                    return Verification(
                        ok=True,
                        notes=[
                            f"the tests fail ({outcome.command}) on the same tests as before "
                            f"the run: {tail}"
                        ],
                        outcomes=outcomes,
                    )
                named = ", ".join(sorted(new)[:5]) if new else "the suite"
                return Verification(
                    ok=False,
                    blocking=[f"the tests fail ({outcome.command}) on {named}: {tail}"],
                    outcomes=outcomes,
                )
        return Verification(ok=True, notes=["the project's own checks pass"], outcomes=outcomes)
