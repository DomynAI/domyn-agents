"""``domyn run-headless``: one task, carried out to the end with nobody to answer and no
follow-up, then exit.

For running domyn as a harness: in a container, in CI, on a benchmark. It needs no
``domyn setup`` and reads nothing a setup left: not ``~/.domyn/config.yaml``, its
credentials, approvals, remembered settings or history. Its whole configuration is
built from the command line into a folder of its own
(``--state-dir``, a new temporary folder by default), which is used as a project
(`use_project`), so every file the session reads or writes is there.

The endpoint is named on the command line, never guessed from the environment: an
OpenAI-compatible ``--model_url``, the ``--model_name`` it serves, and ``--api-key-env``, the
variable holding its key (none is sent without it). No ``OPENAI_*`` variable is read, so
one left in the environment for some other tool cannot point the session elsewhere. The
model's limits are options of their own (``--context-window``, ``--max-tokens``), and so
is its reasoning effort (``--reasoning-effort``). Its default, ``default``, sends none:
the endpoint's own applies, so an endpoint that refuses the field still works.

What differs from an interactive session, because nobody answers:

* **Auto-approve is on** for every tool call. The hardline rules still apply.
* **One task, then a review.** The task is the only message the user writes. When the
  agent ends its turn, `REVIEW_PROMPT` asks it once (``--review-turns``) to check its work
  against the task sentence by sentence and fix what falls short; the session ends when
  that turn ends, without reading the input.
* **A clock, when given one** (``--time-budget``, seconds from the start): the agent is
  told at half time how much is left, and when the time kept for landing the work begins
  (`time_plan`) to start nothing new and leave the work in place; a review turn that would
  start too late to finish is not started.
* **Standing instructions** say so (`DEFAULT_INSTRUCTIONS`): work alone, do the work,
  do not ask. Given inline, so no file is needed; ``--instructions`` replaces them.
* **No step cap** to speak of (``--max-iterations``, 1000 by default against the
  planner's 25), and no temperature unless one is given: the server's default.

``--config <file>`` runs a configuration file instead (the format of
``~/.domyn/config.yaml``), as written: it is copied unchanged into the state folder as
its ``config.yaml``, the options that build the configuration (`BUILD_OPTIONS`) are
refused with it, and the session still behaves as above, the standing instructions
aside, which are the file's. ``${DOMYN_PROJECT_DIR}`` in it is the state folder. Its
``${VAR}`` references are read from the environment, a ``.env`` and
``~/.domyn/credentials``: the file names the variables it uses, so a key loaded for some
other tool cannot reach it unasked.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer
import yaml

from domyn.agents.cli.commands.run.command import (
    SessionOptions,
    configure_session_agent,
    console,
    resolve_agent_from_file,
    start_session,
)
from domyn.agents.completion import (
    COMPLETION_DIR,
    CompletionState,
    Verifier,
    read_submission,
    submit_tool,
)
from domyn.agents.completion import (
    completion_gate as build_completion_gate,
)
from domyn.agents.completion import (
    loop_guard as build_loop_guard,
)
from domyn.agents.interfaces.cli import Theme
from domyn.agents.interfaces.cli.config import (
    CLI_DEFAULT_PROVIDER_NAME,
    CLI_DEFAULT_TOOL_BUNDLE_NAME,
    CLI_PLANNER,
    CONFIG_FILENAME,
    config_path,
    drop_credentials_from_environment,
    use_project,
    vllm_chat_url,
)

DEFAULT_INSTRUCTIONS = """\
# Working on your own

You are working alone in a Linux environment, with a shell and file tools. The message you were
given is a task to carry out, not a question to answer: nobody will read a plan or reply to a
question, and the session ends when you stop.

- **Do the work yourself.** Run the commands, write and edit the files, start the services. Do not
  describe steps for someone else to follow, and do not offer to do something: do it.
- **Do not ask questions.** When something is unclear, choose the most reasonable reading of the
  request, act on it, and say in one line what you assumed.
- **Get what you need.** Install missing tools and packages, create missing folders, and fix errors
  you run into on the way rather than stopping at them.
- **Follow the request exactly.** Use the file names, paths, function and command names, ports,
  formats and output wording it asks for, as written. A relative path in the request is relative to
  the folder you start in.
- **Decide from what is written.** When two readings are possible, settle it from the request, the
  files and the data, never from a guess about how the work will be graded or what its author
  probably meant. A reading you worked out from the written sources is not abandoned for a hunch.
- **Do not look for the answer.** Do not search the machine or the internet for this task's tests,
  grader, reference solution or published answer. Solve the task as stated.
- **Keep it reversible.** Do only the destructive operations the request asks for. Before one
  that cannot be undone (rewriting git history, `git reset --hard`, deleting data, opening a
  database whose journal or WAL holds the data), copy what it would destroy. Do not commit or create
  branches unless the request asks you to.
- **Check your work the way it will be checked.** Run what you built and confirm it does what was
  asked, through the interface the request names: the command, the program, the service, the
  library's real classes, on the real input. Read back the files you produced. Use the system's own
  interpreter and tools, as whoever checks it will. When a project has tests, run them before and
  after your change, and leave the ones that passed passing. Take the expected values from the
  request and its inputs, never from your own output: a check that can only agree with your work
  proves nothing. If a check fails, fix it and check again.
- **Leave it working.** A server that has to keep running stays running when you finish; files go
  where the request says they go. Scratch files go in `/tmp`, not in the project.

## When the work is done, stop

- **The request is the whole job.** When every requirement in it is met, and each one shown by a
  check you ran, you are finished.
- **Do not do more than was asked.** No optimizations, refactors, extra tests, hardening or
  improvements of what already meets a requirement. A margin that satisfies the requirement is
  satisfied. If you notice something worth doing that was not asked for, mention it in one line
  instead of doing it.
- **Finish with a short summary**: what you did, and for each requirement the check that shows it.
"""
"""The standing instructions of a `domyn run-headless` session, unless ``--instructions`` gives others.

What the built-in prompts of other coding agents run without a user say, and what a session with
nobody to answer needs: without them a model tends to describe the steps and offer to
carry them out, and the session ends on the offer.

The rest answers what Terminal-Bench 2.1 and DeepSWE trials of domyn showed. Of 56 failures that
were not timeouts, 42 had the answer in hand: the model wrote the right reading down and dropped it
for a guess about the grader, or checked its work through an easier interface than the grader's
(its own Python instead of ``fasttext test``, string checks instead of the browser already
installed), or rewrote git history the task never asked to touch. Others read the task's tests or
reference solution. Without a stop rule the model went on past done: on ``git-multibranch`` 69 of 88
calls tuned a hook already ten times inside its limit, and the trial timed out; with the "When the
work is done, stop" lines the same task took half the calls and time, and passed. "Each one shown by
a check you ran" is what keeps that rule from ending work on an impression."""

REVIEW_PROMPT = """\
Before you stop, check your work against the task as whoever grades it will.

Re-read the task message and every file it points to. Write the list of its requirements, one line
each, and nothing that is not in it. For each one give the check that shows it met: a command you
ran and what it printed. A check counts only if it would fail without your work and goes through
the interface the task names: its command, program, service or real library classes, on the real
input, with the system's own interpreter. Read back the files you produced rather than trusting what
you meant to write.

Where you settled a doubt by assumption, check it again against what is written: a reading worked
out from the task and its files outranks a guess about how it will be graded. A value close to a
limit the task sets is not met: leave a margin. Run the project's tests if it has any, and check
that you changed nothing the task did not ask for (with `git status` in a repository).

Fix whatever falls short and run its check again. Do not start work that is not on the list.
The review checks the work; it does not widen it. Do not take an irreversible step here that the
work did not take (rewriting history, deleting or regenerating data), and do not undo a choice
the work made unless a check shows it wrong. Remove scratch files you left in the project. If the
task asks for a last step (a commit, a report) and this review changed anything, take that step
again, so the fix is in what gets graded. End with what this review changed, or "No changes" if
everything already held.
"""
"""What `domyn run-headless` sends as a user turn when the agent ends its turn on the task.

Models stop when a first version works, with most of their time left: on Terminal-Bench 2.1 the
median trial of domyn ended in 4.4 minutes against limits of 15 to 60, and 30 of 56 failures were a
requirement misread or checked through an easier interface than the grader's. Rules to the same end
in the standing instructions are read before tens of thousands of tokens of work; a turn that asks
for the check after the work does it with the work in front of it. On GLM-5.3-Flash a first version
of this turn took Terminal-Bench 2.1 from 67.4 to 70.1. The list is closed, so the review checks what
was asked and does not become a reason to keep working.

It does not widen the work either. On ``sanitize-git-repo`` the task's turn replaced the secrets in
the files and, following "Keep it reversible", left the git history alone; the review then read
"not present in the repository" as including the history and rewrote it, removing the commit the
grader compares against. A review that re-reads every sentence finds a wider reading of some
sentence, and an irreversible step taken on it cannot be checked back."""

START_FOLDER_NOTE = (
    "\nYou start in `{folder}`: commands run there, and relative paths are read from there.\n"
)
"""Added to `DEFAULT_INSTRUCTIONS` with the folder `domyn run-headless` was started in."""

DEFAULT_REVIEW_TURNS = 1

LANDING_SHARE = 2 / 15
"""The share of ``--time-budget`` kept at its end for landing the work, within
`LANDING_MIN_SECONDS` and `LANDING_MAX_SECONDS`."""
LANDING_MIN_SECONDS = 45.0
LANDING_MAX_SECONDS = 720.0


def _duration_words(seconds: float) -> str:
    """``seconds`` as a person says it: "40 seconds", "1 minute", "12 minutes"."""
    if seconds < 90:
        return f"{round(seconds)} seconds"
    minutes = round(seconds / 60)
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


@dataclass(frozen=True)
class TimePlan:
    """What `domyn run-headless` does with a time budget, in ``time.monotonic()`` terms.

    ``messages`` go into the running turn when their time comes (`Repl`'s
    ``timed_messages``): one at half time saying how much is left, and one when the
    landing reserve begins, saying to start nothing new and leave the work in place.
    ``follow_ups_until`` is when the review turn is no longer started: twice the
    reserve before the end, so a review that starts has room to finish."""

    messages: tuple[tuple[float, str], ...]
    follow_ups_until: float


def time_plan(budget: float, started: float, *, ending: str = "end your turn") -> TimePlan:
    """The `TimePlan` of ``budget`` seconds counted from ``started`` (``time.monotonic()``).

    The reserve is codeaf's: 2/15 of the budget, at least 45 seconds and at most 12
    minutes. Whatever the harness running domyn does at the deadline (a benchmark kills
    the agent and grades what is on disk), work cut off mid-change is the worst
    outcome, and the model cannot see the clock unless it is told. ``ending`` is how the
    run ends, as the landing message names it: "submit" under ``--completion-gate``."""
    reserve = min(max(budget * LANDING_SHARE, LANDING_MIN_SECONDS), LANDING_MAX_SECONDS)
    reserve = min(reserve, budget / 2)
    total = _duration_words(budget)
    half = (
        started + budget / 2,
        f"Time check: half of the {total} this session has are gone, about "
        f"{_duration_words(budget / 2)} remain. The session is stopped when they run out, "
        "and what is on disk then is what counts.",
    )
    landing = (
        started + budget - reserve,
        f"About {_duration_words(reserve)} remain before this session is stopped. Start "
        "nothing new. Make sure every file and service the task asks for is in place and "
        "working now, finish or undo what is half done, do now whatever the task asks for "
        f"at the end (a commit, a report), then {ending}.",
    )
    messages = (half, landing) if half[0] < landing[0] else (landing,)
    return TimePlan(messages=messages, follow_ups_until=started + budget - 2 * reserve)


_STOP_SECTION = "## When the work is done, stop"
_SUMMARY_LINE = "- **Finish with a short summary**"

COMPLETION_INSTRUCTIONS = (
    DEFAULT_INSTRUCTIONS[: DEFAULT_INSTRUCTIONS.index(_SUMMARY_LINE)].replace(
        "and the session ends when you stop.", "and the run ends when you submit."
    )
    + """\
- **Keep the checklist.** Write `.domyn/completion/checklist.md` with one `- [ ]` line per
  requirement in the request, and tick a line only when you have run the check that proves it.
- **Hand it in with `submit`.** The run ends when `submit` is accepted and by nothing else. It is
  refused while the tree is unchanged since the run started, while the checklist is missing or
  empty, and while the reason or the evidence is empty: fix what it names and submit again.
"""
)
"""The standing instructions of a `domyn run-headless --completion-gate` session.

`DEFAULT_INSTRUCTIONS` up to its ending, which the gate replaces: "Finish with a short summary"
is exactly the ending the gate refuses, so a run with nobody reading the summary ends on
evidence and a checklist, or it does not end at all."""

DEFAULT_MAX_ITERATIONS = 1000
BUILD_OPTIONS = {
    "base_url": "--model_url",
    "model": "--model_name",
    "api_key_env": "--api-key-env",
    "context_window": "--context-window",
    "max_tokens": "--max-tokens",
    "temperature": "--temperature",
    "reasoning_effort": "--reasoning-effort",
    "max_iterations": "--max-iterations",
    "instructions": "--instructions",
    "no_instructions": "--no-instructions",
    "workspace": "--workspace",
}
"""The options that build the configuration, by parameter name: refused with ``--config``,
whose file is run as written."""
NO_REASONING_EFFORT = "default"
"""The ``--reasoning-effort`` that sends no ``reasoning_effort`` at all, and its default:
the endpoint's own applies."""
AGENT_NAME = "Assistant"


def run_headless_config(
    *,
    model: str,
    url: str,
    api_key_env: str | None,
    context_window: int | None,
    max_tokens: int | None,
    temperature: float | None,
    reasoning_effort: str | None,
    max_iterations: int,
    instructions: str | None,
    workspace: str,
    extra_roots: list[str] | None = None,
) -> dict[str, Any]:
    """The ``config.yaml`` of a `domyn run-headless` session.

    ``None`` for ``context_window`` leaves it to the server (asked at session start,
    `apply_context_window`). ``max_tokens`` and ``temperature`` are always passed, so
    the provider's own defaults (0.7 and 2,000) are never merged in: ``None`` goes out
    as JSON ``null``, OpenAI's "unset", and the server's default applies. A
    ``reasoning_effort`` of ``None`` is not sent at all.

    The compactor is given no ``reserve_tokens``: it keeps room for the provider's
    reply ceiling (``max_reply_tokens``), which is ``max_tokens`` after
    ``max_tokens_share`` has lowered it, so a ``max_tokens`` as large as the window
    leaves the prompt half of it rather than the tenth floor; with no ``max_tokens``,
    its own default.
    """
    generation_params: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature}
    if reasoning_effort is not None:
        generation_params["reasoning_effort"] = reasoning_effort
    provider: dict[str, Any] = {
        "name": CLI_DEFAULT_PROVIDER_NAME,
        "type": "vllm",
        "url": vllm_chat_url(url),
        "model_name": model,
        "generation_params": generation_params,
    }
    if api_key_env is not None:
        # The variable's name, not its value: the key is never written to disk, and the
        # loader reads it from the environment (`interpolate_env_vars`).
        provider["api_key"] = f"${{{api_key_env}}}"
    if context_window is not None:
        provider["context_window"] = context_window

    compactor: dict[str, Any] = {"strategy": "two_phase"}

    agent: dict[str, Any] = {
        "name": AGENT_NAME,
        "description": "A general-purpose assistant",
        "instruction": "",
        "llm_provider": CLI_DEFAULT_PROVIDER_NAME,
        "planner_strategy": CLI_PLANNER,
        "stream": False,
        "tool_bundles": [CLI_DEFAULT_TOOL_BUNDLE_NAME],
    }
    if instructions:
        agent["standing_instructions"] = {"source": {"type": "memory", "agent": instructions}}

    return {
        "version": "1.0",
        "entrypoint": AGENT_NAME,
        "llm_providers": [provider],
        "planner_strategies": [
            {
                "name": CLI_PLANNER,
                "type": CLI_PLANNER,
                "max_iterations": max_iterations,
                "compactor": compactor,
                # A tool for handing a tool's output back to the user unchanged, with
                # 1,800 characters of system prompt about when to use it: nobody reads a
                # headless session's answer, and in 596 benchmark trials it was never
                # called, so it only took room and attention from the task.
                "forward_verbatim_enabled": False,
            }
        ],
        "agents": [agent],
        "tool_bundles": [
            {
                "name": CLI_DEFAULT_TOOL_BUNDLE_NAME,
                "bundles": ["files", "shell"],
                "workspace": workspace,
                "extra_roots": list(extra_roots or []),
                # Commands run where domyn runs: a harness's sandbox is the machine
                # or container it was started in.
                "backend": "local",
                # Commands see the environment domyn was started with, the task's.
                "isolate_environment": False,
                "allowed_env": [],
            }
        ],
    }


def _fail(message: str) -> typer.Exit:
    console.print(f"  {message}", highlight=False, markup=False, style="red")
    return typer.Exit(2)


def _read_task(prompt: str | None, prompt_file: Path | None) -> str:
    if prompt is not None and prompt_file is not None:
        raise _fail("Give the task as an argument or with --prompt-file, not both.")
    if prompt_file is not None:
        try:
            text = sys.stdin.read() if str(prompt_file) == "-" else prompt_file.read_text("utf-8")
        except OSError as exc:
            raise _fail(f"Cannot read the task from {prompt_file}: {exc}") from exc
    else:
        text = prompt or ""
    if not text.strip():
        raise _fail("No task: give it as an argument or with --prompt-file.")
    return text


EXIT_UNSUBMITTED = 3
"""A gated run that ended without handing anything in. Distinct from 0 and from 2."""


def report_submission(workspace: str | Path) -> int:
    """Say whether the run handed something in, and give the exit code that says it too.

    A gated run has two endings and a scorer has to be able to tell them apart
    without reading the workspace: `submitted: yes` and 0, or `submitted: no` and
    :data:`EXIT_UNSUBMITTED`.
    """
    submission = read_submission(workspace)
    if submission is None:
        typer.echo("submitted: no")
        typer.echo(f"  nothing was handed in: no {COMPLETION_DIR}/submission.json in {workspace}")
        return EXIT_UNSUBMITTED
    typer.echo("submitted: yes")
    typer.echo(f"  {len(submission.changed)} file(s) changed: {submission.reason}")
    return 0


def _read_instructions(
    instructions: Path | None, no_instructions: bool, *, completion_gate: bool = False
) -> str | None:
    if no_instructions:
        if instructions is not None:
            raise _fail("Give --instructions or --no-instructions, not both.")
        return None
    if instructions is None:
        return COMPLETION_INSTRUCTIONS if completion_gate else DEFAULT_INSTRUCTIONS
    try:
        return instructions.read_text("utf-8")
    except OSError as exc:
        raise _fail(f"Cannot read the instructions in {instructions}: {exc}") from exc


def _given(ctx: typer.Context, names: dict[str, str]) -> list[str]:
    """The options of ``names`` given on the command line, a default left alone excluded.

    By the source's name: Typer ships its own copy of Click, whose ``ParameterSource`` is
    not the ``click`` package's."""
    given = []
    for name, flag in names.items():
        source = ctx.get_parameter_source(name)
        if source is not None and source.name == "COMMANDLINE":
            given.append(flag)
    return given


def run_headless_command(
    ctx: typer.Context,
    prompt: str | None = typer.Argument(
        None, help="The task. Or --prompt-file, to keep it off the command line."
    ),
    prompt_file: Path | None = typer.Option(
        None,
        "--prompt-file",
        help=(
            "Read the task from this file ('-' for the standard input). Keeps it off the "
            "command line, where `pkill -f <word>` run by the agent would match domyn itself."
        ),
    ),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help=(
            "A configuration file to run as written (the format of ~/.domyn/config.yaml) "
            "instead of the built-in one. The options that build that one cannot be given "
            "with it."
        ),
    ),
    model: str | None = typer.Option(
        None,
        "--model_name",
        "-m",
        help="The model's name on the endpoint (needed without --config)",
    ),
    base_url: str | None = typer.Option(
        None,
        "--model_url",
        help="The OpenAI-compatible endpoint, e.g. http://host:8000/v1 (needed without --config)",
    ),
    api_key_env: str | None = typer.Option(
        None,
        "--api-key-env",
        help="The environment variable holding the endpoint's key (default: no key sent)",
    ),
    context_window: int | None = typer.Option(
        None,
        "--context-window",
        min=1,
        help="The model's context window in tokens (default: asked of the endpoint)",
    ),
    max_tokens: int | None = typer.Option(
        None,
        "--max-tokens",
        min=1,
        help="The longest reply to ask for (default: null, the endpoint decides)",
    ),
    temperature: float | None = typer.Option(
        None, "--temperature", help="Sampling temperature (default: null, the endpoint's)"
    ),
    reasoning_effort: str = typer.Option(
        NO_REASONING_EFFORT,
        "--reasoning-effort",
        help=(
            "Sent as `reasoning_effort` on every call, e.g. low, medium, high "
            f"(default: '{NO_REASONING_EFFORT}', none sent, the endpoint decides)"
        ),
    ),
    max_iterations: int = typer.Option(
        DEFAULT_MAX_ITERATIONS, "--max-iterations", min=1, help="Most model calls in the turn"
    ),
    instructions: Path | None = typer.Option(
        None,
        "--instructions",
        help="A file whose text replaces the built-in standing instructions",
    ),
    no_instructions: bool = typer.Option(
        False, "--no-instructions", help="Run with no standing instructions"
    ),
    review_turns: int = typer.Option(
        DEFAULT_REVIEW_TURNS,
        "--review-turns",
        min=0,
        help="Review turns after the task's turn (REVIEW_PROMPT); 0 ends with the task's turn",
    ),
    time_budget: float | None = typer.Option(
        None,
        "--time-budget",
        min=1,
        help=(
            "Seconds the session has, counted from its start: the agent is told at half time "
            "and when the time to land the work begins, and no review turn starts too late "
            "to finish (default: no limit)"
        ),
    ),
    workspace: str | None = typer.Option(
        None,
        "--workspace",
        help=(
            "The only folder the file tools may read and write under, where commands run "
            "(default: commands start in the current folder, the file tools reach the whole "
            "machine)"
        ),
    ),
    state_dir: Path | None = typer.Option(
        None,
        "--state-dir",
        help=(
            "Folder for the session's configuration and conversation history "
            "(default: a new temporary folder). Never ~/.domyn."
        ),
    ),
    completion_gate: bool = typer.Option(
        False,
        "--completion-gate",
        help=(
            "End the run on a submission instead of on a summary: the agent gets a submit "
            "tool and is sent back to work while no submission exists (needs --workspace)"
        ),
    ),
    loop_guard: bool = typer.Option(
        False,
        "--loop-guard",
        help="Stop the run when it repeats the same calls without making progress",
    ),
    verify: bool = typer.Option(
        False,
        "--verify",
        help=(
            "Run the project's own build and tests before accepting a submission "
            "(needs --completion-gate); the baseline is taken before the run starts"
        ),
    ),
    verify_timeout: float = typer.Option(
        600.0, "--verify-timeout", min=1.0, help="Seconds each verification command may take"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show internal events (LLM, hooks, agent lifecycle)"
    ),
) -> None:
    """Carry out one task on your own: no questions, no follow-up, then exit.

    Needs no `domyn setup` and ignores any: the endpoint is --model_url, the model --model_name
    and the key the variable --api-key-env names, or --config names a configuration file
    to run. Every tool call is approved automatically.
    """
    started = time.monotonic()
    task = _read_task(prompt, prompt_file)
    # The folder commands start in and the work is judged in: --workspace, else where
    # domyn was started (a container's WORKDIR).
    start = str(Path.cwd())
    tree = workspace if workspace is not None else start
    if completion_gate and config is None and Path(tree).expanduser().resolve() == Path("/"):
        raise _fail(
            "--completion-gate checks the tree the work happens in, which here is /: "
            "start it in the project's folder or give --workspace."
        )
    if verify and not completion_gate:
        raise _fail("--verify checks a submission: it needs --completion-gate.")
    given_config: str | None = None
    standing: str | None = None
    if config is not None:
        if completion_gate:
            raise _fail(
                "--completion-gate mounts a tool and a hook on the agent the built-in "
                "configuration builds: it cannot be given with --config."
            )
        if given := _given(ctx, BUILD_OPTIONS):
            raise _fail(
                f"{', '.join(given)} build the configuration, which --config gives: "
                f"set it in {config} instead."
            )
        try:
            given_config = config.expanduser().read_text("utf-8")
        except OSError as exc:
            raise _fail(f"Cannot read the configuration in {config}: {exc}") from exc
    else:
        if model is None or base_url is None:
            raise _fail(
                "Give --model_url and --model_name, or --config to run a configuration file."
            )
        standing = _read_instructions(
            instructions, no_instructions, completion_gate=completion_gate
        )
        if standing in (DEFAULT_INSTRUCTIONS, COMPLETION_INSTRUCTIONS) and workspace is None:
            # Where a task's relative paths and "the current directory" lead: a container
            # starts in its WORKDIR (/app), and a model that guesses `/` writes there.
            standing += START_FOLDER_NOTE.format(folder=start)
        if api_key_env is not None and not os.environ.get(api_key_env):
            raise _fail(f"--api-key-env names {api_key_env}, which is not set.")
        # Startup put ~/.domyn/credentials in the environment, before any option was
        # read: the configuration built here names no variable but --api-key-env, so
        # the environment's own is the only key it may use.
        drop_credentials_from_environment()

    folder = (
        state_dir.expanduser().resolve()
        if state_dir is not None
        else Path(tempfile.mkdtemp(prefix="domyn-run-headless-"))
    )
    folder.mkdir(parents=True, exist_ok=True)
    if given_config is not None:
        # Copied as it is, so the folder is a project like any other (the resume command
        # printed at the end opens it) and keeps the configuration the run used.
        (folder / CONFIG_FILENAME).write_text(given_config, "utf-8")
    else:
        assert model is not None and base_url is not None
        built = run_headless_config(
            model=model,
            url=base_url,
            api_key_env=api_key_env,
            context_window=context_window,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=None if reasoning_effort == NO_REASONING_EFFORT else reasoning_effort,
            max_iterations=max_iterations,
            instructions=standing,
            workspace=tree,
            extra_roots=["/"] if workspace is None else [],
        )
        (folder / CONFIG_FILENAME).write_text(yaml.safe_dump(built, sort_keys=False), "utf-8")
    # The folder plays ~/.domyn from here on: approvals, state.yaml, conversations.db and
    # the tools' working files are all its own.
    use_project(str(folder))

    # Every session of this command starts without a terminal to talk to.
    theme = Theme.build(allow_animation=False)
    resolved = asyncio.run(resolve_agent_from_file(config_path(), theme, allow_setup=False))
    if resolved is None:
        raise typer.Exit(1)
    agent, raw = resolved
    agent = configure_session_agent(agent, SessionOptions())
    plan = (
        time_plan(time_budget, started, ending="submit" if completion_gate else "end your turn")
        if time_budget is not None
        else None
    )
    if completion_gate and not _given(ctx, {"review_turns": "--review-turns"}):
        # A submission is the run's end, as in codeaf: a review after it would be work on
        # a tree already handed in. The gate itself asks for the checks, one per line of
        # the checklist. Given explicitly, --review-turns still applies.
        review_turns = 0
    if completion_gate:
        # After the config is loaded and before the session starts: the tool and the
        # hook are Python objects, which a configuration file cannot name.
        state = CompletionState(tree)
        verifier = Verifier(tree, timeout_s=verify_timeout) if verify else None
        if verifier is not None:
            # Before the session starts, so a suite that was already red is not
            # reported as the run's doing.
            verifier.capture_baseline()
        agent.tools.append(submit_tool(state, verifier))
        agent.hooks.append(build_completion_gate(state))
    if loop_guard:
        agent.hooks.append(build_loop_guard())
    exit_code = asyncio.run(
        start_session(
            agent,
            theme,
            initial_prompt=task,
            verbose=verbose,
            show_status=False,
            config=raw,
            config_file=config_path(),
            run_command=f"domyn run --project {shlex.quote(str(folder))}",
            auto_approve=True,
            single_turn=True,
            steering=False,
            follow_ups=[REVIEW_PROMPT] * review_turns,
            timed_messages=plan.messages if plan is not None else (),
            follow_ups_until=plan.follow_ups_until if plan is not None else None,
        )
    )
    if completion_gate and exit_code == 0:
        exit_code = report_submission(tree)
    raise typer.Exit(exit_code)
