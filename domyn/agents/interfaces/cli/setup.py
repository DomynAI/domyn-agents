"""Interactive configuration wizard.

Reachable as ``domyn setup`` and as ``/model`` / ``/config`` inside a session, so
settings can be changed without leaving the conversation — the thing that makes a
CLI feel usable rather than merely functional.

On a re-run each section — model, instructions, tools, skills, the decision model
when the config declares one, memory — first shows what the config holds and asks
whether to keep it (`_keep`); a yes skips its questions, so
changing one section costs an Enter for each of the others. Every prompt shows the
current value and accepts empty input to keep it. The one exception is
the instructions path, where empty removes it (`_choose_instructions`); the question
after it turns ``./.domyn`` / ``./.agents`` instructions autodiscovery on or off
(`_choose_local_instructions`).

On a terminal, Ctrl-B goes back to the previous question (`run_setup`, `_Recall`).
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import re
import shutil
import sys
from collections.abc import Callable, Collection, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, cast

import yaml

from domyn.agents.agents.agent import MAX_AGENT_NAME_LENGTH
from domyn.agents.core.links import is_link
from domyn.agents.core.user_agent import with_user_agent
from domyn.agents.instructions.discovery import (
    AGENTS_FILENAMES,
    AUTODISCOVERY_DIRS,
    SOUL_FILENAME,
    find_instruction_files,
)
from domyn.agents.integrations.domyn_platform_sdk import (
    SDK_REQUIREMENT,
    PlatformSDKNotInstalledError,
    PlatformSettings,
    list_models,
    run_sync,
    sdk_installed,
)
from domyn.agents.interfaces.cli.config import (
    AUTO_CONTEXT_WINDOW,
    CLI_RESOURCE_IDS,
    DECISION_LEVEL_BLURB,
    DECISION_LEVELS,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_DECISION_KEY_ENV,
    LOCAL_PROVIDER,
    LOCAL_SKILLS_DIRS,
    MEMORY_DECIDER_BLURB,
    PROVIDER_HINTS,
    REQUIRES_URL,
    AgentConfig,
    DecisionsChoice,
    MemoryChoice,
    MemoryDecider,
    MemoryScope,
    ProviderConfig,
    _scrub_url,
    active_project,
    chat_completions_url,
    config_path,
    configuration_v1_dict_from,
    credentials_path,
    current_decisions_from,
    current_memory_from,
    current_settings_from,
    decision_url_default,
    declared_resources,
    describe_configuration_v1,
    describe_memory,
    describe_project,
    editing_config,
    expand_project_dir,
    find_api_key,
    in_project_terms,
    is_configuration_v1_usable,
    is_instruction_autodiscovery,
    is_skill_autodiscovery,
    load_credentials_into_environment,
    memory_files_shown,
    memory_loses_its_decider,
    print_config_description,
    read_credentials,
    resolve_api_key,
    skills_install_dir,
    write_credential,
)
from domyn.agents.interfaces.cli.prompt import GoBack, back_key, interactive_terminal, read_line
from domyn.agents.interfaces.cli.select import multiselect, select
from domyn.agents.llm import LLMProviderFactory
from domyn.agents.llm.base import image_message
from domyn.agents.llm.context_window import get_json, models_url, window_from_model_entry
from domyn.agents.llm.engines.fit import FitPlan, headroom, need_bytes
from domyn.agents.planner_strategy.context_management.compaction.config import CompactionConfig
from domyn.agents.resources.source_entries import combine_sources, listed_sources
from domyn.agents.skills.catalog import (
    BuiltinSkill,
    SkillInstallError,
    add_skills,
    install_skills,
    list_builtin_skills,
    skill_groups,
    unrecognized_entries,
)
from domyn.agents.skills.local import LocalSkill, discover_local_skills
from domyn.agents.tools.builtin import BUNDLE_DESCRIPTIONS, BUNDLES
from domyn.agents.tools.builtin.browser_install import resolve_binary
from domyn.agents.tools.builtin.browser_sessions import INSTALL_HINT

if TYPE_CHECKING:
    from rich.console import Console

    from domyn.agents.interfaces.cli.project_import import ProjectImport
    from domyn.agents.interfaces.cli.theme import Theme


@dataclass
class _Recall:
    """The answers given so far in one wizard run, by step, kind of question and label.

    Going back restores the draft from before the step (`run_setup`), so a question
    asked again would open on the config's old value; recalled, it opens on the
    answer given there, which is what someone going back to fix a typo wants to see.
    Secrets are not recalled.

    Only answers of an earlier run of the step are recalled (`settle`): a question
    asked again within one run, after a refused answer, opens as it did, so an empty
    answer still means what its label says.

    ``asked`` counts the questions, so `run_setup` can tell a step that asked none
    (a key already set): going back passes over it, or Ctrl-B would land on it and
    come straight forward again.
    """

    step: str = ""
    answers: dict[tuple[str, str, str], Any] = field(default_factory=dict)
    given: dict[tuple[str, str, str], Any] = field(default_factory=dict)
    asked: int = 0

    def opening(self, kind: str, label: str, current: Any) -> Any:
        """A question is being asked: what it opens with."""
        self.asked += 1
        return self.answers.get((self.step, kind, label), current)

    def record(self, kind: str, label: str, answer: Any) -> None:
        self.given[(self.step, kind, label)] = answer

    def settle(self) -> None:
        """End a run of the step: what it was given is recalled from now on."""
        self.answers.update(self.given)
        self.given = {}

    def forget(self, steps: Collection[str]) -> None:
        self.answers = {key: value for key, value in self.answers.items() if key[0] not in steps}


# Set by `run_setup` while it asks: a step called on its own, as tests do, recalls nothing.
_recall: ContextVar[_Recall | None] = ContextVar("setup_recall", default=None)


class _Screen:
    """The terminal under the wizard, counting the rows printed on it, so going back can
    erase up to where a question started instead of asking it again below.

    A row is a newline written: rich wraps lines itself, and inside ``back_key`` a
    question erases itself when it ends and an answered one is printed back through the
    console (`prompt.read_line`, `select`), so nothing else is left on screen. A row
    that has scrolled off the top cannot be erased: the cursor stops at the top, and the
    rest stays in the scrollback.
    """

    def __init__(self, file: IO[str]) -> None:
        self.file = file
        self.rows = 0

    def write(self, text: str) -> int:
        self.rows += text.count("\n")
        return self.file.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.file, name)

    def erase_to(self, mark: int) -> None:
        """Erase every row printed since ``mark``, leaving the cursor where it began."""
        if self.rows > mark:
            # Up that many rows, back to the first column, and clear to the end of the screen.
            self.file.write(f"\x1b[{self.rows - mark}A\r\x1b[J")
            self.file.flush()
        self.rows = mark


# Set by `run_setup` on a terminal; unset, going back asks again below.
_screen: ContextVar[_Screen | None] = ContextVar("setup_screen", default=None)


def _screen_mark() -> int:
    """Where the next question starts on screen, for `_back_to`."""
    screen = _screen.get()
    return screen.rows if screen is not None else 0


def _back_to(mark: int) -> None:
    """Ctrl-B inside a step that asks several questions, going back to its first: erase
    back to ``mark`` (`_screen_mark`) on a terminal, and let the questions asked again
    open on the answers just given (`_Recall.settle`)."""
    screen = _screen.get()
    if screen is not None:
        screen.erase_to(mark)
    recall = _recall.get()
    if recall is not None:
        recall.settle()


@dataclass
class _Draft:
    """What the wizard has been told so far: copied before each step and restored when
    Ctrl-B goes back to it (`run_setup`)."""

    provider: ProviderConfig
    """The config's provider, or a new one of the type picked: what the model questions open with."""
    agent: AgentConfig
    keep_model: bool = False
    keep_instructions: bool = False
    keep_tools: bool = False
    keep_skills: bool = False
    keep_decisions: bool = False
    keep_memory: bool = False
    provider_type: str = ""
    model_name: str = ""
    url: str = ""
    space_id: str = ""
    configuration_id: str = ""
    max_tokens: int = 0
    context_window: int | None = None
    quant: str = ""
    """Which file of Domyn Edge runs: the ``local`` provider only, with ``context_window``."""
    local_custom: bool = False
    """The recommended Domyn Edge setup was declined, or there is none: the quant and the
    context are asked."""
    vision: bool = False
    """Whether the model took the image setup sent it (`_image_rejection`)."""
    decisions: DecisionsChoice | None = None
    memory: MemoryChoice | None = None
    discard: list[Path] = field(default_factory=list)
    """Instruction files an import brought and the user did not keep, deleted once saved."""


@dataclass
class _Step:
    """A question of `run_setup`, or a few that belong together, and when it is asked."""

    name: str
    run: Callable[[_Draft], None]
    applies: Callable[[_Draft], bool] = lambda draft: True


def _select(
    console: Console,
    theme: Theme,
    label: str,
    options: list[str],
    *,
    current: str | None = None,
    **kwargs: Any,
) -> str | None:
    """`select`, opening on the answer this step gave last time (`_Recall`)."""
    recall = _recall.get()
    if recall is not None:
        current = recall.opening("select", label, current)
    chosen = select(console, theme, label, options, current=current, **kwargs)
    if recall is not None and chosen is not None:
        recall.record("select", label, chosen)
    return chosen


def _multiselect(
    console: Console,
    theme: Theme,
    label: str,
    options: list[str],
    *,
    selected: Iterable[str] = (),
    **kwargs: Any,
) -> list[str] | None:
    """`multiselect`, opening with the ticks this step gave last time (`_Recall`)."""
    recall = _recall.get()
    if recall is not None:
        selected = recall.opening("multiselect", label, selected)
    chosen = multiselect(console, theme, label, options, selected=selected, **kwargs)
    if recall is not None and chosen is not None:
        recall.record("multiselect", label, chosen)
    return chosen


def _ask(
    console: Console,
    theme: Theme,
    label: str,
    current: str = "",
    *,
    default: str = "",
    password: bool = False,
) -> str:
    """Prompt for a value, starting from the current one.

    The field opens with ``current`` in it: Enter keeps it, and erasing it gives
    ``default``, which the label should name (``empty = …``) — the only way back
    to a default once a value was saved. A pipe cannot pre-fill, so there Enter
    keeps ``current`` (:func:`prompt.read_line`).

    Through the line editor, so ←/→ move the cursor and ``password`` hides what
    is typed; a pipe still gets :func:`input`. Asked again after going back, it
    opens on the answer given last time (`_Recall`), never for a ``password``.
    """
    recall = _recall.get()
    if recall is not None:
        opened = recall.opening("ask", label, current)
        current = current if password else opened
    try:
        answer = read_line(
            console,
            f"  {label}: ",
            style=theme.style("accent"),
            password=password,
            prefill=current,
        )
    except (EOFError, KeyboardInterrupt):
        console.print()
        raise
    if recall is not None and not password:
        recall.record("ask", label, answer)
    return answer.strip() or default


def _decision_endpoint_answers(base_url: str, model: str, api_key: str | None = None) -> str | None:
    """``None`` if the endpoint answered, else one line saying what happened.

    Asked because the common mistakes here are silent ones: an endpoint that
    is not up, and a model name that is not the one the server exposes
    (``clef`` where it serves ``Cloudflare/clef``, which is a 400 nobody sees
    until a turn quietly stops asking). Checked with a real request rather than
    a socket connect, since only a request can tell those two apart.

    Never fatal: the endpoint may come up after setup, exactly as
    ``agent-browser`` may be installed after it.
    """
    import httpx

    from domyn.agents.decisions import noul

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        response = httpx.post(
            f"{base_url.rstrip('/')}/v1/systemone",
            headers=with_user_agent(headers),
            json={
                "model": model,
                "state": "ready?",
                "questions": {"q": noul("Is this endpoint answering?").to_wire()},
            },
            timeout=5.0,
        )
    except Exception as exc:
        return f"no answer from {base_url} ({type(exc).__name__})"
    if response.status_code >= 400:
        detail = response.text.strip().replace("\n", " ")[:120]
        return f"{base_url} answered {response.status_code}: {detail}"
    return None


def _image_rejection(provider: ProviderConfig) -> str | None:
    """``None`` if the model took an image, else one line saying what happened.

    Asked with a real request.

    The image is 64 pixels a side and not one: some image processors may refuse an
    image smaller than a patch.

    An endpoint that does not answer leaves the agent without ``read_image`` until setup runs again.
    """
    import io

    from PIL import Image

    picture = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(picture, format="PNG")
    # The entry the file gets, so the request is the one a session would send,
    # with the key itself in place of the variable naming it and a short answer.
    entry = configuration_v1_dict_from(provider, AgentConfig(), CompactionConfig())[
        "llm_providers"
    ][0]
    entry = {
        **entry,
        "api_key": resolve_api_key(provider),
        "generation_params": {"max_tokens": 16},
        "body": {"max_tokens": 16},
    }

    # The provider logs a refused request as an error, written to stderr outside the
    # wizard's console: a row `_Screen` does not count, so going back left the question
    # before it on screen twice. The refusal is said on the wizard's own line instead.
    library_logger = logging.getLogger("domyn.agents")
    level = library_logger.level
    library_logger.setLevel(logging.CRITICAL + 1)
    try:
        model = LLMProviderFactory.from_config(entry)
        run_sync(
            asyncio.wait_for(
                model.generate(
                    [image_message("What colour is this image?", picture.getvalue(), "image/png")]
                ),
                timeout=20.0,
            )
        )
    except Exception:
        return "not supported for this model (if not expected doublecheck the parameters)"
    finally:
        library_logger.setLevel(level)

    return None


def _ask_decision_key(
    console: Console, theme: Theme, current_env: str | None
) -> tuple[str | None, str | None]:
    """The endpoint's key as ``(variable name, key)``, both ``None`` without one.

    Same rule as the LLM key: environment first, then ``~/.domyn/credentials``;
    a pasted key goes to the credentials file, never to ``config.yaml``, which
    only names the variable.
    """
    name = current_env or DEFAULT_DECISION_KEY_ENV
    key = os.environ.get(name) or read_credentials().get(name)
    if key:
        console.print(f"  api key: found in {name}", style=theme.style("meta"), highlight=False)
        return name, key
    secret = _ask(console, theme, "decision api key (empty = none, sent as Bearer)", password=True)
    if not secret:
        return None, None
    saved = write_credential(name, secret)
    os.environ[name] = secret
    console.print(
        f"  saved to {saved} (permissions 0600, never in config.yaml)",
        style=theme.style("meta"),
        highlight=False,
    )
    return name, secret


def _ask_memory(console: Console, theme: Theme, current: MemoryChoice) -> MemoryChoice:
    """Offer long-term memory in as few words as possible.

    Off unless chosen: what the agent writes down about the user stays on this
    machine, in a file you can read and edit, but it is still something to opt into.
    A project always reads the global memory too, so the choices are only where the
    agent learns: nowhere, into the global memory (other projects learn it), or into
    this project's own. Outside a project the one memory is the global one. Once
    chosen, the files are named (`memory_files_shown`).
    """
    project = active_project()
    no = "No"
    if project is None:
        choices = {
            no: MemoryScope.NONE,
            "Yes (global memory - shared with all projects)": MemoryScope.GLOBAL,
        }
    else:
        choices = {
            no: MemoryScope.NONE,
            "Yes, and inform other projects too (writes to global memory)": (
                MemoryScope.BOTH_WRITING_GLOBAL
            ),
            "Yes, scoped only to this project": MemoryScope.BOTH_WRITING_PROJECT,
        }
    # A hand-written scope the wizard no longer offers opens on its nearest choice.
    nearest = {
        MemoryScope.GLOBAL: list(choices.values())[-1 if project is None else 1],
        MemoryScope.PROJECT: MemoryScope.BOTH_WRITING_PROJECT,
    }
    opening = nearest.get(current.scope, current.scope)
    opening_label = next((k for k, v in choices.items() if v is opening), no)
    chosen = _select(
        console,
        theme,
        "Long-term memory: should the agent remember information across conversations?",
        list(choices),
        current=opening_label,
    )
    if chosen is None:
        raise KeyboardInterrupt
    scope = choices[chosen]
    if chosen == opening_label and current.scope.enabled and current.scope not in choices.values():
        scope = current.scope  # Enter on an unoffered scope keeps it exactly as written
    for line in memory_files_shown(scope, project):
        console.print(f"  {line}", style=theme.style("meta"), highlight=False, markup=False)
    return MemoryChoice(scope=scope)


def _ask_memory_decider(
    console: Console, theme: Theme, current: MemoryDecider | None
) -> MemoryDecider:
    """Ask who decides what the memory keeps: the agent, or the decision model.

    Asked only when a memory was chosen and a decision model at a level that
    decides memory (`DecisionsChoice.decides_memory`). The answer's
    `MemoryDecider.mode` is the memory manager's ``execution_mode``. Opens on what
    the file says, and on the decision model for a memory that is new.
    """
    options: list[str] = list(MemoryDecider)
    chosen = _select(
        console,
        theme,
        "who decides what to remember",
        options,
        current=current if current in options else MemoryDecider.MODEL,
        descriptions=dict(MEMORY_DECIDER_BLURB),
    )
    if chosen is None:
        raise KeyboardInterrupt
    return MemoryDecider(chosen)


def _ask_decision_url(console: Console, theme: Theme, current: str, suggested: str | None) -> str:
    """The decision endpoint: what the file says, else ``suggested``; never invented."""
    label = f"decision endpoint (empty = {suggested})" if suggested else "decision endpoint"
    while True:
        url = _ask(console, theme, label, current or suggested or "", default=suggested or "")
        if url:
            return url
        console.print(
            "  a decision model needs an endpoint (Ctrl-B goes back to choose no)",
            style=theme.style("warning"),
            highlight=False,
        )


def _ask_decision_model(console: Console, theme: Theme, current: str) -> str:
    """The decision model's name, as the server exposes it: what the file says, never invented."""
    while True:
        model = _ask(console, theme, "decision model name", current, default="")
        if model:
            return model
        console.print(
            "  a decision model needs a model name (Ctrl-B goes back to choose no)",
            style=theme.style("warning"),
            highlight=False,
        )


def _ask_decisions(
    console: Console,
    theme: Theme,
    current: DecisionsChoice,
    suggested_url: str | None = None,
) -> DecisionsChoice:
    """Offer a decision model, and say on screen what each level hands over.

    Four levels rather than yes/no because the interesting question is not
    whether a model is configured but where it is allowed to matter, and the
    step that lets it answer at the approval gate is the one worth choosing
    deliberately. See ``DECISION_LEVELS``.

    The endpoint has no default: only ``suggested_url`` (the main model's vLLM
    server, `decision_url_default`) is offered, pre-filled when the file names none
    and taken back by an erased field. Without one an endpoint must be typed. The
    model name has none at all: an erased one is asked again.

    Ctrl-B on the endpoint, the model name or the key goes back to the level.
    """
    while True:
        mark = _screen_mark()
        chosen = _select(
            console,
            theme,
            "Add a decision model to support? Select modality:",
            list(DECISION_LEVELS),
            current=current.level,
            descriptions=DECISION_LEVEL_BLURB,
        )
        if chosen is None:
            raise KeyboardInterrupt
        if chosen == "no":
            return DecisionsChoice(level="no", base_url=current.base_url, model=current.model)

        console.print(
            "  a model that answers typed questions with probabilities (Jev, Clef)",
            style=theme.style("meta"),
            highlight=False,
        )
        try:
            base_url = _ask_decision_url(console, theme, current.base_url, suggested_url)
            console.print(
                "  the model name the SERVER exposes, which is not always the short one",
                style=theme.style("meta"),
                highlight=False,
            )
            model = _ask_decision_model(console, theme, current.model)
            key_env, api_key = _ask_decision_key(console, theme, current.api_key_env)
        except GoBack:
            _back_to(mark)
            continue
        break

    answer = DecisionsChoice(level=chosen, base_url=base_url, model=model, api_key_env=key_env)
    problem = _decision_endpoint_answers(base_url, model, api_key)
    if problem is None:
        console.print("  endpoint: answering", style=theme.style("meta"), highlight=False)
    else:
        console.print(f"  {problem}", style=theme.style("warning"), highlight=False)
        console.print(
            "  saved anyway — a turn degrades to today's behaviour while it is unreachable",
            style=theme.style("meta"),
            highlight=False,
        )
    return answer


def _ask_max_tokens(console: Console, theme: Theme, current: int) -> int:
    """Prompt for the generation ceiling, re-asking on anything but a positive int."""
    default = str(ProviderConfig().max_tokens)
    while True:
        raw = _ask(
            console,
            theme,
            f"Max tokens per generation (empty = {default})",
            str(current),
            default=default,
        )
        try:
            value = int(raw)
        except ValueError:
            console.print(
                f"  Not a number: {raw!r} — try again",
                style=theme.style("warning"),
                highlight=False,
            )
            continue
        if value <= 0:
            console.print(
                "  Must be a positive number — try again",
                style=theme.style("warning"),
                highlight=False,
            )
            continue
        return value


def _ask_context_window(console: Console, theme: Theme, current: int | None) -> int | None:
    """Prompt for the model's window, a number or ``AUTO_CONTEXT_WINDOW``.

    The field opens with the current value, "auto" when there is no number; an
    erased field, or "auto" typed, goes back to asking the provider.
    """
    display = str(current) if current is not None else AUTO_CONTEXT_WINDOW
    while True:
        raw = _ask(
            console,
            theme,
            f"Context window (tokens, empty = {AUTO_CONTEXT_WINDOW}: the provider's, "
            f"else {DEFAULT_CONTEXT_WINDOW:,} assumed)",
            display,
            default=AUTO_CONTEXT_WINDOW,
        )
        if raw.lower() == AUTO_CONTEXT_WINDOW:
            return None
        try:
            value = int(raw)
        except ValueError:
            console.print(
                f"  Not a number: {raw!r} — try again",
                style=theme.style("warning"),
                highlight=False,
            )
            continue
        if value <= 0:
            console.print(
                "  Must be a positive number — try again",
                style=theme.style("warning"),
                highlight=False,
            )
            continue
        return value


# Shown next to each provider so the choice is informative rather than a bare list.
_PROVIDER_BLURB = {
    "domyn": "the models of your Domyn platform space",
    "openai": "OpenAI API",
    "anthropic": "Anthropic API",
    "open_router": "many models behind one key",
    "opencode_go": "OpenCode Go coding models",
    "cerebras": "Cerebras inference",
    "vllm": "your own vLLM deployment",
    "local": "run Domyn Edge on this machine (beta)",
}


_DOMYN_UNAVAILABLE = (
    "Domyn platform SDK not detected (needs Domyn platform access, reach out to Domyn)"
)


# Providers that work but are not offered in the picker yet, on any machine. `local` (Domyn Edge
# on this machine) is one: a configuration that says `type: local` still loads and runs, it is
# only the wizard that does not advertise it. Empty this to offer it again.
_HIDDEN_PROVIDERS: tuple[str, ...] = (LOCAL_PROVIDER,)


def _choose_provider(console: Console, theme: Theme, current: str) -> str:
    """Pick a provider, with arrow keys on a real terminal and numbers otherwise."""
    options = [name for name in PROVIDER_HINTS if name not in _HIDDEN_PROVIDERS]
    disabled: dict[str, str] = {}
    if not sdk_installed():
        # Found out here, not after the key was typed: without the SDK nothing of
        # this provider works, and the user has no way to know until it fails.
        disabled["domyn"] = _DOMYN_UNAVAILABLE
    from domyn.agents.llm.engines.hardware import UnsupportedPlatformError, detect

    try:
        detect()
    except UnsupportedPlatformError as exc:
        # Domyn Edge cannot run on this machine at all (an Intel Mac, a musl Linux).
        # What fits in the memory is suggested later, once it is chosen.
        disabled[LOCAL_PROVIDER] = f"not available here: {exc}"
    chosen = _select(
        console,
        theme,
        "Select a model provider",
        options,
        current=current,
        descriptions=_PROVIDER_BLURB,
        disabled=disabled,
    )
    if chosen is None:
        raise KeyboardInterrupt
    return chosen


_OTHER_MODEL = "other (type a name)"


def _ask_setting(console: Console, theme: Theme, label: str, saved: str, env_name: str) -> str:
    """A required setting that can come from the environment, the way a key does.

    A value already saved in the config opens the field, as everywhere else, and erasing it falls
    back to the variable. Otherwise the variable is named, never its value: Enter accepts it, and
    typing another value replaces it.
    """
    from_env = os.environ.get(env_name, "")
    if not saved and from_env:
        console.print(f"  {label}: found in {env_name}", style=theme.style("meta"), highlight=False)
    elif not saved:
        console.print(
            f"  {label}: {env_name} is not set or is empty",
            style=theme.style("warning"),
            highlight=False,
        )
    hint = f"(empty = use {env_name})" if from_env else "(required)"
    return _ask(console, theme, f"{label} {hint}", saved, default=from_env)


def _discover_models(console: Console, theme: Theme, settings: PlatformSettings) -> dict[str, str]:
    """The models of the space, by name with a hint about what is behind each; empty when unknown.

    Best effort: with no key, URL or space to ask with, or no SDK, or when the platform does not
    answer, the wizard says why and the model is typed instead. A failed lookup never stops setup.
    """
    needed = {
        "the platform url": settings.base_url,
        "the space id": settings.space_id,
        "an api key": settings.api_key,
    }
    missing = [what for what, value in needed.items() if not value]
    if missing:
        console.print(
            f"  Models: listing them needs {', '.join(missing)}",
            style=theme.style("meta"),
            highlight=False,
        )
        return {}
    if not sdk_installed():
        return {}
    console.print(
        "  Looking up the models of the space...", style=theme.style("meta"), highlight=False
    )
    try:
        found = run_sync(list_models(settings))
    except PlatformSDKNotInstalledError as error:
        # Says which version is installed and how to get the right one: the one error worth showing whole.
        console.print(
            f"  Could not list the models: {error}", style=theme.style("warning"), highlight=False
        )
        return {}
    except Exception as error:
        # An HTTP error's status says what to fix: 404 the route, 401/403 the key or the space.
        status = getattr(getattr(error, "response", None), "status_code", None)
        what = f"{type(error).__name__}, HTTP {status}" if status else type(error).__name__
        console.print(
            f"  Could not list the models ({what}): type the name instead",
            style=theme.style("warning"),
            highlight=False,
        )
        return {}
    models: dict[str, str] = {}
    for model in found:
        if not model.get("id"):
            continue
        behind = " ".join(str(model[k]) for k in ("type", "root") if model.get(k))
        models[str(model["id"])] = behind
    return models


def _choose_listed_model(
    console: Console, theme: Theme, models: dict[str, str], current: str
) -> str:
    """Pick one of the listed models, or type a name that is not on it.

    Ctrl-B on the typed name goes back to the list."""
    options = [*models, _OTHER_MODEL]
    while True:
        mark = _screen_mark()
        chosen = _select(
            console,
            theme,
            "Model",
            options,
            current=current,
            descriptions={name: hint for name, hint in models.items() if hint},
        )
        if chosen is None:
            raise KeyboardInterrupt
        if chosen != _OTHER_MODEL:
            return chosen
        try:
            return _ask(console, theme, "Model", current)
        except GoBack:
            _back_to(mark)
            continue


# LiteLLM's `mode` for a model a chat agent can use; any other (`embedding`, `rerank`,
# `evaluation`, `audio_transcription`…) is left out of the list.
_CHAT_MODES = frozenset({"chat", "responses"})
# A plain vLLM server states no mode, nor does a gateway for most models: there the
# name is all there is to go by.
_NOT_CHAT_NAME = re.compile(r"embed|rerank", re.IGNORECASE)


def _serves_chat(entry: dict[str, Any]) -> bool:
    """Whether a ``/models`` entry is a model a chat agent can use: its ``mode`` when the
    endpoint states one, else its name, which rules out embedding and rerank models."""
    mode = entry.get("mode")
    if isinstance(mode, str) and mode.strip():
        return mode.strip().lower() in _CHAT_MODES
    return not _NOT_CHAT_NAME.search(str(entry.get("id", "")))


def _discover_endpoint_models(
    console: Console, theme: Theme, url: str, api_key: str | None
) -> dict[str, str]:
    """The models an OpenAI-compatible endpoint lists at the ``/models`` beside ``url``,
    by id with the window each states; empty when unknown.

    Asked with the key just settled, so a wrong URL or key shows up here rather than on
    the first message. Best effort: a failure says why and the model is typed instead.
    """
    listing = models_url(url)
    if listing is None:
        return {}
    console.print(
        f"  Looking up the models at {_scrub_url(listing)}...",
        style=theme.style("meta"),
        highlight=False,
    )
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        found = run_sync(get_json(listing, headers))
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        what = f"{type(error).__name__}, HTTP {status}" if status else type(error).__name__
        why = {401: " (check the API key)", 403: " (check the API key)", 404: " (check the URL)"}
        console.print(
            f"  Could not list the models ({what}){why.get(status or 0, '')}: "
            "type the name instead",
            style=theme.style("warning"),
            highlight=False,
        )
        return {}
    entries = found.get("data") if isinstance(found, dict) else None
    models: dict[str, str] = {}
    hidden = 0
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        if not _serves_chat(entry):
            hidden += 1
            continue
        window = window_from_model_entry(entry)
        models[str(entry["id"])] = f"{window:,} tokens" if window else ""
    if hidden:
        console.print(
            f"  {hidden} embedding or other non-chat models are not listed",
            style=theme.style("meta"),
            highlight=False,
        )
    if not models:
        console.print(
            "  Could not list models from the provided endpoint, type the name instead",
            style=theme.style("warning"),
            highlight=False,
        )
    return models


def _ensure_api_key(console: Console, theme: Theme, provider: ProviderConfig) -> None:
    """Ask for the key and keep it in the credentials file, or say where it was found.

    A key in a credentials file, saved by an earlier setup or pasted earlier in this one,
    is offered masked: Enter keeps it, a key typed replaces it. One from the environment
    or a ``.env`` is only reported, since the environment wins over the file and setup
    could not replace it.

    A key found in ``~/.domyn/credentials`` is not copied into a project: the project
    reads that file too when it runs (`credential_files`). One typed in a project goes
    to the project's file, and replaces the global one for that project only."""
    key_env = provider.default_key_env()
    found = find_api_key(key_env)
    if found is not None and found.path is None:
        console.print(
            f"  API key: found ({found.source})", style=theme.style("meta"), highlight=False
        )
        return
    if found is None:
        console.print(
            f"  API key: not found in {key_env}", style=theme.style("warning"), highlight=False
        )
        secret = _ask(console, theme, "Paste key (empty = skip)", password=True)
    else:
        console.print(
            f"  API key: saved ({found.source})", style=theme.style("meta"), highlight=False
        )
        secret = _ask(
            console,
            theme,
            "API key",
            found.value,
            default=found.value,
            password=True,
        )
        if secret == found.value:
            return
    if secret:
        saved = write_credential(key_env, secret)
        # Into the environment as a key from the credentials file, so going back to this
        # question finds it there and offers it again rather than reporting it as found.
        load_credentials_into_environment()
        console.print(
            f"  Saved to {saved} (permissions 0600, never in config.yaml)",
            style=theme.style("meta"),
            highlight=False,
        )


def _short(text: str, width: int = 70) -> str:
    """A description cut to one line for the picker, which draws it beside the name."""
    line = " ".join(text.split())
    return line if len(line) <= width else line[: width - 1].rstrip() + "…"


def _inside(path: Path, directory: Path) -> bool:
    return path.expanduser().absolute().is_relative_to(directory.expanduser().absolute())


def _count(n: int, noun: str = "skill") -> str:
    return f"{n} {noun}{'s' if n != 1 else ''}"


def _browser_binary_found(binary: str) -> bool:
    """On PATH, or the copy that ships with the standalone build."""
    resolved = resolve_binary(binary)
    return shutil.which(resolved) is not None or Path(resolved).is_file()


def _choose_tools(
    console: Console, theme: Theme, current: list[str], *, first_setup: bool, browser_binary: str
) -> list[str]:
    """Pick the built-in tool bundles the agent mounts.

    Every bundle starts ticked on a first setup, the browser included, the current
    choice on a re-run; what is unticked is not mounted. A name in ``current`` that is not a built-in
    bundle (written by hand, or a bundle since removed) is not offered and is kept
    after the chosen ones, as the skills step keeps paths it does not own.

    Raises ``KeyboardInterrupt`` when the picker is aborted, like every other question.
    """
    options = list(BUNDLES)
    ticked = options if first_setup else [name for name in options if name in current]
    unknown = [name for name in current if name not in BUNDLES]

    console.print()
    chosen = _multiselect(
        console,
        theme,
        "Built-in tools",
        options,
        selected=ticked,
        descriptions={name: _short(BUNDLE_DESCRIPTIONS.get(name, "")) for name in options},
        max_tries=3,
    )
    if chosen is None:
        raise KeyboardInterrupt

    tools = [*chosen, *unknown]
    console.print(
        f"  Tools: {', '.join(tools)}" if tools else "  Tools: none (conversation only)",
        style=theme.style("meta"),
        highlight=False,
    )
    # Mounted anyway: installing agent-browser is the user's next step, and refusing
    # would only mean running the wizard twice. Checked on this machine, which is
    # where commands run while ``local`` is the only backend.
    if "browser" in chosen and not _browser_binary_found(browser_binary):
        console.print(
            f"  agent-browser was not found on PATH. {INSTALL_HINT}",
            style=theme.style("warning"),
            highlight=False,
        )
    return tools


def _choose_project_skills(
    console: Console, theme: Theme, current: dict[str, Any] | None, project: Path
) -> dict[str, Any] | None:
    """Pick among the skills the imported config lists in the project, ``builtin-skills/``
    and ``skills/`` alike.

    The import's counterpart of `_choose_builtin_skills`: one row per skill, grouped by
    the folder it sits in, all ticked to start with. Every skill is offered as exported,
    whether it began as a built-in or not, and none of them is installed again or
    copied. The project is walked once for both folders, so no two rows share a label.

    The catalog's built-ins the export does not include are offered too, unticked, in
    their category's group beside the exported ones. Those ticked are added to
    `skills_install_dir()` (`add_skills`: nothing already there is replaced, so the
    exported built-ins stay as they came) and listed after the built-ins already listed.

    A listed path whose skills all stay ticked is kept as written, so a folder of
    skills still loads one added to it later; otherwise the ticked ones are listed one
    by one in its place, keeping the order that settles a name clash. A path elsewhere
    is kept and not offered. Raises ``KeyboardInterrupt`` when the picker is aborted.
    """
    source = (current or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        return current

    discovery = discover_local_skills(project)
    entries: list[tuple[str, list[LocalSkill]]] = []
    offered: set[Path] = set()
    for entry in (str(path) for path in source.get("paths") or []):
        listed = Path(entry).expanduser().absolute()
        members = [
            skill
            for skill in discovery.skills
            if skill.path not in offered and (skill.path == listed or _inside(skill.path, listed))
        ]
        if is_skill_autodiscovery(entry) or not _inside(listed, project):
            members = []
        offered.update(skill.path for skill in members)
        entries.append((entry, members))

    skills = [skill for _, members in entries for skill in members]
    # The built-ins the export left out, as rows of their own, unticked: ticked, they
    # are added to the install directory beside the ones the export brought.
    install_dir = skills_install_dir().expanduser().absolute()
    catalog = list_builtin_skills()
    in_catalog_order = {install_dir / builtin.relative_path: i for i, builtin in enumerate(catalog)}
    exported = {skill.path.expanduser().absolute() for skill in skills}
    taken = {skill.label for skill in skills} | {skill.group for skill in skills if skill.group}
    missing: dict[str, BuiltinSkill] = {}
    missing_rows: list[LocalSkill] = []
    for builtin in catalog:
        path = install_dir / builtin.relative_path
        if path in exported:
            continue
        label = builtin.name if builtin.name not in taken else f"{builtin.name} ({path.as_posix()})"
        taken.add(label)
        category = install_dir / builtin.category
        # The group the exported built-ins of that category sit in, so the two mix.
        group = (
            category.relative_to(project.expanduser().absolute()).as_posix()
            if _inside(category, project)
            else f"built-in/{builtin.category}"
        )
        missing[label] = builtin
        missing_rows.append(
            LocalSkill(
                name=builtin.name,
                label=label,
                description=builtin.description,
                path=path,
                group=group,
            )
        )

    if not skills and not missing:
        console.print(
            "  Skills: the imported project lists none of its own",
            style=theme.style("meta"),
            highlight=False,
        )
        return current

    rows = [*skills, *missing_rows]
    groups: dict[str, list[LocalSkill]] = {}
    for skill in rows:
        if skill.group is not None:
            groups.setdefault(skill.group, []).append(skill)
    for members in groups.values():
        # A category's built-ins in catalog order, exported or not; anything else after.
        members.sort(
            key=lambda skill: in_catalog_order.get(
                skill.path.expanduser().absolute(), len(in_catalog_order)
            )
        )

    console.print()
    if missing:
        console.print(
            f"  The built-in skills the export does not include are listed unticked: "
            f"ticked, they are installed to {install_dir}.",
            style=theme.style("meta"),
            highlight=False,
            markup=False,  # a path may hold `[`
        )
    chosen = _multiselect(
        console,
        theme,
        f"Skills of the imported project, in {project}",
        [skill.label for skill in rows],
        selected=[skill.label for skill in skills],
        descriptions={
            **{skill.label: _short(skill.description) for skill in rows},
            **{group: _count(len(members)) for group, members in groups.items()},
        },
        groups={group: [skill.label for skill in members] for group, members in groups.items()},
        max_tries=3,
    )
    if chosen is None:
        raise KeyboardInterrupt
    ticked = set(chosen)

    paths: list[str] = []
    for entry, members in entries:
        if not members or all(skill.label in ticked for skill in members):
            paths.append(entry)
        else:
            paths.extend(str(skill.path) for skill in members if skill.label in ticked)

    to_add = [missing[label].name for label in chosen if label in missing]
    added: list[Path] = []
    if to_add:
        try:
            added = add_skills(to_add, install_dir)
        except (SkillInstallError, OSError, ValueError) as exc:
            console.print(
                f"  Could not install the built-in skills: {type(exc).__name__}: {exc}",
                style=theme.style("error"),
                highlight=False,
                markup=False,  # `[Errno 13]` is not a rich tag
            )
    if added:
        # After the built-ins already listed, else last: the place a setup gives them.
        after = max(
            (i + 1 for i, path in enumerate(paths) if _inside(Path(path), install_dir)),
            default=len(paths),
        )
        paths[after:after] = [str(path) for path in added]

    kept = sum(1 for skill in skills if skill.label in ticked)
    summary = f"  Skills: {kept} of the imported project's {_count(len(skills))}"
    if added:
        summary += f", and {_count(len(added), 'built-in skill')} installed to {install_dir}"
    console.print(summary, style=theme.style("meta"), highlight=False, markup=False)

    updated = dict(current or {})
    if paths:
        updated["source"] = {**source, "type": "local_dir", "paths": paths}
    else:
        updated.pop("source", None)
    return updated or None


def _choose_builtin_skills(
    console: Console, theme: Theme, current: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Pick the built-in skills, install them, and return the agent's ``skills:`` mapping.

    The skills directory is rewritten from scratch: what was ticked is what it holds
    afterwards. The mapping lists each installed skill's folder by absolute path, so
    the config, not a scan, decides what loads. Paths the user listed that point
    elsewhere are kept; a source that is not a local directory is left alone.

    Returns ``current`` unchanged when nothing was installed (a declined or failed
    replace), so the config never names skills the directory does not hold. Raises
    ``KeyboardInterrupt`` when the picker is aborted, like every other question here.
    """
    install_dir = skills_install_dir()
    source = (current or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        console.print(
            f"  Skills: kept as they are (source type {source.get('type')!r})",
            style=theme.style("meta"),
            highlight=False,
        )
        return current

    written = [str(entry) for entry in source.get("paths") or []]
    declared = [Path(entry) for entry in written]
    # The entries this step does not own go back as the user wrote them: str() of
    # a Path would spell `my-skills/review` as `my-skills\review` on Windows.
    elsewhere = [entry for entry in written if not _inside(Path(entry), install_dir)]

    catalog = list_builtin_skills()
    names = [skill.name for skill in catalog]
    groups = skill_groups()
    if current is None:
        ticked = names
    else:
        installed = {path.expanduser().absolute() for path in declared}
        ticked = [
            skill.name
            for skill in catalog
            if (install_dir.expanduser().absolute() / skill.relative_path) in installed
        ]

    while True:
        mark = _screen_mark()
        console.print()
        chosen = _multiselect(
            console,
            theme,
            f"Built-in skills, installed to {install_dir}",
            names,
            selected=ticked,
            descriptions={
                **{skill.name: _short(skill.description) for skill in catalog},
                **{group: _count(len(members)) for group, members in groups.items()},
            },
            groups=groups,
            # A stdin that keeps repeating one unusable answer must not hold the wizard forever.
            max_tries=3,
        )
        if chosen is None:
            raise KeyboardInterrupt

        leftovers = unrecognized_entries(install_dir)
        if leftovers:
            shown = ", ".join(str(path) for path in leftovers[:8])
            more = f" and {len(leftovers) - 8} more" if len(leftovers) > 8 else ""
            console.print(
                f"  {install_dir} is rewritten from scratch, and holds files that are not "
                f"built-in skills: {shown}{more}",
                style=theme.style("warning"),
                highlight=False,
                markup=False,  # file names are the user's, and may hold `[`
            )
            try:
                answer = _select(
                    console,
                    theme,
                    "Delete them and continue?",
                    ["no", "yes"],
                    current="no",
                    aliases={"n": "no", "y": "yes"},
                    max_tries=3,
                )
            except GoBack:
                _back_to(mark)
                continue  # Ctrl-B on the question goes back to the picker
            if answer != "yes":
                console.print(
                    "  Skills left as they were.", style=theme.style("meta"), highlight=False
                )
                return current
        break

    try:
        installed_paths = install_skills(chosen, install_dir)
    except (SkillInstallError, OSError) as exc:
        console.print(
            f"  Could not install the skills: {type(exc).__name__}: {exc}",
            style=theme.style("error"),
            highlight=False,
            markup=False,  # `[Errno 13]` is not a rich tag
        )
        return current

    console.print(
        f"  Installed {_count(len(installed_paths))} to {install_dir}",
        style=theme.style("meta"),
        highlight=False,
    )

    paths = [str(path) for path in installed_paths] + elsewhere
    updated = dict(current or {})
    if paths:
        updated["source"] = {**source, "type": "local_dir", "paths": paths}
    else:
        updated.pop("source", None)
    return updated or None


def _local_dir(path: str | Path) -> Path | None:
    """The project skills folder a listed path points into, however it is written, if any."""
    return next((d for d in LOCAL_SKILLS_DIRS if _inside(Path(str(path)), d)), None)


def _is_local(path: str | Path) -> bool:
    """Whether a listed path points into one of the project's skills folders."""
    return _local_dir(path) is not None


def _local_dirs_shown() -> str:
    """The project skills folders as the questions name them: ``./a and ./b``."""
    return " and ".join(f"./{d.as_posix()}" for d in LOCAL_SKILLS_DIRS)


def _resolved(entries: list[str]) -> dict[Path, str]:
    """Listed paths by where they resolve to, relative ones against the working directory
    as the loader reads them, so the same place spelled another way is one key."""
    return {Path(entry).expanduser().resolve(): entry for entry in entries}


def _custom_dir_problem(path: Path, declared: list[str]) -> str | None:
    """Why ``path`` cannot be offered as the user's skills folder, or ``None`` if it can.

    ``path`` is already absolute. A listed entry is compared by where it resolves to,
    so the same folder spelled another way is still caught.
    """
    if is_link(path):
        return f"{path} is a link, and links are not followed"
    if not path.exists():
        return f"{path} does not exist"
    if not path.is_dir():
        return f"{path} is not a folder"
    if _inside(path, skills_install_dir()):
        return f"{path} is inside {skills_install_dir()}, which setup rewrites from scratch"
    local = _local_dir(path)
    if local is not None:
        return f"{path} is ./{local.as_posix()}, the next question turns it on"
    entry = _resolved(declared).get(path.resolve())
    if entry is not None:
        return f"{path} is already listed in the config (as {entry})"
    return None


def _choose_custom_skills(
    console: Console, theme: Theme, current: dict[str, Any] | None
) -> dict[str, Any] | None:
    """List every skill in a folder of the user's own, each by its absolute path.

    The folder is walked once, here, as the loader walks a listed directory (group
    folders included, links never followed), and each skill found is listed on its
    own: its folder, or its file when it is a loose ``.md``. Nothing is copied, so a
    skill edited there is read as edited; a skill added there later is not listed
    until setup runs again. The skills go first in the paths list, so the local step
    puts the project folders before them and both win a name clash with a built-in. Entries
    added on an earlier setup are not this step's: like any other path elsewhere,
    both other steps keep them, so an empty answer leaves the config as it is.

    Refused, and asked again up to three times: a folder that is not there, a link
    (the loader does not follow one), one setup owns, one the config already lists,
    and one with no skill the config does not already list. A skill already listed
    is not listed twice.
    """
    source = (current or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        return current

    declared = [str(path) for path in source.get("paths") or []]
    listed = _resolved(declared)

    console.print()
    for _ in range(3):
        raw = _ask(console, theme, "Add a folder with your own skills (empty = none)")
        if not raw:
            return current
        # Absolute and with `..` collapsed, but a link is not resolved: what is saved
        # is under the folder the user named.
        path = Path(os.path.abspath(Path(raw).expanduser()))
        problem = _custom_dir_problem(path, declared)
        if problem is None:
            found = discover_local_skills(path)
            new = [s for s in found.skills if s.path.resolve() not in listed]
            if not found.skills:
                problem = f"No skills found in {path}"
            elif not new:
                problem = f"Every skill in {path} is already listed in the config"
            else:
                break
        console.print(
            f"  {problem} — try again",
            style=theme.style("warning"),
            highlight=False,
            markup=False,  # the path is the user's, and may hold `[`
        )
    else:
        console.print("  No skills added", style=theme.style("meta"), highlight=False)
        return current

    for skipped, kind in found.skipped:
        console.print(
            f"  Not listed, could not be read ({kind}): {skipped}",
            style=theme.style("warning"),
            highlight=False,
            markup=False,
        )
    for skill in new:
        if skill.missing:
            # Listed all the same: a skill half way through being written must not vanish.
            console.print(
                f"  Skill {skill.name!r} lists a file that is missing: {', '.join(skill.missing)}",
                style=theme.style("warning"),
                highlight=False,
                markup=False,
            )
    already = len(found.skills) - len(new)
    console.print(
        f"  Listed {_count(len(new))} from {path}, read from there, not copied"
        + (f" ({already} already listed)" if already else ""),
        style=theme.style("meta"),
        highlight=False,
        markup=False,
    )

    paths = [str(skill.path) for skill in new]
    updated = dict(current or {})
    updated["source"] = {**source, "type": "local_dir", "paths": [*paths, *declared]}
    return updated


def _choose_instructions(
    console: Console, theme: Theme, current: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Ask where the user's ``SOUL.md`` / ``AGENTS.md`` are, and list what is found there.

    A file is taken whatever its name, as the loader takes one. A folder is walked
    (`find_instruction_files`): its first ``SOUL.md`` and every ``AGENTS.md``, each
    saved by absolute path, so a later edit is read on the next message but a file
    added later needs setup again. Nothing found, or a path that is not there, is a
    warning and saves nothing.

    Unlike the other prompts an empty answer does not keep the current value, it
    removes it, so the current paths are printed first. This step owns every listed
    path but the autodiscovery entries, which `_choose_local_instructions` owns and
    which are kept after the user's. A source setup did not write (not ``local_dir``)
    is its author's and kept without asking.
    """
    source = (current or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        console.print(
            f"  Instructions: keeping the {source.get('type')} source in the config",
            style=theme.style("meta"),
            highlight=False,
            markup=False,
        )
        return current

    console.print()
    listed = [str(path) for path in source.get("paths") or []]
    autodiscovery = [path for path in listed if is_instruction_autodiscovery(path)]
    declared = [path for path in listed if not is_instruction_autodiscovery(path)]
    if declared:
        console.print(
            f"  Instructions currently: {', '.join(declared)} (empty = remove)",
            style=theme.style("meta"),
            highlight=False,
            markup=False,  # the paths are the user's, and may hold `[`
        )
    found: list[Path] = []
    raw = _ask(console, theme, "Add a folder or file with SOUL.md / AGENTS.md (empty = none)")
    if raw:
        # Absolute and with `..` collapsed, but a link is not resolved: what is saved
        # is under the path the user named.
        path = Path(os.path.abspath(Path(raw).expanduser()))
        problem = None
        if is_link(path):
            problem = f"{path} is a link, and links are not followed"
        elif path.is_file():
            found = [path]
        elif path.is_dir():
            found = find_instruction_files(path).paths
            if not found:
                problem = f"No SOUL.md or AGENTS.md found in {path}"
        else:
            problem = f"{path} does not exist"
        if problem is not None:
            console.print(
                f"  {problem} — no instructions saved",
                style=theme.style("warning"),
                highlight=False,
                markup=False,
            )

    for one in found:
        console.print(
            f"  Instructions: {one}", style=theme.style("meta"), highlight=False, markup=False
        )
    paths = [*(str(one) for one in found), *autodiscovery]
    if not paths:
        return None
    return {**(current or {}), "source": {**source, "type": "local_dir", "paths": paths}}


def _choose_local_instructions(
    console: Console,
    theme: Theme,
    current: dict[str, Any] | None,
    *,
    first_setup: bool,
) -> dict[str, Any] | None:
    """Turn autodiscovery of ``./.domyn`` and ``./.agents`` instructions on or off.

    On, the paths list both as written, in `AUTODISCOVERY_DIRS` order and **last**
    (the loader walks them, subfolders included):
    the first ``SOUL.md`` wins, so a project's soul is used only when the user's folder
    has none, and every ``AGENTS.md`` is included with the project's after the user's.
    Relative, they are read every turn from the folder ``domyn run`` starts in, so a file
    added there is loaded without running setup again. The question is always asked,
    since the answer applies to every folder; one answer covers both.

    This step owns the two autodiscovery entries: each setup rewrites them. Every other
    path is kept as it is.
    """
    source = (current or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        return current

    listed = [str(path) for path in source.get("paths") or []]
    rest = [path for path in listed if not is_instruction_autodiscovery(path)]
    enabled = first_setup or len(rest) < len(listed)
    shown = " and ".join(f"./{d.as_posix()}" for d in AUTODISCOVERY_DIRS)

    console.print()
    answer = _select(
        console,
        theme,
        "Enable instruction autodiscovery? In every folder domyn runs in, "
        f"load SOUL.md and AGENTS.md from its {shown}",
        ["yes", "no"],
        current="yes" if enabled else "no",
        aliases={"y": "yes", "n": "no"},
        max_tries=3,
    )
    if answer is None:
        raise KeyboardInterrupt

    paths = rest
    if answer == "yes":
        paths = [*rest, *(d.as_posix() for d in AUTODISCOVERY_DIRS)]
        console.print(
            f"  {shown} are loaded from the folder domyn runs in, subfolders included; "
            "a SOUL.md there is used only when the instructions above have none",
            style=theme.style("meta"),
            highlight=False,
        )

    updated = dict(current or {})
    if paths:
        updated["source"] = {**source, "type": "local_dir", "paths": paths}
    else:
        updated.pop("source", None)
    return updated or None


def _choose_imported_instructions(
    console: Console,
    theme: Theme,
    current: dict[str, Any] | None,
    *,
    discard: list[Path],
) -> dict[str, Any] | None:
    """The instructions step of an import whose instructions are not kept (`_keep`).

    What the project brought is what its config declares: nothing is read without
    being declared, a ``SOUL.md`` at the project's top included. Not kept, those paths
    are unlisted and added to ``discard``, whose copies inside the project
    `run_setup` deletes once the config is saved (`_discard_imported`), as nothing
    would read them again: deleted here, going back to keep them would keep paths
    whose files are gone. One the saved config lists again is not deleted. Then the
    usual question is asked (`_choose_instructions`), and the path given may bring a
    ``SOUL.md`` of its own. A source setup did not write (not ``local_dir``) is its
    author's and kept.
    """
    source = (current or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        return _choose_instructions(console, theme, current)
    declared = [str(path) for path in source.get("paths") or []]
    for entry in declared:
        discard.extend(_imported_instruction_files(Path(entry)))
    if declared:
        console.print(
            "  Imported instructions unlisted, and deleted once the setup is saved",
            style=theme.style("meta"),
            highlight=False,
        )
    return _choose_instructions(console, theme, None)


def _imported_instruction_files(path: Path) -> list[Path]:
    """The instruction files an imported entry reads: itself when it is a file, a
    folder's ``SOUL.md`` and ``AGENTS.md``, never the folder: an export puts what one
    folder holds in one place, so the folder may hold skills too."""
    if path.is_dir() and not is_link(path):
        return [
            path / name for name in (SOUL_FILENAME, *AGENTS_FILENAMES) if (path / name).is_file()
        ]
    return [path]


def _discard_imported(path: Path, project: Path) -> None:
    """Delete an instruction file or folder the import copied, i.e. one inside the
    project; anything else is only unlisted. The folders a deleted file leaves empty
    go with it, up to the project: a folder that held only instructions disappears,
    one that holds skills too stays."""
    if not _inside(path, project) or is_link(path):
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.is_file():
        path.unlink()
        folder = path.parent
        while folder != project and _inside(folder, project) and not any(folder.iterdir()):
            folder.rmdir()
            folder = folder.parent


def _choose_local_skills(
    console: Console,
    theme: Theme,
    current: dict[str, Any] | None,
    *,
    first_setup: bool,
) -> dict[str, Any] | None:
    """Turn autodiscovery of ``./.domyn/skills`` and ``./.agents/skills`` on or off
    (`with_skill_autodiscovery`).

    Relative, the entries are read every turn from the folder ``domyn run`` starts in,
    so they work from any folder and a skill added there is loaded without running
    setup again. Nothing is walked here, and the question is always asked, since the
    answer applies to every folder. One answer covers both folders. ``/skills-autodiscover``
    flips the same switch from inside a session.
    """
    on = skill_autodiscovery(current)
    if on is None:
        return current
    enabled = first_setup or on

    console.print()
    answer = _select(
        console,
        theme,
        "Enable skill autodiscovery? In every folder domyn runs in, "
        f"load skills from its {_local_dirs_shown()}",
        ["yes", "no"],
        current="yes" if enabled else "no",
        aliases={"y": "yes", "n": "no"},
        max_tries=3,
    )
    if answer is None:
        raise KeyboardInterrupt

    if answer == "yes":
        console.print(
            f"  {_local_dirs_shown()} are loaded from the folder domyn runs in",
            style=theme.style("meta"),
            highlight=False,
        )
    return with_skill_autodiscovery(current, answer == "yes")


def skill_autodiscovery(skills: dict[str, Any] | None) -> bool | None:
    """Whether an agent's ``skills`` entry turns on autodiscovery (either of
    `LOCAL_SKILLS_DIRS` listed); ``None`` when its source is not a ``local_dir``, which
    has no such switch."""
    source = (skills or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        return None
    return any(is_skill_autodiscovery(str(path)) for path in source.get("paths") or [])


def with_skill_autodiscovery(skills: dict[str, Any] | None, enabled: bool) -> dict[str, Any] | None:
    """An agent's ``skills`` entry with autodiscovery of ``./.domyn/skills`` and
    ``./.agents/skills`` on or off.

    On, the paths list both as written, in `LOCAL_SKILLS_DIRS` order and first, so a
    project skill wins a name clash with a built-in and ``.domyn`` wins one with
    ``.agents``. Every listed path that points into either folder is owned by this
    switch and rewritten; paths elsewhere are kept as they are. A source that is not
    a ``local_dir`` is returned unchanged.
    """
    if skill_autodiscovery(skills) is None:
        return skills
    source = (skills or {}).get("source") or {}
    rest = [str(path) for path in source.get("paths") or [] if not _is_local(path)]
    paths = [*(d.as_posix() for d in LOCAL_SKILLS_DIRS), *rest] if enabled else rest

    updated = dict(skills or {})
    if paths:
        updated["source"] = {**source, "type": "local_dir", "paths": paths}
    else:
        updated.pop("source", None)
    return updated or None


def _source_paths(mapping: dict[str, Any] | None) -> list[str]:
    """A ``skills:`` / ``standing_instructions:`` mapping's paths as written, or its
    source type when it is not a local directory."""
    source = (mapping or {}).get("source") or {}
    if source and source.get("type") != "local_dir":
        return [f"{source.get('type')} source"]
    return [str(path) for path in source.get("paths") or []]


def _keep(
    console: Console,
    theme: Theme,
    section: str,
    current: list[str],
    *,
    extra: dict[str, list[str]] | None = None,
) -> bool:
    """Show a section as the config holds it and ask whether to keep it.

    Asked on a re-run only, before the section's own questions, which a yes skips.
    Enter keeps, as on every other prompt. Raises ``KeyboardInterrupt`` when the
    question is aborted, like every other question here. ``extra`` adds blocks of
    the same section under headings of their own, aligned with the first.
    """
    console.print()
    for heading, lines in {f"Current {section}": current, **(extra or {})}.items():
        console.print(f"  {heading}:", style=theme.style("meta"), highlight=False)
        for line in lines or ["none"]:
            console.print(
                f"    {line}",
                style=theme.style("meta"),
                highlight=False,
                markup=False,  # paths are the user's, and may hold `[`
            )
    answer = _select(
        console,
        theme,
        f"Keep the current {section}?",
        ["yes", "no"],
        current="yes",
        aliases={"y": "yes", "n": "no"},
        max_tries=3,
    )
    if answer is None:
        raise KeyboardInterrupt
    return answer == "yes"


def run_setup(
    console: Console,
    theme: Theme,
    existing: dict[str, Any] | None = None,
    *,
    path: Path | None = None,
    provider_only: bool = False,
    imported: ProjectImport | None = None,
) -> dict[str, Any] | None:
    """Walk the user through configuration and persist it as a ConfigurationV1 file.

    The built-ins are installed where ``existing`` says (its ``builtin_skills``
    resource), which is not the file on disk yet when it was just imported: see
    `_run_setup` for the rest.
    """
    if existing is not None:
        # Either form of a skills or instructions source: the wizard edits the mapping.
        existing = combine_sources(copy.deepcopy(existing))
    expanded = expand_project_dir(existing, active_project()) if existing else None
    with editing_config(expanded):
        return _run_setup(
            console,
            theme,
            existing,
            path=path,
            provider_only=provider_only,
            imported=imported,
        )


def _run_setup(
    console: Console,
    theme: Theme,
    existing: dict[str, Any] | None = None,
    *,
    path: Path | None = None,
    provider_only: bool = False,
    imported: ProjectImport | None = None,
) -> dict[str, Any] | None:
    """Walk the user through configuration and persist it as a ConfigurationV1 file.

    Args:
        existing: the current config, as the raw dict ``read_raw_config``
            returns — not the wizard's ``ProviderConfig``/``AgentConfig``; see the
            ConfigurationV1 note in ``interfaces/cli/config.py``.
        provider_only: ask only about the model/provider — what ``/model`` needs.
        imported: the export ``existing`` was imported from (`import_project`),
            named in the title. Each section is offered for keeping, as on a re-run;
            skills not kept are chosen among the project's own instead of the
            built-in ones, and instructions not kept are erased before the usual
            question (`_choose_project_skills`, `_choose_imported_instructions`).

    Returns the saved config, as ``read_raw_config`` would read it back, or ``None``
    if the user aborted.

    On a re-run each section (model, instructions, tools, skills, a declared decision
    model, memory) first shows what the config holds and asks whether to keep it; a
    yes skips its questions. Not on
    a ``provider_only`` run, whose point is changing the model, and not for a model
    the config leaves incomplete. Keeping the skills does not reinstall
    ``~/.domyn/builtin-skills``, so built-in skills changed by an upgrade arrive only on a
    setup that does not keep them.

    Each question is a step (`_Step`) reading and writing one `_Draft`. On a
    terminal Ctrl-B goes back to the previous step asked, branches included: its draft
    is restored as it was before it, and its prompts open on the answers given there
    last time (`_Recall`). Ctrl-C still aborts, saving nothing.
    """
    project = active_project()
    # Worked on with the project's paths spelled out, so the questions below compare
    # real folders; written back in project terms when saved.
    if existing is not None:
        existing = expand_project_dir(existing, project)
    provider, agent, compaction = current_settings_from(existing)
    # An import asks too, each section showing what the export brought.
    ask_keep = existing is not None and not provider_only
    ask_keep_model = ask_keep and existing is not None and is_configuration_v1_usable(existing)
    first_setup = existing is None
    # Read before the skills steps fill the mapping in: none at all defaults
    # autodiscovery on. An import never does.
    first_skills = agent.skills is None and imported is None
    # An import offers the project's own skills, and erases its instructions when
    # they are not kept (`_choose_project_skills`, `_choose_imported_instructions`).
    import_into = project if imported is not None else None
    # The space's models by what they were asked with. Outside the draft, so going
    # back over the lookup does not ask the platform again.
    domyn_models: dict[tuple[str, ...], dict[str, str]] = {}
    endpoint_models: dict[tuple[str, str], dict[str, str]] = {}
    # What each provider answered to an image, by the settings it was sent with.
    # Outside the draft for the same reason: going back over the check sends nothing.
    image_rejections: dict[tuple[str, str | None], str | None] = {}

    console.print()
    title = (
        f"  Configure Domyn Main Agent — Project {describe_project(project)}\n"
        if project
        else "  Configure Domyn Main Agent\n"
    )
    console.print(title, style=theme.style("accent_bold"), highlight=False)
    if imported is not None:
        console.print(
            f"  Importing {imported.source}: each setting below comes from the export.\n",
            style=theme.style("meta"),
            highlight=False,
            markup=False,  # the path is the user's, and may hold `[`
        )
    elif ask_keep:
        console.print(
            f"  Editing {path or config_path()}\n",
            style=theme.style("meta"),
            highlight=False,
            markup=False,  # the path is the user's, and may hold `[`
        )

    def keep_model(d: _Draft) -> None:
        d.keep_model = _keep(
            console,
            theme,
            "model",
            [
                f"provider: {d.provider.type}",
                f"model: {d.provider.model_name}",
                *(
                    [f"URL: {_scrub_url(d.provider.url) or '(provider default)'}"]
                    if d.provider.type != LOCAL_PROVIDER
                    else []
                ),
                *(
                    [
                        f"space id: {d.provider.space_id or '(from DOMYN_SPACE_ID)'}",
                        f"configuration id: {d.provider.configuration_id or '(last released)'}",
                    ]
                    if d.provider.type == "domyn"
                    else []
                ),
                f"max tokens: {d.provider.max_tokens}",
                *(
                    [
                        f"context window: {d.provider.context_window or 'auto'}",
                        f"API key: {d.provider.default_key_env()} "
                        f"({'set' if resolve_api_key(d.provider) else 'missing'})",
                    ]
                    if d.provider.type != LOCAL_PROVIDER
                    else [
                        f"quant: {d.provider.quant}",
                        f"context window: {(d.provider.context_window or 0) // 1024}k",
                        "runs on this machine (domyn engine)",
                    ]
                ),
            ],
        )

    def choose_provider(d: _Draft) -> None:
        recall = _recall.get()
        before = (
            recall.answers.get(("provider", "select", "Select a model provider:"))
            if recall
            else None
        )
        chosen = _choose_provider(console, theme, d.provider.type)
        if recall is not None and before not in (None, chosen):
            # What was typed for another provider is not this one's.
            recall.forget({step.name for step in model_steps})
        # If the chosen provider type has changed, reset the provider configuration.
        if chosen != d.provider.type:
            d.provider = ProviderConfig(type=chosen)
        d.provider_type = chosen
        d.url = d.provider.url or ""
        d.space_id = d.provider.space_id or ""
        d.configuration_id = d.provider.configuration_id or ""

    def model_names_hint(d: _Draft) -> None:
        hint = PROVIDER_HINTS.get(d.provider_type, {}).get("models", "(see your provider)")
        console.print(f"  Model names: {hint}", style=theme.style("meta"), highlight=False)

    def ask_model(d: _Draft) -> None:
        model_names_hint(d)
        d.model_name = _ask(console, theme, "Model", d.provider.model_name)

    def ask_platform_url(d: _Draft) -> None:
        if not sdk_installed():
            console.print(
                f'  Needs {SDK_REQUIREMENT}: uv pip install "{SDK_REQUIREMENT}"',
                style=theme.style("warning"),
                highlight=False,
            )
        d.url = _ask_setting(console, theme, "Platform URL", d.url, "DOMYN_BASE_URL")

    def ask_space_id(d: _Draft) -> None:
        d.space_id = _ask_setting(console, theme, "Space id", d.space_id, "DOMYN_SPACE_ID")

    def ask_configuration_id(d: _Draft) -> None:
        d.configuration_id = _ask(
            console, theme, "Configuration id (empty = last released)", d.configuration_id
        )

    def choose_domyn_model(d: _Draft) -> None:
        settings = PlatformSettings(
            api_key=resolve_api_key(endpoint_key(d)) or "",
            space_id=d.space_id,
            base_url=d.url,
            configuration_id=d.configuration_id or None,
        )
        asked_with = (settings.api_key, settings.space_id, settings.base_url, d.configuration_id)
        if asked_with not in domyn_models:
            domyn_models[asked_with] = _discover_models(console, theme, settings)
        models = domyn_models[asked_with]
        if models:
            d.model_name = _choose_listed_model(console, theme, models, d.provider.model_name)
        else:
            ask_model(d)

    def ask_url(d: _Draft) -> None:
        label = (
            "URL (required)"
            if d.provider_type in REQUIRES_URL
            else "URL (empty = provider default)"
        )
        url = _ask(console, theme, label, d.url)
        if d.provider_type == "vllm" and url and (completed := chat_completions_url(url)) != url:
            url = completed
            console.print(f"  URL: {_scrub_url(url)}", style=theme.style("meta"), highlight=False)
        d.url = url

    def endpoint_key(d: _Draft) -> ProviderConfig:
        return ProviderConfig(
            type=d.provider_type,
            api_key_env=PROVIDER_HINTS.get(d.provider_type, {}).get("env", "LLM_API_KEY"),
        )

    def choose_model(d: _Draft) -> None:
        """Picked from the models the connection just given lists: the space's for Domyn,
        the server's `/models` for vLLM, which also checks the URL and the key. Typed for a
        hosted API, and wherever the listing comes back empty."""
        if d.provider_type == "domyn":
            choose_domyn_model(d)
            return
        if d.provider_type != "vllm":
            ask_model(d)
            return
        api_key = resolve_api_key(endpoint_key(d)) or ""
        asked_with = (d.url, api_key)
        if asked_with not in endpoint_models:
            endpoint_models[asked_with] = _discover_endpoint_models(console, theme, d.url, api_key)
        models = endpoint_models[asked_with]
        if models:
            d.model_name = _choose_listed_model(console, theme, models, d.provider.model_name)
        else:
            ask_model(d)

    def ask_max_tokens(d: _Draft) -> None:
        d.max_tokens = _ask_max_tokens(console, theme, d.provider.max_tokens)

    def ask_context_window(d: _Draft) -> None:
        d.context_window = _ask_context_window(console, theme, d.provider.context_window)

    def keep_instructions(d: _Draft) -> None:
        d.keep_instructions = _keep(
            console,
            theme,
            "instructions",
            _source_paths(d.agent.standing_instructions),
            extra={
                "Agent name": [d.agent.name],
                "Extra instructions for the agent": (
                    [_short(d.agent.instruction)] if d.agent.instruction else []
                ),
            },
        )

    def choose_instructions(d: _Draft) -> None:
        if import_into is not None:
            d.agent.standing_instructions = _choose_imported_instructions(
                console, theme, d.agent.standing_instructions, discard=d.discard
            )
        else:
            d.agent.standing_instructions = _choose_instructions(
                console, theme, d.agent.standing_instructions
            )

    def choose_local_instructions(d: _Draft) -> None:
        d.agent.standing_instructions = _choose_local_instructions(
            console, theme, d.agent.standing_instructions, first_setup=first_setup
        )

    def ask_agent_name(d: _Draft) -> None:
        # Another agent of the file keeps its name: two agents named alike make the
        # entrypoint ambiguous. A name longer than `Agent` accepts would be saved and
        # then refused by the next `domyn run`.
        other_names = {
            str(a.get("name")) for a in (existing or {}).get("agents") or [] if isinstance(a, dict)
        } - {d.agent.name}
        resource_ids = {*CLI_RESOURCE_IDS, *declared_resources(existing or {})}
        default_name = AgentConfig().name
        while True:
            name = _ask(
                console,
                theme,
                f"Agent name (empty = {default_name})",
                d.agent.name,
                default=default_name,
            )
            if len(name) > MAX_AGENT_NAME_LENGTH:
                problem = (
                    f"{name} is {len(name)} characters long, at most "
                    f"{MAX_AGENT_NAME_LENGTH} are allowed — try a shorter name"
                )
            elif name in other_names:
                problem = f"Another agent of this config is called {name} — try another name"
            elif name in resource_ids:
                # The loader refuses an agent named like a resource.
                problem = f"{name} is the id of a resource of this config — try another name"
            else:
                break
            console.print(
                f"  {problem}",
                style=theme.style("warning"),
                highlight=False,
                markup=False,  # the name is the user's, and may hold `[`
            )
        d.agent.name = name

    def ask_instruction(d: _Draft) -> None:
        d.agent.instruction = _ask(
            console,
            theme,
            'Optional extra instruction for the agent (e.g. "Be concise and accurate")',
            d.agent.instruction,
        )

    def keep_tools(d: _Draft) -> None:
        d.keep_tools = _keep(console, theme, "tools", d.agent.tools)

    def choose_tools(d: _Draft) -> None:
        d.agent.tools = _choose_tools(
            console,
            theme,
            d.agent.tools,
            first_setup=first_setup,
            browser_binary=d.agent.browser.binary,
        )

    def keep_skills(d: _Draft) -> None:
        d.keep_skills = _keep(console, theme, "skills", _source_paths(d.agent.skills))

    def choose_listed_skills(d: _Draft) -> None:
        if import_into is not None:
            d.agent.skills = _choose_project_skills(console, theme, d.agent.skills, import_into)
        else:
            d.agent.skills = _choose_builtin_skills(console, theme, d.agent.skills)

    def choose_custom_skills(d: _Draft) -> None:
        d.agent.skills = _choose_custom_skills(console, theme, d.agent.skills)

    def choose_local_skills(d: _Draft) -> None:
        d.agent.skills = _choose_local_skills(
            console, theme, d.agent.skills, first_setup=first_skills
        )

    current_decisions = current_decisions_from(existing)
    # Only a file that declares a decision model has one to keep; without one the
    # level question alone is asked, defaulting to none.
    ask_keep_decisions = ask_keep and bool((existing or {}).get("decision_providers"))

    def keep_decisions(d: _Draft) -> None:
        key_env = current_decisions.api_key_env
        key_state = (
            "set"
            if key_env and (os.environ.get(key_env) or read_credentials().get(key_env))
            else "missing"
        )
        d.keep_decisions = _keep(
            console,
            theme,
            "decision model",
            [
                f"level: {current_decisions.level}",
                f"endpoint: {_scrub_url(current_decisions.base_url)}",
                f"model: {current_decisions.model}",
                f"API key: {f'{key_env} ({key_state})' if key_env else 'none'}",
            ],
        )

    def ask_decisions(d: _Draft) -> None:
        main_type, main_url = (
            (d.provider.type, d.provider.url) if d.keep_model else (d.provider_type, d.url)
        )
        d.decisions = _ask_decisions(
            console,
            theme,
            current_decisions,
            decision_url_default(main_type, main_url),
        )

    def say_if_memory_loses_its_decider(d: _Draft) -> None:
        if memory_loses_its_decider(existing, d.decisions, d.memory):
            console.print(
                "  with no decision model deciding what to remember, the agent "
                "saves memories itself, with its remember tool",
                style=theme.style("meta"),
                highlight=False,
            )

    def keep_memory(d: _Draft) -> None:
        d.keep_memory = _keep(console, theme, "memory settings", describe_memory(existing))
        if d.keep_memory:
            # The scope the file has and no decider: the memory manager is kept as
            # written (`_apply_memory`), unless this run removed the decision model
            # deciding for it, which makes it the agent's (`memory_loses_its_decider`).
            d.memory = MemoryChoice(scope=current_memory_from(existing).scope)
            say_if_memory_loses_its_decider(d)

    def ask_memory(d: _Draft) -> None:
        d.memory = _ask_memory(console, theme, current_memory_from(existing))
        say_if_memory_loses_its_decider(d)

    def decisions_after(d: _Draft) -> DecisionsChoice | None:
        # A kept decision model leaves `d.decisions` as `None`: the file's is in force.
        return current_decisions if d.keep_decisions else d.decisions

    def ask_memory_decider(d: _Draft) -> None:
        assert d.memory is not None
        decided_by = _ask_memory_decider(console, theme, current_memory_from(existing).decided_by)
        d.memory = d.memory.model_copy(update={"decided_by": decided_by})

    def asks_memory_decider(d: _Draft) -> bool:
        decisions = decisions_after(d)
        return bool(d.memory and d.memory.enabled and decisions and decisions.decides_memory)

    def drafted_provider(d: _Draft) -> ProviderConfig:
        """The provider the model answers describe. Not for a kept model, which answers none."""
        return ProviderConfig(
            type=d.provider_type,
            model_name=d.model_name,
            url=d.url or None,
            space_id=d.space_id or None,
            configuration_id=d.configuration_id or None,
            api_key_env=PROVIDER_HINTS.get(d.provider_type, {}).get("env", "LLM_API_KEY"),
            max_tokens=d.max_tokens,
            context_window=d.context_window,
            quant=d.quant or None,
            # Not asked: a hand edit, kept across a change of model.
            send_reasoning=provider.send_reasoning,
        )

    def check_vision(d: _Draft) -> None:
        asked = provider if d.keep_model else drafted_provider(d)
        asked_with = asked.model_dump_json()
        api_key = resolve_api_key(asked)
        if (asked_with, api_key) not in image_rejections:
            console.print(
                "  Checking whether the model reads images…",
                style=theme.style("meta"),
                highlight=False,
            )
            # No question reads the keys pressed while the model is asked: the terminal
            # would echo them, a row going back does not erase, and pass them to the next
            # question, which an impatient Enter then answered unseen. Neither is done:
            # not echoed, and dropped when the answer comes (TCSAFLUSH). Ctrl-C still aborts.
            terminal_settings = None
            if sys.platform != "win32" and sys.stdin.isatty():
                import termios

                terminal_settings = termios.tcgetattr(sys.stdin.fileno())
                silent = copy.deepcopy(terminal_settings)
                silent[3] &= ~termios.ECHO
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, silent)
            try:
                image_rejections[(asked_with, api_key)] = _image_rejection(asked)
            finally:
                if terminal_settings is not None:
                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSAFLUSH, terminal_settings)
        rejection = image_rejections[(asked_with, api_key)]
        d.vision = rejection is None
        console.print(
            "  Vision: enabled" if d.vision else f"  Vision: {rejection}",
            style=theme.style("meta"),
            highlight=False,
            markup=False,
        )

    def asks_model(d: _Draft) -> bool:
        return not d.keep_model

    def asks_domyn(d: _Draft) -> bool:
        return not d.keep_model and d.provider_type == "domyn"

    def asks_url(d: _Draft) -> bool:
        return not d.keep_model and d.provider_type not in ("domyn", LOCAL_PROVIDER)

    def asks_key(d: _Draft) -> bool:
        return not d.keep_model and d.provider_type != LOCAL_PROVIDER

    def asks_context_window(d: _Draft) -> bool:
        return not d.keep_model and d.provider_type != LOCAL_PROVIDER

    def asks_local(d: _Draft) -> bool:
        return not d.keep_model and d.provider_type == LOCAL_PROVIDER

    def runs_vision_check(d: _Draft) -> bool:
        model = provider.model_name if d.keep_model else d.model_name
        kind = provider.type if d.keep_model else d.provider_type
        # Domyn Edge does not read images, and nothing is running to ask yet.
        return bool(model) and kind != LOCAL_PROVIDER

    def asks_local_custom(d: _Draft) -> bool:
        return asks_local(d) and d.local_custom

    def say_local_choice(plan: FitPlan) -> None:
        from domyn.agents.llm.engines import human

        console.print(
            f"  Domyn Edge will run on this machine ({plan.file.quant}, "
            f"{plan.context // 1024}k context, about {human(plan.need_bytes)}). "
            "It is downloaded on the first `domyn run`, and stays running after it ends: "
            "`domyn engine stop` ends it.",
            style=theme.style("meta"),
            highlight=False,
            markup=False,
        )

    def propose_local(d: _Draft) -> None:
        """The quant and context suggested for this machine's memory, from the operating
        system alone: accepted, they are written; declined, or when there is none, the next
        two steps ask. Nothing is downloaded or started here."""
        from domyn.agents.llm.engines import ENGINE_NAME, LocalEngine, human

        engine = LocalEngine()
        recommended = engine.recommend()
        d.model_name = ENGINE_NAME
        d.url = ""
        if recommended is None:
            budget = engine.hardware().coarse_budget
            if budget > 0:
                console.print(
                    "  None of the options is estimated to fit in the memory this machine has "
                    f"for it (about {human(budget)}): choose a quant and a context window; "
                    "it may run slowly or not start.",
                    style=theme.style("warning"),
                    highlight=False,
                    markup=False,
                )
            d.local_custom = True  # The user will have to choose a custom quant and context window, there is no suggested setup
            return
        console.print(
            f"  Recommended for this machine: {recommended.file.quant}, "
            f"{recommended.context // 1024}k context, about {human(recommended.need_bytes)} "
            f"of memory ({human(recommended.file.size)} download).",
            style=theme.style("meta"),
            highlight=False,
            markup=False,
        )
        answer = _select(
            console,
            theme,
            "Use the recommended setup?",
            ["yes", "no"],
            current="yes",
            aliases={"y": "yes", "n": "no"},
            max_tries=3,
        )
        if answer is None:
            raise KeyboardInterrupt
        d.local_custom = answer == "no"
        if not d.local_custom:
            d.quant = recommended.file.quant
            d.context_window = recommended.context
            say_local_choice(recommended)

    def choose_local_quant(d: _Draft) -> None:
        from domyn.agents.llm.engines import LocalEngine, human

        engine = LocalEngine()
        model = engine.model
        descriptions = {
            file.quant: (
                f"{human(file.size)} download, about "
                f"{human(need_bytes(model, file, model.min_context))} of memory at "
                f"{model.min_context // 1024}k tokens to "
                f"{human(need_bytes(model, file, model.max_context))} at "
                f"{model.max_context // 1024}k"
            )
            for file in model.files
        }
        recommended = engine.recommend()
        # Nothing fits: open on the most quantized, the smallest.
        current = d.provider.quant or (
            recommended.file.quant if recommended else model.files[-1].quant
        )
        chosen = _select(
            console,
            theme,
            "Domyn Edge quant",
            list(descriptions),
            current=current,
            descriptions=descriptions,
        )
        if chosen is None:
            raise KeyboardInterrupt
        d.quant = chosen

    def ask_local_context(d: _Draft) -> None:
        from domyn.agents.llm.engines import LocalEngine, LocalEngineError, human

        engine = LocalEngine()
        model = engine.model
        if d.provider.context_window and d.provider.quant == d.quant:
            prefill = d.provider.context_window
        else:
            # The largest context that fits with the quant just chosen.
            recommended = engine.recommend(d.quant)
            prefill = recommended.context if recommended else model.min_context
        budget = max(engine.hardware().coarse_budget, 0)
        while True:
            raw = _ask(
                console,
                theme,
                f"Context window (tokens, {model.min_context} to {model.max_context})",
                str(prefill),
            )
            try:
                plan = engine.plan(quant=d.quant, context=int(raw), budget=budget)
            except ValueError:
                console.print(
                    f"  Not a number: {raw!r} — try again",
                    style=theme.style("warning"),
                    highlight=False,
                )
                continue
            except LocalEngineError as exc:
                console.print(
                    f"  {exc} Try again.",
                    style=theme.style("warning"),
                    highlight=False,
                    markup=False,
                )
                continue
            break
        d.context_window = plan.context
        if budget > 0 and plan.need_bytes + headroom(budget) > budget:
            console.print(
                f"  {plan.file.quant} with {plan.context} tokens of context needs about "
                f"{human(plan.need_bytes)} of memory, more than this machine has for it "
                f"(about {human(budget)}): it may run slowly or not start.",
                style=theme.style("warning"),
                highlight=False,
                markup=False,
            )
        say_local_choice(plan)

    model_steps = [
        _Step("keep model", keep_model, lambda d: ask_keep_model),
        _Step("provider", choose_provider, asks_model),
        # One connection → model sequence for every provider: where, with what key, then
        # the model, since the connection decides which models there are and the listed
        # ones are asked with it. Domyn's URL is the platform's, and its space and
        # configuration come between URL and key.
        _Step("url", ask_url, asks_url),
        _Step("platform url", ask_platform_url, asks_domyn),
        _Step("space id", ask_space_id, asks_domyn),
        _Step("configuration id", ask_configuration_id, asks_domyn),
        _Step("api key", lambda d: _ensure_api_key(console, theme, endpoint_key(d)), asks_key),
        _Step("local model", propose_local, asks_local),
        _Step("local quant", choose_local_quant, asks_local_custom),
        _Step("local context", ask_local_context, asks_local_custom),
        _Step("model", choose_model, asks_key),
        _Step("max tokens", ask_max_tokens, asks_model),
        _Step("context window", ask_context_window, asks_context_window),
        # Asks nothing, and runs for a kept model too: a config written before
        # `read_image` existed says nothing about images, and keeping its model
        # would otherwise never find out.
        _Step("vision", check_vision, runs_vision_check),
    ]
    section_steps = [
        _Step("keep instructions", keep_instructions, lambda d: ask_keep),
        _Step("agent name", ask_agent_name, lambda d: not d.keep_instructions),
        _Step("instructions", choose_instructions, lambda d: not d.keep_instructions),
        _Step(
            "instruction autodiscovery",
            choose_local_instructions,
            lambda d: not d.keep_instructions,
        ),
        _Step("extra instructions", ask_instruction, lambda d: not d.keep_instructions),
        _Step("keep tools", keep_tools, lambda d: ask_keep),
        _Step("tools", choose_tools, lambda d: not d.keep_tools),
        _Step("keep skills", keep_skills, lambda d: ask_keep),
        _Step("skills", choose_listed_skills, lambda d: not d.keep_skills),
        _Step("custom skills", choose_custom_skills, lambda d: not d.keep_skills),
        _Step("skill autodiscovery", choose_local_skills, lambda d: not d.keep_skills),
        _Step("keep decisions", keep_decisions, lambda d: ask_keep_decisions),
        # Kept, `draft.decisions` stays `None`, which leaves the file's decision model
        # exactly as written, hand-tuned thresholds included (`_apply_decisions`).
        _Step("decisions", ask_decisions, lambda d: not d.keep_decisions),
        _Step("keep memory", keep_memory, lambda d: ask_keep),
        _Step("memory", ask_memory, lambda d: not d.keep_memory),
        _Step(
            "memory decider",
            ask_memory_decider,
            lambda d: not d.keep_memory and asks_memory_decider(d),
        ),
    ]
    steps = model_steps if provider_only else [*model_steps, *section_steps]

    draft = _Draft(provider=provider, agent=agent)
    recall = _Recall()
    recall_token = _recall.set(recall)
    # On a terminal every row is counted, so going back erases up to the step gone back
    # to and asks it in its place. The caller's console is left as it was.
    screen = None
    if interactive_terminal() and console.is_terminal is True:
        from rich.console import Console

        screen = _Screen(console.file)
        console = Console(
            file=cast(IO[str], screen),
            force_terminal=True,
            color_system=console.color_system,  # type: ignore[arg-type]
        )
    screen_token = _screen.set(screen)
    # Each step that asked something, with the draft as it was before it. Ctrl-B pops back
    # to the one before and restores its draft, so a step asked again never sees its
    # own earlier answer in the draft (a custom skills folder would be listed twice):
    # only in its prompts, through `_Recall`.
    history: list[tuple[int, _Draft, int]] = []
    index = 0
    try:
        with back_key():
            while index < len(steps):
                step = steps[index]
                if not step.applies(draft):
                    index += 1
                    continue
                history.append((index, copy.deepcopy(draft), _screen_mark()))
                recall.step = step.name
                asked = recall.asked
                try:
                    step.run(draft)
                except GoBack:
                    recall.settle()
                    own = history.pop()
                    # The first question has nothing before it, and is asked again.
                    index, draft, mark = history.pop() if history else own
                    if screen is not None:
                        screen.erase_to(mark)
                    else:
                        arrow = "\u2190" if theme.capabilities.unicode else "<-"
                        console.print(f"  {arrow} back", style=theme.style("meta"), highlight=False)
                    continue
                recall.settle()
                if recall.asked == asked:
                    history.pop()  # nothing to go back to
                index += 1
    except (EOFError, KeyboardInterrupt):
        console.print("  Aborted, nothing saved.", style=theme.style("warning"), highlight=False)
        return None
    finally:
        _recall.reset(recall_token)
        _screen.reset(screen_token)

    agent = draft.agent
    new_provider = provider if draft.keep_model else drafted_provider(draft)
    new_provider = new_provider.model_copy(update={"vision": draft.vision})
    # `None` unless the wizard actually asked, so a `provider_only` run leaves
    # whatever the file says about decisions and memory exactly where it found it.
    config_dict = configuration_v1_dict_from(
        new_provider, agent, compaction, existing, draft.decisions, draft.memory
    )

    target = path or config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    # A project names its own files with ${DOMYN_PROJECT_DIR}, so the folder still
    # works moved, renamed or exported. Only when saving into the project itself.
    if project is not None and target.parent.resolve() == project.resolve():
        config_dict = in_project_terms(config_dict, project)
    # Sources are written as lists of entries; the dict returned keeps the mapping
    # everything in the CLI edits, as `read_raw_config` gives it.
    target.write_text(
        yaml.safe_dump(listed_sources(config_dict), sort_keys=False), encoding="utf-8"
    )
    if import_into is not None:
        # A file listed again after it was unlisted (the instructions question answered
        # with the project's own folder) is in the config just saved: deleting it would
        # leave the config naming a file that is gone.
        listed = [
            Path(os.path.abspath(Path(entry).expanduser()))
            for entry in _source_paths(agent.standing_instructions)
        ]
        for discarded in draft.discard:
            discarded_path = Path(os.path.abspath(discarded.expanduser()))
            if any(
                one.is_relative_to(discarded_path) or discarded_path.is_relative_to(one)
                for one in listed
            ):
                continue
            _discard_imported(discarded, import_into)

    console.print()
    console.print(f"  Saved {target}", style=theme.style("accent"), highlight=False)
    if not is_configuration_v1_usable(config_dict):
        if not new_provider.model_name:
            missing = "model"
        elif new_provider.type == "domyn" and new_provider.url:
            missing = "space id"
        else:
            missing = "url"
        console.print(
            f"  Incomplete: {missing} is still required before the agent can run",
            style=theme.style("warning"),
            highlight=False,
        )
    console.print()
    return config_dict


def render_config(console: Console, theme: Theme, config: dict[str, Any] | None) -> None:
    """Show the active configuration. Secrets are shown as present/absent only."""
    if config is None:
        console.print(
            f"  No configuration yet. Run `domyn setup` (will be written to {config_path()}).",
            style=theme.style("meta"),
            highlight=False,
        )
        return

    description = describe_configuration_v1(config)
    print_config_description(console, theme, description)
    console.print(
        f"\n  Secrets live in {credentials_path()} · /model to change model\n",
        style=theme.style("meta"),
        highlight=False,
    )
