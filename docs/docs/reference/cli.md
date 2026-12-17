---
title: CLI commands
sidebar_label: CLI commands
description: "Every domyn command and its options"
---

# CLI commands

The `domyn` command is installed with the package (see [Installation](../getting-started/installation.md)). Every command accepts `-h` / `--help`.

| Command | What it does |
|---|---|
| [`domyn run`](#domyn-run) | Chat with an agent in the terminal |
| [`domyn run-headless`](#domyn-run-headless) | Carry out one task with nobody to answer and no follow-up, then exit |
| [`domyn setup`](#domyn-setup) | Choose the provider, model and agent of `domyn run` |
| [`domyn init`](#domyn-init) | Create a new project with an example agent |
| [`domyn skills`](#domyn-skills) | List the skills the configuration loads |
| [`domyn skill`](#domyn-skill) | Show a skill, or stop loading it |
| [`domyn export`](#domyn-export) | Save the configuration, with its skills and instructions, into a new folder to share |
| [`domyn clean`](#domyn-clean) | Delete old conversations (with their files) and memories |
| [`domyn serve`](#domyn-serve) | Serve an agent over HTTP, in chats, from Kafka topics or on a relay |
| [`domyn connect`](#domyn-connect) | Connect an agent to the Domyn platform as a relay worker |

The commands available inside a `domyn run` session, such as `/model` or `/resume`, are listed in [Sessions and commands](../cli/sessions.md).

## Global options

Given before the command: `domyn --log-level DEBUG run`.

| Option | Type | Default | Description |
|---|---|---|---|
| `--log-level` | `str` | `WARNING` for `run`, `run-headless`, `setup`, `init`, `skills` and `skill`; `INFO` for the servers | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. Any other value is taken as `INFO`. |
| `--version` | | | Prints the version and exits. |

## Environment

Before running any command, `domyn` reads a `.env` file from the current directory or the nearest parent directory that has one, then `~/.domyn/credentials`, where the setup wizard saves API keys. A variable already set in the environment is never replaced, and `.env` comes before the credentials file. These variables are what `${VAR}` in a [YAML configuration](../guides/configuration.md) refers to. With `--project`, the project's own `credentials` file is read first, and `~/.domyn/credentials` supplies only the keys the project does not set.

The credentials file's entries go into the environment of every program `domyn` starts, so only names shaped like a secret's are loaded: those with `KEY`, `TOKEN`, `SECRET` or `PASSWORD` as a whole part of the name — separated by `_` or at either end — as in `OPENAI_API_KEY`, `GITHUB_TOKEN` or `AWS_ACCESS_KEY_ID`. Any other name is skipped with a warning — set it in your shell or a `.env` file instead, or rename it. That is what keeps an entry from setting `PYTHONPATH`, `LD_PRELOAD` or `BASH_ENV`.

`run`, `setup`, `skills`, `skill` and `export` take `--project <name>` to work on a [project](../cli/configuration.md#projects), a separate configuration, instead of the default one in `~/.domyn`. A name means `~/.domyn/projects/<name>`; a value containing `/` or starting with `.` or `~` is the path of a project folder.

## `domyn run`

```bash
domyn run [FILE] [MESSAGE] [OPTIONS]
```

Opens a chat session with an agent. See [Sessions and commands](../cli/sessions.md) for the session itself.

| Argument | Description |
|---|---|
| `FILE` | A `.py` or `.yaml` file defining the agent. Without it, the agent configured in `~/.domyn/config.yaml`; the first time, the setup wizard runs before the session. |
| `MESSAGE` | Sent as the first message of the session. |

From a Python file, the agent is the one that is not a sub-agent of another; from a YAML file, its `entrypoint`.

| Option | Type | Default | Description |
|---|---|---|---|
| `--agent-name`, `-a` | `str` | | The variable holding the agent, when a Python file defines more than one. |
| `--resume` | flag | off | Continues a past conversation: `--resume <conversation_id>`, or `--resume` alone to choose one from a list. The id takes the place of `MESSAGE`, so the two cannot be combined. For a conversation started from a file, give the same `FILE`. Without `--project`, an id kept in a project's history is found there. |
| `--skills` | `path` | | Loads the [skills](../guides/skills.md) in a folder (or one skill's folder or `.md` file) besides the configuration's, for this session only; repeat it for several. A skill of the same name there wins over the configuration's. The path must exist and not be a symbolic link; one that holds the home folder or overlaps `~/.domyn` or the project's folder is not loaded, with a warning. Refused with a Python `FILE`. |
| `--expand-skills` | flag | off | Gives the model every [skill](../guides/skills.md) in full up front, instead of an index it reads from on demand. Uses more of the context window. |
| `--skill-sections` | flag | off | Lists each skill's sections in the index. Uses more of the context window. |
| `--verbose`, `-v` | flag | off | Shows internal events: model calls, hooks, hand-offs. Remembered like `/verbose`: later sessions start with it on until you turn it off with `/verbose`. |
| `--no-banner` | flag | off | Skips the startup banner. |
| `--project` | `str` | | Runs a [project](../cli/configuration.md#projects) instead of the default configuration. The banner shows its name. |
| `--voice` | flag | off | Starts with push-to-talk on, as `/voice` does: hold the space bar to speak. Needs the `audio` extra. See [Talking instead of typing](../cli/sessions.md#talking-instead-of-typing). |

The skills and the [standing instructions](../guides/standing-instructions.md) are those the configuration declares; `--skills` adds skill folders for one session, and no option removes any.

When the session ends, it prints the conversation id and the command that resumes it, with `FILE` when the session was started from one: `domyn run agent.yaml --resume <conversation_id>`.

## `domyn run-headless`

```bash
domyn run-headless [TASK] --model_url URL --model_name NAME [OPTIONS]
domyn run-headless [TASK] --config FILE [OPTIONS]
```

Carries out one task with nobody to answer and no follow-up, then exits: every tool call is approved, the agent is told it works alone, and the session ends when its turn does. It reads no configuration from `~/.domyn` and needs no `domyn setup`: the configuration is built from the options below, or is the file `--config` names. See [Unattended tasks](../cli/run-headless.md).

| Argument | Description |
|---|---|
| `TASK` | The task. Or `--prompt-file`, to keep it off the command line. |

| Option | Type | Default | Description |
|---|---|---|---|
| `--prompt-file` | path | | Reads the task from this file, or from standard input for `-`. Cannot be combined with `TASK`. |
| `--config`, `-c` | path | | A configuration file to run as written instead of building one, copied into the state folder. The options from `--model_url` to `--workspace` below cannot be given with it. Its `${VAR}` references are also read from `~/.domyn/credentials`. |
| `--model_url` | `str` | required without `--config` | The OpenAI-compatible endpoint: `http://host:8000`, `…/v1` or `…/v1/chat/completions`. |
| `--model_name`, `-m` | `str` | required without `--config` | The model's name on the endpoint. |
| `--api-key-env` | `str` | | The environment variable holding the endpoint's key. Without it no key is sent; a variable that is not set is an error. |
| `--context-window` | `int` | asked of the endpoint | The model's context window in tokens. |
| `--max-tokens` | `int` | the endpoint's | The longest reply to ask for. Compaction keeps that much room for it under the window; above half the window, it is lowered to half. |
| `--compaction-max-tokens` | `int` | `128000` | The size the model is asked to keep its context under, with `compact_context`, even when the window holds more. The automatic compaction waits until a request would not fit the window. |
| `--compaction-prune-target` | `float` | `0.8` | When compacting, summarize the older conversation unless dropping old tool outputs alone brings the request under this share of the threshold, 0 to 1. |
| `--temperature` | `float` | the endpoint's | Sampling temperature. |
| `--reasoning-effort` | `str` | `default` | Sent as `reasoning_effort` on every call, such as `low`, `medium` or `high`. `default` sends none. |
| `--max-iterations` | `int` | `1000` | The most model calls in the turn. |
| `--instructions` | path | | A file whose text replaces the built-in standing instructions. |
| `--no-instructions` | flag | off | Runs with no standing instructions. Cannot be combined with `--instructions`. |
| `--workspace` | `str` | none | The only folder the file tools may read and write under, and the one commands start in. Without it, commands start in the current folder and the file tools reach the whole machine. |
| `--state-dir` | path | a new temporary folder | The folder for the session's configuration, conversation history and tools' working files. Never `~/.domyn`. |
| `--verbose`, `-v` | flag | off | Shows internal events: model calls, hooks, hand-offs. |

The exit code is `0` once the turn has ended, `130` when it is interrupted, `2` for a mistake on the command line and `1` when the agent cannot be built.

## `domyn setup`

```bash
domyn setup [--show] [--project NAME] [--import FOLDER]
```

Runs the setup wizard: provider, model and API key, standing instructions, built-in tools and skills, saved to `~/.domyn/config.yaml` and, for the key, `~/.domyn/credentials`. Run again over an existing configuration, it shows each part and asks whether to keep it. See the [CLI quickstart](../getting-started/quickstart-cli.md) and [Configuring the CLI](../cli/configuration.md).

| Option | Description |
|---|---|
| `--show` | Prints the active configuration and exits. |
| `--project` | Sets up a [project](../cli/configuration.md#projects) instead of the default configuration, creating it if it does not exist. |
| `--import` | Creates a new project from a folder made by `domyn export`, named after the folder unless `--project` gives a name. The wizard shows each exported setting and asks whether to keep it; when you do not keep the skills, it also offers the built-in skills the export does not include, unticked. It warns when the export was made by another version of domyn-agents, or does not say which. Cannot be combined with `--show`. |

## `domyn init`

```bash
domyn init [PROJECT_NAME] [--directory DIR] [--force]
```

Creates a new project with `uv`: a `pyproject.toml` that depends on `domyn[cli]`, an example `agent.py` with two tools, a `README.md` and a `Dockerfile` that runs `domyn serve agent.py`, then installs the dependencies with `uv sync`. `uv` must be installed. Without `PROJECT_NAME`, it asks for one.

| Option | Type | Default | Description |
|---|---|---|---|
| `--directory`, `-d` | `str` | `./PROJECT_NAME` | Where to create the project. |
| `--force`, `-f` | flag | off | Deletes the directory first if it exists and is not empty. Without it, `init` stops. |

Then set the provider in `agent.py` and run `uv run domyn run agent.py`.

## `domyn skills`

```bash
domyn skills
```

Lists the [skills](../guides/skills.md) `~/.domyn/config.yaml` loads, whatever the current directory, or a project's with `--project`: their names, descriptions, sections and files, and why any is unavailable. A relative path in the configuration is read from the current directory, as `domyn run` reads it.

| Option | Type | Description |
|---|---|---|
| `--project` | `str` | Uses a [project](../cli/configuration.md#projects)'s configuration. |

## `domyn skill`

```bash
domyn skill show|remove NAME
```

Works on the skills the global `~/.domyn/config.yaml` loads, whatever the current directory, or a project's with `--project`.

| Action | Description |
|---|---|
| `show` | Prints the skill: its file, its sections and its text. `NAME#SECTION` prints one `##` section. |
| `remove` | Removes the entry that names the skill, its folder or its `.md` file, from the configuration. No file is deleted. A skill loaded through a listed folder, such as `./.domyn/skills`, has no entry of its own: nothing is removed, and the command says how to stop loading it. |

| Option | Description |
|---|---|
| `--project` | Uses a [project](../cli/configuration.md#projects)'s configuration. |

## `domyn export`

```bash
domyn export FOLDER [--config FILE] [--project NAME]
```

Saves the configuration into the new folder `FOLDER`, with the skills and standing instructions it uses, so it can be shared or run elsewhere. The folder is a [project](../cli/configuration.md#projects): run it where it is with `domyn run --project FOLDER`, move it to `~/.domyn/projects/<name>` and run `domyn run --project <name>`, or create a new project from it with `domyn setup --import FOLDER`.

| Option | Type | Default | Description |
|---|---|---|---|
| `--config` | path | the one `domyn run` uses | The configuration file to export. |
| `--project` | `str` | | Exports a project instead of the default configuration. |

A skill is copied as its `SKILL.md` plus the files its `external_files` lists; anything else in its folder is left out and named in the report. API keys, approvals, remembered settings (`state.yaml`) and conversation history are never copied: a key written in the configuration is replaced by a `${VAR}` reference, and the report names the variables to set. `FOLDER` must not exist, or be empty. The folder also gets a hidden `.info` file with the version of domyn-agents, the date, the Python version and the platform, which `domyn setup --import` checks. `/export FOLDER` does the same from inside a session.

## `domyn clean`

```bash
domyn clean (--older-than DAYS | --all) [--conversations] [--memory] [--dry-run] [--yes] [--project NAME]
```

Deletes past conversations from the history, and the files the agent created for them: the virtual environment and `output/` folder of each one, under `conversations/<id>/`. Both grow without limit otherwise, and the environments are the larger part. The history file is compacted afterwards, so the space is given back. A deleted conversation cannot be resumed. With `--memory` it deletes memories too, or only those.

It works on one history: the default one in `~/.domyn`, or a [project](../cli/configuration.md#projects)'s with `--project`. It says which folder it is about to clean, and asks before deleting.

| Option | Type | Default | Description |
|---|---|---|---|
| `--older-than` | `int` | | Deletes what is older than this many days: conversations not used for that long (a folder with no conversation in the history is deleted too, once it is as old) and, with `--memory`, memories written that long ago. |
| `--all` | flag | off | Deletes everything of the chosen kind. One of `--older-than` and `--all` is required. |
| `--conversations` | flag | on | Cleans conversations and their files. This is the default; it only needs naming to be combined with `--memory`. |
| `--memory` | flag | off | Cleans memories: the entries of the history's own `memory.md` (the project's, or `~/.domyn/memory.md` without `--project`), by the date each was written. A memory kept in another file, such as the global one a project learns into, is not reached: run without `--project` for that. Alone, conversations are left out. A bullet written by hand has no date and counts as written when the file last changed. Lines that are not entries (the heading, notes) stay. |
| `--dry-run` | flag | off | Says what would be deleted, and deletes nothing. |
| `--yes`, `-y` | flag | off | Does not ask first. Without a terminal to ask on, the command refuses to run without it. |
| `--project` | `str` | | Cleans a project's history instead of the default one. |

`--older-than` and `--all` apply to whatever you choose: `domyn clean --memory --older-than 90` forgets memories older than three months and leaves every conversation; `domyn clean --conversations --memory --all` empties both. To drop single memories, use `/memory forget`. Approvals, background-process logs and browser files are never touched.

## `domyn serve`

```bash
domyn serve FILE                                # over HTTP
domyn serve config.yaml --channel multi         # the channels in the file's serve block
domyn serve FILE_OR_MODULE:SYMBOL --channel relay
```

Runs an agent as a service. It is not listed by `domyn --help`, but `domyn serve --help` works. See [Serving an agent](../guides/serving.md) for the channels, the `serve` block and what each channel does.

| Option | Environment variable | Type | Default | Description |
|---|---|---|---|---|
| `--channel`, `-c` | | `str` | `rest` | `rest`: a local HTTP server. `multi`: the channels listed under `serve.channels` in the YAML file. `relay`: a relay channel, as [`domyn connect`](#domyn-connect). |
| `--host` | | `str` | `0.0.0.0` | With `rest`, the address to listen on. |
| `--port` | | `int` | `8000` | With `rest`, the port to listen on. |
| `--agent-name` | | `str` | | With `rest` and a `.py` file, the agent to serve. Without it, the root agent is found. |
| `--max-concurrency` | | `int` | `8` | With `multi` and `relay`, turns run at the same time. Beyond that, as many more wait, and further requests are refused. |
| `--platform-tools` / `--no-platform-tools` | | flag | on when the SDK is installed, else off | With `multi` and `relay`, as for [`domyn connect`](#domyn-connect). |
| `--tool-refresh-interval` | | `float` | `0` | With `multi` and `relay`, as for [`domyn connect`](#domyn-connect). |

With `relay`, the options of [`domyn connect`](#domyn-connect) apply too: `--channel-id`, `--space-id`, `--configuration-id`, `--base-url`, `--target` and `--targets-file`, with the same environment variables. With `multi`, `--targets-file` lists the relay channels and `serve.channels` the others.

## `domyn connect`

```bash
domyn connect MODULE:SYMBOL --channel-id ID --base-url HOST
```

Serves an agent or a LangGraph graph on a relay channel, for a `DelegateAgent` in another application to call. `domyn expose` is an older name for the same command, still accepted. It needs the [platform SDK](../getting-started/installation.md#the-domyn-platform-sdk), which provides the relay's address and headers. See [Remote agents](../guides/remote-agents.md) for the argument, the relay, and LangGraph graphs.

| Option | Environment variable | Type | Default | Description |
|---|---|---|---|---|
| `--channel-id` | `DOMYN_CHANNEL_ID` | `str` | | Channel to serve. |
| `--space-id` | `DOMYN_SPACE_ID` | `str` | | Space the channel belongs to. |
| `--configuration-id` | `DOMYN_CONFIGURATION_ID` | `str` | | Configuration of the space to use. Optional. |
| `--base-url` | `DOMYN_BASE_URL` | `str` | | Relay host, with an optional port. The relay is reached at `wss://<host>/relay/v1/ws`, or `ws://` for `localhost`, `127.0.0.1` and `::1`. |
| `--target` | | `str` | | Serves several channels from one process, each with an agent of its own ([Several channels](../guides/remote-agents.md#several-channels)). Repeatable; each is `channel_id=…,space_id=…,base_url=…,configuration_id=…`, where only `channel_id` is required. `space_id` and `base_url` default to `--space-id` and `--base-url`; `configuration_id` defaults to `--configuration-id` only when the target sets no `space_id`. |
| `--targets-file` | | `path` | | A YAML file listing the channels, read again every 10 seconds: a channel added starts, one removed stops once its running turns end ([Adding and removing spaces while serving](../guides/remote-agents.md#adding-and-removing-spaces-while-serving)). Not with `--target`. |
| `--max-concurrency` | | `int` | `8` | Turns run at the same time. Beyond that, as many more wait, and further requests are refused. |
| `--platform-tools` / `--no-platform-tools` | | flag | on when the SDK is installed, else off | Adds to the entrypoint agent every tool the platform offers that it does not already declare. `--platform-tools` without the SDK stops and names the version it needs. |
| `--tool-refresh-interval` | | `float` | `0` | With `--platform-tools`, looks for new platform tools every this many seconds. `0` never does. |

`DOMYN_API_KEY` must be set; it is sent to the relay in the `api-key` header.
