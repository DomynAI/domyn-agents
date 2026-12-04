<div align="center">

<picture>
  <source srcset="docs/static/img/logo-white.svg" media="(prefers-color-scheme: dark)">
  <source srcset="docs/static/img/logo.svg" media="(prefers-color-scheme: light)">
  <img src="docs/static/img/logo.svg" alt="Domyn" height="60">
</picture>

The agent harness that gets real work done on your computer, fast, safely and under your control.

[![CI](https://github.com/domynai/domyn-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/domynai/domyn-agents/actions/workflows/ci.yml)
[![Coverage](https://github.com/domynai/domyn-agents/raw/coverage-badge/coverage-badge.svg)](https://github.com/domynai/domyn-agents/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)](https://github.com/domynai/domyn-agents/actions/workflows/ci.yml?query=branch%3Amain)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-domynai.github.io-blue)](https://domynai.github.io/domyn-agents/)
[![Built by Domyn](https://img.shields.io/badge/built%20by-Domyn-0000FF)](https://domyn.com)

[Documentation](https://domynai.github.io/domyn-agents/) · [Examples](examples/) · [Contributing](CONTRIBUTING.md)

</div>

---

Domyn Agents turns any AI model into an assistant that works for you. It is great for coding, research and automation, and for complex tasks with many steps. Getting started takes one command and a minute of setup, and it works with any model, from Domyn's own to open models and hosted APIs. Performance is top level: fast, accurate and dependable on real work, and it keeps costs low by using your model efficiently, even on long tasks.

What sets it apart is that you stay in control. It is secure by design: it asks for your approval before it changes a file or runs a command, and what it runs is kept inside a container by default, away from your passwords, keys and personal files. It is enterprise grade and production ready, from your laptop to your company.

<br>

<div align="center">
  <img src="docs/static/img/demo.gif" alt="Domyn Agents running in the terminal" width="640">
</div>

## Installation

Domyn Agents is published on PyPI as part of `domyn` (the GitHub repository is `domyn-agents`).

For the terminal agent, install the `domyn` command. On macOS (Apple Silicon) and Linux, the installer brings its own Python:

```sh
curl -fsSL https://github.com/domynai/domyn-agents/releases/latest/download/install.sh | sh
```

On Windows (x64 and ARM64), in PowerShell; domyn runs commands in Git Bash, so it also needs [Git for Windows](https://git-scm.com/download/win):

```powershell
irm https://github.com/domynai/domyn-agents/releases/latest/download/install.ps1 | iex
```

or install it with [uv](https://docs.astral.sh/uv/), on Python 3.12 or later:

```sh
uv tool install "domyn[cli]"
```

To install the development version from the repository instead, use `uv tool install "domyn[cli] @ git+https://github.com/domynai/domyn-agents"`.

To build agents in a Python project (Python 3.12 or later), add it as a dependency:

```sh
uv add domyn
```

With pip, run `pip install "domyn[cli]"`. Agents import from `domyn.agents` (`from domyn.agents import Agent, Runner`). Optional extras add integrations: `tracing` (OpenTelemetry), `langchain`, `langgraph`, `slack`, `telegram`, `kafka` (the Kafka channel of `domyn serve`) and `audio` (local speech to text).

## Getting started

Start it in the directory you want to work on:

```sh
domyn run
```

The first time, a setup wizard asks for a provider, a model and an API key, and saves them under `~/.domyn/`. Then you chat with the agent. It can read the files in this directory freely, and it asks for your approval before it writes a file or runs a command: once, for the rest of the conversation, in this project, or always.

Conversations are saved, and `domyn run --resume` picks one up where you left it. Type `/help` in a session to see its commands. See [Interactive sessions](docs/docs/cli/sessions.md).

Domyn Agents is not only a CLI tool: it is a full-fledged framework. Build your own agents in Python or YAML, with your tools, sub-agents and approval rules, then run them with the same `domyn run` or embed them in your own application. See the [documentation](https://domynai.github.io/domyn-agents/) or the [examples](examples/README.md).

## Features

- **[Any model](docs/docs/guides/llm-providers.md)**: vLLM, OpenAI, Anthropic, Cerebras, OpenRouter or any OpenAI-compatible endpoint, with native tool calling or a prompt-based protocol for endpoints without it.
- **[Tools](docs/docs/guides/tools.md)**: Python functions, streaming tools, remote MCP servers, and built-in file and shell tools confined to a workspace.
- **[Containerized backend](docs/docs/cli/tools-and-approvals.md#running-the-tools-in-a-docker-container)**: run commands, file tools and the browser are containerized by default, while the orchestration loop remains outside.
- **[Multi-agent](docs/docs/guides/orchestration.md)**: agents hand work to each other, with control over what each one sees and whom it can call. [Remote agents](docs/docs/guides/remote-agents.md) take part like local ones.
- **[Human in the loop](docs/docs/guides/approvals.md)**: a tool can wait for approval, remembered for one call, a conversation or longer, and rules or hooks can decide some calls on their own.
- **[Skills](docs/docs/guides/skills.md)**: teach agents reusable know-how with `SKILL.md` files, loaded only when a task needs them.
- **[Standing instructions](docs/docs/guides/standing-instructions.md)**: `SOUL.md` and `AGENTS.md` files that shape every conversation.
- **[Long conversations](docs/docs/guides/context-compaction.md)**: the conversation is compacted before it outgrows the model's context window.
- **[Hooks](docs/docs/guides/hooks.md)**: run your code before and after agents and tools, to log, validate or change what they do.
- **[Persistent memory](docs/docs/guides/conversations-and-memory.md)**: agents remember facts across conversations, in a markdown file you can edit.
- **[Vision](docs/docs/cli/tools-and-approvals.md)**: with a model that supports vision, the agent can read images from the workspace or attached to a message.
- **[Decision models](docs/docs/guides/decision-models.md)**: a small model answers typed questions with probabilities, for example to pick skills or judge approvals. Off unless configured.
- **[A full framework](docs/docs/guides/tools.md)**: a Python library you can import into your own application. Agents, tools, hooks and memory managers are classes you can use and subclass, and a subclass registers itself so a YAML config can name it.

## Documentation

The [documentation](https://domynai.github.io/domyn-agents/) has guides for the terminal agent and for building agents, and a reference for the [CLI](docs/docs/reference/cli.md), the [YAML schema](docs/docs/reference/yaml-schema.md) and the [event types](docs/docs/reference/events.md).

## Contributing

Contributions are welcome. Search the issues first; anything beyond a small fix starts from an issue a maintainer has accepted. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to propose a change, set up the environment, run the tests and the checks, and build the documentation site. If you work with a coding agent, have it follow [AGENTS.md](AGENTS.md). Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

To report a security vulnerability, see [SECURITY.md](SECURITY.md) rather than opening an issue.

## License

Domyn Agents is released under the [Apache License 2.0](LICENSE).
