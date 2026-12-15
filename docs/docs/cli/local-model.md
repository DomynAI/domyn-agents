---
title: Run Domyn Edge on this machine
sidebar_label: Local model
description: "Run Domyn Edge, a 4B model, on your own machine: choose the local provider in domyn setup, and domyn run downloads llama.cpp and the model, starts a server and leaves it running; domyn engine manages it"
---

# Run Domyn Edge on this machine

Domyn Edge is a 4B model that runs on a laptop. Choose **local** as the model provider and `domyn run` does the rest: it downloads [llama.cpp](https://github.com/ggml-org/llama.cpp) and the model once, starts a server, and talks to it. Nothing is sent anywhere else, and no API key is needed.

```bash
domyn setup        # Select a model provider: local
domyn run          # the first run downloads about 4 GB, then starts the server
```

## What setup asks

Nothing beyond the usual. Choosing `local` skips the URL, the API key, the model name and the context window: they belong to the machine the session runs on, not to the configuration. Setup checks that Domyn Edge fits the memory this machine has, and prints how much context it will use. It downloads nothing and starts nothing.

If the machine is too small, setup says how much memory Domyn Edge needs and takes you back to the choice of provider. On a machine it cannot run on at all (an Intel Mac, or a Linux that uses musl, such as Alpine) the option is shown as unavailable, with the reason.

The configuration it writes has no machine-specific value, so a project made with it works on another machine after [`domyn export`](configuration.md) and `domyn setup --import`:

```yaml
llm_providers:
  - name: default_provider
    type: local
    model_name: domyn-edge
    generation_params:
      max_tokens: 16000
```

## The first `domyn run`

`domyn run` looks for a server it started earlier and uses it. If there is none it:

1. checks again that Domyn Edge fits, before downloading anything (a project imported from a bigger machine is checked here);
2. finds llama.cpp, or downloads the build domyn pins, checking its checksum;
3. chooses the largest context that fits the memory free right now, from 256k tokens down to 16k, and stores the cache in a smaller form above 64k tokens;
4. downloads the model (3.9 GiB), checking its checksum, and resumes if the download was cut;
5. starts the server and waits until it answers.

Whenever a download is needed, an interactive session says what and how large, and asks once. A session nobody can answer (`run-headless`, `serve`, `connect`, or a pipe) stops instead, naming the two ways forward: run `domyn engine install` first, or pass `--allow-local-download` (or set `DOMYN_ALLOW_LOCAL_DOWNLOAD=1`).

## It stays running

The server is shared by every session and every project on the machine, and it is **left running when a session ends**, so the next one starts at once. When a session ends it says so:

```text
Domyn Edge is still running on port 19003 (256k context, about 19.5 GiB; it unloads after 15 min idle). Stop it with: domyn engine stop
```

After 15 minutes without a request the server unloads the model and frees its memory. The process stays, and the next request reloads the model, which takes a few seconds. To free everything at once, run `domyn engine stop`.

To stop it when a command ends, give `--stop-local-engine` (or `DOMYN_STOP_LOCAL_ENGINE=1`). It stops the server only if that command started it; a server that was already running is left alone. This is meant for one-shot jobs and CI.

## `domyn engine`

| Command | What it does |
|---|---|
| `domyn engine install` | Downloads llama.cpp and the model that fit this machine. Starts nothing, asks nothing. |
| `domyn engine start` | Starts the server, or finds it running, and leaves it up. |
| `domyn engine status` | Shows whether it runs, its port, quant and context, what is installed and where the log is. |
| `domyn engine stop` | Stops the server. |
| `domyn engine remove` | Stops it and deletes llama.cpp and the model. `--keep-model` keeps the 4 GB file; `--yes` skips the question. |

## Where things are

Everything the local model keeps is in your home folder's `~/.domyn`, shared by all projects, and never copied by `domyn export`:

| What | Where |
|---|---|
| llama.cpp builds | `~/.domyn/engines/llama.cpp/` |
| The running server's record and its log | `~/.domyn/engines/domyn-edge.json`, `domyn-edge.log` |
| The model | `~/.domyn/models/domyn-edge-<quant>/` |

`domyn run-headless` reads nothing else of `~/.domyn`, but it uses these folders as well, so a downloaded model is not fetched again for every task.

## Requirements and limits

- **Machines.** macOS on Apple Silicon (Metal), Linux (x64 and arm64, glibc) and Windows (x64 and arm64). Linux and Windows use the GPU through Vulkan when one is found, and the CPU otherwise; set `DOMYN_LOCAL_ENGINE_VARIANT` to `cpu` or `vulkan` to choose. CUDA builds are not used yet.
- **Memory.** About 8 GiB free for the smallest setup (16k tokens of context), and about 20 GiB for the full 256k. The context grows with the memory there is.
- **Ports.** The server uses the first free port from 19000 to 19099, on the loopback only. It asks for no key, so other users of the same machine can reach it: do not use it on a machine you share with people you do not trust.
- **The log.** If the server does not start, the error names `~/.domyn/engines/domyn-edge.log`.

## Using your own llama.cpp server instead

Any llama.cpp server works with the `vllm` provider, with no download or process of domyn's: start it yourself with `llama-server -m <file>.gguf -c <context> --jinja --alias <name>` and give its URL to `domyn setup`. Domyn reads the context the server runs with from its `/props`, so the window need not be declared.
