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

Choosing `local` skips the URL, the API key, the model name and the image check. Instead, setup suggests a quant and a context window for the memory this machine has, and asks whether to use them:

```text
Recommended for this machine: bf16, 128k context, about 21.1 GiB of memory (7.3 GiB download).
Use the recommended setup?
```

The suggestion tries `bf16`, the lossless quant, at 256k, 128k and 64k tokens of context, then `q8_0` at the same three: the first that fits is suggested. The KV cache is always stored as `f16`.

Enter takes the suggestion. Answer no to choose instead: first the quant (`bf16`, the lossless one, or `q8_0`, half the size), each shown with its download size and the memory it needs from the smallest context to the largest; then the context window, as a number of tokens from 16384 to 262144, opened on the largest that fits the quant chosen. A context over the estimate is still accepted, with a warning: the estimate is cautious, and the server is the one that finds out. When nothing is estimated to fit, setup says so and asks the quant and the context directly. Setup downloads nothing and starts nothing. On a machine it cannot run on at all (an Intel Mac, or a Linux that uses musl, such as Alpine) the provider is shown as unavailable, with the reason.

The choice is written to the configuration, so the same configuration runs the same model with the same context on every machine, and a project made with it does too after [`domyn export`](configuration.md) and `domyn setup --import`:

```yaml
llm_providers:
  - name: default_provider
    type: local
    model_name: domyn-edge
    quant: q8_0             # q8_0, or bf16: the lossless one, twice the size
    context_window: 262144  # from 16384 to 262144 tokens
    generation_params:
      max_tokens: 16000
```

Both keys are required, and a value the model does not have is refused when the configuration loads. To change them, run `domyn setup` again (or `/model` in a session), or edit the file.

## The first `domyn run`

`domyn run` starts the quant and context the configuration names, and nothing else. It looks for a server it started earlier first (see below). If there is none it:

1. finds llama.cpp, or downloads the build domyn pins, checking its checksum;
2. compares the estimate with the memory llama.cpp reports, and warns when it may not fit: it starts anyway, since only the server can tell;
3. downloads the model (3.9 GiB for `q8_0`), checking its checksum, and resumes if the download was cut. A model already downloaded is used as it is; it is downloaded again when a domyn update pins another file, or when domyn has no record of the checksum it checked (a model downloaded by an earlier version). In that last case a file that is already right is checked and kept, not fetched again;
4. starts the server with exactly that context (the KV cache stored as `f16`) and waits until it answers.

If the server does not start, the error says why, with the end of its log, and suggests `domyn setup` to choose a smaller quant or context window.

Whenever a download is needed, an interactive session says what and how large, and asks once. A session nobody can answer (`serve`, `connect`, or a pipe) stops instead, naming the two ways forward: run `domyn engine install` first, or pass `--allow-local-download` (or set `DOMYN_ALLOW_LOCAL_DOWNLOAD=1`). `run-headless` downloads without asking, since nobody answers it even when a terminal is attached; `--no-allow-local-download` (or `DOMYN_ALLOW_LOCAL_DOWNLOAD=0`) makes it stop instead.

## It stays running

The server is shared by every session and every project on the machine, and it is **left running when a session ends**, so the next one starts at once.

A session uses a running server when it runs the same quant with at least the context the configuration asks for. With a larger context it is used, with a warning: it holds more memory than this configuration needs, and the session still uses the window its own configuration declares. A server running another quant, or a smaller context, is not used: the session stops and says what runs and what was asked for, and `domyn engine stop` ends it (and any session using it) so the next run starts the right one.

When a session ends it says the server is still running:

```text
Domyn Edge is still running on port 19003 (128k context, about 21.1 GiB; it unloads after 15 min idle). Stop it with: domyn engine stop
```

After 15 minutes without a request the server unloads the model and frees its memory. The process stays, and the next request reloads the model, which takes a few seconds. To free everything at once, run `domyn engine stop`.

To stop it when a command ends, give `--stop-local-engine` (or `DOMYN_STOP_LOCAL_ENGINE=1`). It stops the server only if that command started it; a server that was already running, or that another command started meanwhile, is left alone. This is meant for one-shot jobs and CI, which is why `run-headless` does it by default; `--no-stop-local-engine` (or `DOMYN_STOP_LOCAL_ENGINE=0`) leaves the server running.

## `domyn engine`

| Command | What it does |
|---|---|
| `domyn engine install` | Downloads llama.cpp and the model: `--quant`, else the one suggested for this machine. Starts nothing, asks nothing. |
| `domyn engine start` | Starts the server with `--quant` and `--context` (else the suggestion for this machine), or finds it running, and leaves it up. |
| `domyn engine status` | Shows whether it runs, its port, quant and context, what is installed and where the log is. |
| `domyn engine stop` | Stops the server. Only the one recorded in `~/.domyn/engines/` that still answers as Domyn Edge: a record left behind by a crash or a reboot is cleared and nothing is stopped, since its process number may now belong to another program. |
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
- **Memory.** About 9 GiB for the smallest suggested setup (`q4_k_m`, 64k tokens of context), and about 35 GiB for the largest (`bf16`, 256k), plus room for the rest of the machine. A smaller context, down to 16k, can be chosen by hand. Setup shows the estimate of every option.
- **Ports.** The server uses the first free port from 19000 to 19099, on the loopback only. It asks for no key, so other users of the same machine can reach it: do not use it on a machine you share with people you do not trust.
- **The log.** If the server does not start, the error names `~/.domyn/engines/domyn-edge.log`.

## Using your own llama.cpp server instead

Any llama.cpp server works with the `vllm` provider, with no download or process of domyn's: start it yourself with `llama-server -m <file>.gguf -c <context> --jinja --alias <name>` and give its URL to `domyn setup`. Domyn reads the context the server runs with from its `/props`, so the window need not be declared.
