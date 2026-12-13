---
title: Files, commands and approvals
sidebar_label: Files, commands and approvals
description: "The file, command and browser tools of the CLI agent, the workspace they are confined to, and how you approve what the agent does"
---

# Files, commands and approvals

The agent the setup wizard configures can work in the directory you start the session from: it reads and edits files and runs commands there, and it can browse the web. This page covers what it can reach and how you stay in control of what it changes.

## The tools

The setup wizard asks which sets of tools the agent gets, with all three ticked the first time. Untick one to leave it out:

| Set | Tools | Approval |
|---|---|---|
| `files` | `read_file`, `list_dir`, `glob_files`, `grep` | Never asked: they only read |
| | `write_file`, `append_file`, `edit_file` | Asked for every file |
| `shell` | `run_command` | Asked for every command |
| `browser` | `browser_snapshot`, `browser_read`, `browser_scroll`, `browser_back` | Never asked: they read the page that is open |
| | `browser_open` | Asked for every page |
| | `browser_click`, `browser_type`, `browser_press` | Asked for every action |

`read_file` also reads documents: PDF, Word, Excel, PowerPoint, OpenDocument, RTF and EPUB files are converted to text on your machine. A PDF is read page by page. A scanned page is read from the text its scanner recognized, when the scanner left it in the file; otherwise it is not read, nor is the content of a large image, and the agent is told which pages and images were left out.

With a model that reads images, `files` also has `read_image`, never asked: the agent gives it an image in the workspace, or one you [attached](sessions.md#attaching-images) to a message, and a question, and gets the answer in text. The image is sent to the model in a request of its own and is not kept in the conversation. In a [Docker container](#running-the-tools-in-a-docker-container) the image is read there, like the other file tools, so it can be one a command made in the container; the request to the model still goes from your terminal. Setup finds out whether the model reads images by sending it a small one, and says so under the model's settings (`Vision: enabled`); `/model` asks again for the new model, and `/config` shows the answer. A model changed by editing `config.yaml` keeps the old answer until `domyn setup` runs again.

An agent you run from your own file has only the tools you gave it, not these.

A tool result too long to send to the model whole is cut down to its start and its end, and the agent is told how to read the rest with `read_tool_result`. That tool is in no set and is never asked: it only reads results already in the conversation.

### The workspace

The directory you start the session from is the agent's **workspace**. The file tools cannot reach anything outside it, even with your approval, and that includes a symbolic link inside the workspace that points outside. The one exception is the folders of the [skills](../guides/skills.md) the agent loads, so it can read a skill's files and edit a skill when you ask; writing there still needs your approval. Your standing instructions are not part of it when they are outside the workspace. To give the agent a project, `cd` into it before you run `domyn`.

Commands also start in the workspace, but a command can reach any path you could reach yourself. That is why every command asks for approval.

On Windows, commands run in Git Bash, never in `cmd.exe` or PowerShell, so the agent writes them as on macOS and Linux and they are approved as written. Git Bash comes with [Git for Windows](https://git-scm.com/download/win); without it the session still starts, and each command says what to install. To use a Git Bash that is not in the usual place, set `DOMYN_GIT_BASH_PATH` to its `bash.exe`.

### What commands can see

- **Their own Python environment.** Each conversation gets a virtual environment under `conversations/<conversation_id>/venv` next to your conversation history: in the project's folder when you run one with `--project`, otherwise in `~/.domyn`. So a package the agent installs stays there and cannot break the environment you run `domyn` from. To let commands use your own environment instead, for example when the agent works on that project, set `isolate_environment: false` (see [Configuring the CLI](configuration.md)).
- **Only safe environment variables.** Commands see a fixed set such as `PATH` and `HOME`, not your API keys or anything loaded from `.env`. To pass a variable through, list its name under `allowed_env`.

### Long-running commands

A command that is still running after its timeout (two minutes unless the agent asks for more) is not killed. It continues in the background, and the agent gets a handle to check on it later or stop it. The agent can also start a command in the background from the outset, such as a server or a file watcher, and gets its handle at once. `/ps` lists these commands and `/stop <handle>` stops one.

A command detached by the shell itself, with `&`, `disown` or `setsid -f`, gets no handle: it does not appear in `/ps` and cannot be stopped with `/stop`. The agent is told so when it runs one. They keep running after the session ends, and the session tells you which ones are still running when you leave.

### Running the tools in a Docker container

By default (`backend: auto`), the agent still runs in your terminal, and so do its approvals. What the agent's tools do moves into a Docker container that can write nothing of yours except the workspace: the commands it runs, its file tools and its browser. A file a command downloads is a file `read_file` reads, and a path a skill names means the same thing to all of them. This needs Docker (or Podman, with `docker_binary`) running on your machine.

If Docker is not installed or not running, or its image cannot be pulled, `domyn run` still starts, warns you, and runs everything on your machine instead. The line under the banner says which one you got (`tools: docker` or `tools: this machine`). Start Docker and run `domyn run` again to use the container. The value of `backend` says what you want:

| Value | Meaning |
|---|---|
| `auto` | A container when Docker works, this machine, with a warning, when it does not |
| `docker` | Always a container: `domyn run` does not start without Docker |
| `local` | Always this machine, with no warning |
| `ssh` | A server you reach with `ssh`: see [Running the tools on a server](#running-the-tools-on-a-server) |

If Docker stops during a session, a command fails with a message; the session does not switch to your machine half way, because the files and packages of the conversation are in the container. Restart `domyn run` to choose again.

On Windows the container is not used yet: `auto` runs the tools on your machine, in Git Bash, and says so, and `docker` does not start.

**Choosing which backends exist.** Whoever starts domyn can set the environment variable `DOMYN_ALLOWED_BACKENDS` to a JSON list: `["local"]` (Docker is never used, and its code is not even loaded), `["docker"]`, `["ssh"]`, `[]` (none), or `["local", "docker", "ssh"]`, the same as leaving it unset. No configuration can use a backend that is not listed. `auto` is not in the list: it picks between the two, so with `["local"]` it is your machine, and with `["docker"]` it refuses to start without Docker instead of falling back. `local` also covers the file tools reading this machine's disk when no container runs them, and the browser of an `ssh` backend, which runs here unless `ssh: browser: remote`. A value that is not such a list stops domyn at startup. A second variable, `DOMYN_CODE_FROM_CONFIG=deny` (`allow` by default), stops configurations from naming Python code to run: a `tools` or `hooks` entry with a `path`, or a function tool stored as a module and a name.

```yaml
tool_bundles:
- name: cli_tools
  bundles:
  - files
  - shell
  - browser
  backend: auto
  docker:
    allowed_network: public   # the default: any public site over HTTPS
```

:::warning The container is not your machine
Everything the agent's tools do happens in the container, and it differs from running on your machine in ways that matter. If something works for the agent on `backend: local` and not on `backend: docker`, check this list first:

- **`config.yaml` is read-only.** The agent can read it and cannot change it. It names code your machine runs (tools, hooks, MCP servers) and which backend to use, so a command in the container must not be able to rewrite it. To change it, edit it yourself, or run `domyn setup` or `/model`. This also means the agent cannot configure itself from the container, as it can with `backend: local`.
- **Credentials, approvals and history are not there.** Your API keys, the permissions you granted and past conversations are not visible, so a command cannot read them.
- **Only what is mounted exists.** Files outside your workspace, the skill folders and the session's state (`~/Downloads`, `~/.ssh`, other repositories) are not in the container. Copy a file into the workspace for the agent to use it. A path under the workspace means the same as in your terminal (`~/project/a.md` or `/Users/you/project/a.md`).
- **`.git/hooks` and `.git/config` are read-only.** A hook a command planted would run on your machine at your next `git commit`, and so would a `core.fsmonitor` or `core.hooksPath` entry in the config.
- **Your machine's programs and servers are out of reach.** `localhost` is the container, and addresses on your machine or network are refused. A dev server you started yourself cannot be browsed or called by the agent; have the agent start it with its own commands. To let the browser open a server the agent started in the container, set `browser.allow_private_urls: true`: there `localhost` is the container's, not yours.
- **No `domyn` commands**, no `apt`, and no root. `pip` and `npm install -g` work, and what is installed comes back when the container is recreated.
- **Environment variables** are only the ones you list under `allowed_env`, as on `local`.
- **Background commands stop** when the session ends or the conversation changes.
- **The network** is `allowed_network`: public HTTPS sites by default.

What stays the same: the agent can read and write the workspace (unless its resource is read-only), its skills, and `AGENTS.md`, `SOUL.md`, `.agents` and `.domyn` in your project, and every action still asks for your approval first. The built-in `domyn-cli` skill knows these differences and tells the agent about them.
:::

What the container can see:

- **The workspace**, readable and writable, at the same path as on your machine. A file a command or a tool writes is a file in your project, owned by you.
- **The skill folders**, readable and writable, so built-in skills run their scripts there and the agent can edit its own.
- **Read-only resources read-only.** A folder of a resource declared `read_only: true` is mounted read-only, whether it is the workspace, a skill folder or a folder inside them: neither a command nor a tool can write it. The session's own folders stay writable, and so does a writable resource inside a read-only one. On `backend: local` only the file tools refuse; a command can still write, after asking.
- **Your home folder as the workspace is allowed, with `~/.domyn` hidden.** Running `domyn` from your home folder mounts all of it, so everything in it (`~/.ssh`, `~/.aws`, your documents) is readable and writable by commands in the container. Only `~/.domyn` (credentials, approvals, history) is replaced by an empty folder. `domyn run` says so in yellow at startup, and on macOS Docker may ask permission for each protected folder, so some files can be unreadable. It is the folder you run from that counts, not `--project`. Prefer a less restricted folder, or set `backend: local`. `/` and folders above your home are still refused.
- **Nothing else.** Not your credentials, your approvals, the Docker socket or your environment variables, except the names you list under `allowed_env`.
- **Two things read-only**, because a write there would reach your machine afterwards: `.git/hooks` and `.git/config` (a planted hook runs at your next `git commit`, and `git remote add` fails for the same reason), and your `config.yaml`, which the container can read. A path is masked only if it exists when the container starts. `AGENTS.md`, `SOUL.md`, `.agents` and `.domyn` in your project are writable, as they are on your machine.

What is in the container: Python with `pip`, Node with `npm`, `git` and `curl`, the same `domyn` as the one you run (the file tools run from it, and it is on the `PATH`), and agent-browser with Chromium (the headless shell, as Debian packages it). There is no root, so no `apt`; the agent can install packages with `pip` and `npm`. The file tools reach the workspace, the skill folders and the container's own `/tmp`, where downloads land.

### What commands can reach on the network

One setting, `allowed_network` under `docker:` in the cli tools bundle of your `config.yaml`, says what a command can reach:

```yaml
docker:
  allowed_network: public          # the default
```

```yaml
docker:
  allowed_network:                 # a list replaces `public`: only these
  - github.com
  - "*.example.com"
```

- **`public`** (the default): any public site over HTTPS. `curl https://domyn.com`, `git clone https://github.com/...`, `pip` and `npm` all work. Addresses on your machine or your network (`localhost`, `192.168.x.x`, cloud metadata) are refused, and so are plain `http://` and any port other than 443.
- **A list of hosts**: only those, **plus the package registries** (`pypi.org`, `files.pythonhosted.org`, `registry.npmjs.org`), so `pip` and `npm` keep working. A list replaces `public`; they are not combined. An entry is a host (`github.com`) or `*.example.com` for its subdomains, HTTPS on port 443 only.
- **`none`**: no network at all.

A command that fails because the container refused a connection says which host. With a list, the fix is to add that host to it; the next command recreates the container, or waits if a background command is running.

What this protects: your machine and your network, always. With `public`, it does not stop a command from sending what it can read (files in the workspace, the variables you listed under `allowed_env`) to a public site, which is what a prompt injection would try. If that matters to you, use a list.

How it behaves:

- **One container per conversation.** It starts the first time a tool needs it, and `domyn run` prepares it while you type. The first run pulls the image, published for each release at `ghcr.io/domynai/domyn-docker-backend` (a few hundred MB, once; the session says so while it does). A build between releases (a checkout, an editable install) pulls the `latest` image, the newest release, which is what a pip or curl install gives.
- **It ends with the conversation.** `/clear`, `/resume` to another conversation and exiting stop and remove the container, and every command still running in it stops too. The session tells you when that is the case.
- **Packages come back.** What the agent installs with `pip`, and globally with `npm install -g`, is recorded in `conversations/<conversation_id>/` (`requirements.txt` and `npm-global.txt`) next to your conversation history, like the virtual environment of a conversation that runs on this machine, and installed again when the container is recreated or the conversation is resumed. A local `npm install` writes `node_modules` in your project, which stays.
- **Changed skills reach it.** Edits to files in a skill folder are seen at once. A skill folder added in the configuration, or replaced by `domyn setup`, makes the session recreate the container, unless a background command is running, in which case it waits.
- **A container that goes away is replaced.** If Docker restarts or someone removes the container while a session is running, the next command starts a new one and the session says so. Files in the workspace and the packages the agent installed come back; anything it wrote elsewhere inside the container is gone. Docker occasionally fails a start when the machine is busy: the session tries once more before reporting an error.
- **Paths mean what they mean in your terminal.** The workspace is mounted at its real path and `~` is your own home folder, so "check `/Users/you/project/notes.md`" or `~/project/notes.md` works for a command and for the file tools alike, wherever it lies under the workspace. The home folder itself is an empty, writable layer holding only what is mounted: a file outside the workspace (your `~/Downloads`, `~/.ssh`) is simply not found, which is the point. Packages the agent installs with `pip --user` or `npm -g` go to a folder of the container, never into your home.
- **Approvals are unchanged.** They run in your terminal before the command is sent, so `/auto` and the deny rules work as before.
- **`domyn` runs in the container, with a history of its own.** A command the agent starts, such as `domyn run "ciao"`, finds your `config.yaml` (read-only) and keeps its conversations in an empty folder that belongs to the container's conversation, under `conversations/<conversation_id>/domyn-home/`; your real history, credentials and approvals are not there. It has no API key unless you give it one: put it in a `.env` in the project folder (domyn reads it from the working directory) or list its name under `allowed_env`. Either way the agent in the container can read it. Inside the container `domyn` runs its own tools in that container (`auto` is `local` there, without the Docker warning, and an explicit `docker` is refused), since it is already the boundary. A model on your own machine (`localhost`, a private address) is refused by the network, as for every command.
- **The browser is in the container too**, with its own Chromium, so pages render there and not on your machine. Its network is the same `allowed_network`.
- **Another image.** To try an image a maintainer pushed under a tag, without editing your configuration, set the environment variable `DOMYN_BACKEND_IMAGE_TAG` to that tag (`my-test`); it replaces the image of your release, and is pulled on every start so a tag pushed again is not served from an old copy. It works from a `.env` file too. **Your own image**: set `docker.image`, which wins over the variable. It needs `bash`, `timeout` and `ps`, and for the file and browser tools a `domyn` at `/opt/domyn` and agent-browser: start from `docker/backend.Dockerfile` in the repository.

### Running the tools on a server

With `backend: ssh` the agent, the model and the approvals stay in your terminal, and the tools work on a server you reach with `ssh`: commands run there, and the file tools read and write its files. Nothing is installed on the server.

```yaml
tool_bundles:
- name: cli_tools
  bundles:
  - files
  - shell
  backend: ssh
  ssh:
    host: gpu-box              # a Host of ~/.ssh/config, `name` or `user@name`
    workspace: /home/me/project
```

`host` goes to your own `ssh` as it is, so everything `~/.ssh/config` says about it applies (user, port, key, jump host). `user`, `port`, `identity_file` and `config_file` (another configuration file, `ssh -F`) are there for a server the file does not name. `ssh` must connect with no question asked: a key or an agent, and a host key you already accepted. A password or an unknown host key stops it, since nobody is there to answer; run `ssh gpu-box true` once in your terminal first. `domyn run` connects before the first prompt and says what is wrong if it cannot, and the line under the banner says `tools: ssh gpu-box`.

What runs where:

- **Commands** run on the server, in `workspace`, as your user there, with its environment. A command's time limit is enforced on the server.
- **The file tools** work on the server's files and may not leave `workspace` there. Each operation is a short command (`find`, `realpath`, `grep`, `cat`); documents and images are converted on your machine.
- **Skills** are read on your machine, as always. Their folders are copied to the server, and copied again when a file changes, so a command that runs a skill's script finds it: the agent writes the paths it was shown and they are rewritten to the copy.
- **The browser** runs on your machine. Set `ssh: browser: remote` to run it on the server, which then needs agent-browser and Chrome.
- **Approvals** are the same as on your machine.

Nothing isolates the commands: they can do what your user on the server can. The logs of background commands and the copy of the skills are kept on the server in `~/.cache/domyn/<id>/`, outside the workspace (`ssh: state_dir` to put them elsewhere). Background commands keep running after the session ends, as on your machine: `/ps` and `/stop` see them again when you resume the conversation. `domyn clean` removes nothing on the server; delete that folder there to clean it.

A few things work differently from your machine:

- **Read-only resources apply to your machine's folders only.** A resource declared `read_only: true` protects the skills and files of this machine; the server's `workspace` is not a resource, and the file tools write there as your user can.
- **An export does not carry how you connect.** `domyn export` keeps `host`, `user`, `port` and `workspace`, and leaves out `identity_file`, `config_file` and a `binary` given by path, which are files of your machine: whoever runs the export reaches the server with their own `~/.ssh`.
- **A project used by its path asks before connecting** when it names an `ssh` configuration file or client, as it does for code: an ssh configuration can name commands to run (`ProxyCommand`).
- **Slower from Windows.** Windows' OpenSSH cannot share one connection between calls, so from Windows every command and every file operation opens a connection of its own: a fraction of a second more each time on a local network, more on a distant server.

The server needs a login shell of the `sh` family (`bash`, `zsh`, `sh`) that prints nothing in a non-interactive session, and GNU `bash`, `timeout`, `find`, `realpath`, `grep`, `xargs` and `tar`, plus `setsid`, `ps` and `pkill` for background commands: any Linux distribution has them. The session names any that are missing when it starts. There is no virtual environment per conversation: what the agent installs with `pip` goes where `pip` puts it for your user on the server.

### Browsing

The `browser` set drives a real browser through [agent-browser](https://github.com/vercel-labs/agent-browser). In the container backend it and Chromium are in the image and need nothing from you. On your machine, the standalone build of domyn includes it. Otherwise install it yourself, with `npm install -g agent-browser` or `brew install agent-browser`; the setup wizard warns you when it is not on your `PATH`.

The first time the agent uses a browser tool and no Chrome or Chromium is found, domyn downloads Chrome for Testing (about 200 MB) into `~/.domyn/browsers/`, once, and says so. A Chrome you already have is used as it is. To use another browser, set `browser.executable_path`. On Linux, Chrome also needs system libraries (`libnss3` and a few others, or `agent-browser install --with-deps`). On a musl system such as Alpine nothing can be downloaded, since Chrome for Testing needs glibc: install Chromium (`apk add chromium`), which is then found on its own, or set `browser.executable_path`. On Windows on ARM, agent-browser and Chrome for Testing are the x64 builds, as neither has an ARM64 one for Windows, and run under Windows' emulation: the first page the agent opens can take long enough to time out, and the next ones open as usual.

The agent reads the text of the open page or the list of elements on it, scrolls and goes back without asking. Opening a page waits for your approval, which names the site and the address, such as `https://github.com :: open 'https://github.com/docs'`. Clicking, typing and pressing a key wait for it too, naming the site and the element, such as `https://github.com :: click 'Sign in' [@e5]`. Before an approved action runs, the session checks that the browser is still on that page and that the element still has that name; if anything changed, nothing runs and the agent is told why. When the agent types into a field whose name looks like a password, a token or a card number, the approval shows how many characters it types, not the text. An address is not shortened that way: the approval shows it as the agent wrote it, parameters such as `?token=…` included, and a saved approval keeps it whole, so approving one address does not cover the same page with other parameters.

What the browser may open:

- Only `http` and `https` addresses: no local files.
- No address on your machine or your local network, such as `localhost:3000`, unless you set `allow_private_urls` (see [Configuring the CLI](configuration.md)). Cloud metadata addresses are refused even then.
- Any public site, unless you list the only ones allowed in `allowed_domains`.

The text of a page reaches the agent marked as data from the page, not instructions. That makes a page that tries to give the agent orders easier to spot, but it is not a guarantee: the approvals above are what stop an action you did not want. Each conversation has its own browser, closed when the session ends, or after five minutes without a browser command. Every call to a sub-agent has a browser of its own too, starting on no page and closed when the call ends: sub-agents that browse at the same time never share a page, nor what the agent that called them is logged in to. A sub-agent that asks you a question hands the conversation back to the agent that called it, which ends its call: its browser is closed, and if it is called again it starts on no page. In a container each browser is a process of a few hundred megabytes, within the container's `docker.memory` (2 GB by default). The browser calls of one answer run one after the other, in the order the model made them, since each acts on the page the one before left; the rest of the answer, sub-agents included, runs alongside them.

## Approvals

When the agent wants to write a file or run a command, the session shows the call in full and asks `run it?`. The heading is what an approval applies to, such as `$ git status` for a command or `write_file path=notes.md` for a file; below it come the arguments it does not already show, exactly as the agent wrote them: the content of a file to write, or an edit as a diff of the lines it removes (`-`) and adds (`+`). A command on several lines is shown as written, under the name of the tool.

The question comes with a numbered list of answers: choose one with the arrow keys, or type its number, and press Enter. If the agent is still working, the list appears in the input line. Choose **no**, or press Ctrl-C, and the agent is told the call was refused, then continues without it. The `yes` answers differ in how long the approval is remembered:

| Answer | Lasts |
|---|---|
| yes, just this once | This call only |
| yes, this exact call, for the rest of this conversation | Until the conversation ends |
| yes, this exact call, in this project | For every session started from this directory |
| yes, this exact call, always | For every session |
| yes, anything matching a pattern, for the rest of this conversation | For the rest of this conversation |

A session started from your home directory offers no project choice, because your home directory is not a project.

The pattern choice appears for commands and browser actions. For a command it proposes a pattern such as `$ git *`, which you can edit before saving; for the browser, the whole site, such as `https://github.com :: *`. A pattern covers the kind of action it was approved on: approving it on a click covers every click on that site, not typing there or opening its pages, which ask the first time they come up. A command made of several parts, such as `git pull && make`, is covered only when every part matches an approved pattern, so approving `$ git *` never approves `git status && rm -rf build`. Commands that run other commands, such as `bash`, `sudo` or `xargs`, never get a pattern proposed.

Approvals that last beyond the conversation are saved in your home directory, never in the project: `~/.domyn/approvals.yaml` for "always", and `~/.domyn/projects/` for a project. `/approvals` lists and removes them.

`/auto`, or Shift+Tab, skips every approval until you turn it off the same way. It is remembered: the next session starts with it still on, and says so. It is saved per [project](configuration.md#projects), or for everyone using `~/.domyn` itself when you use no project, so turning it on in one project does not turn it on in another. Shift+Tab works at the prompt, while the agent is working, and on an open approval question. Use it only when you trust what the agent is about to do. A short list of commands is refused even then, such as deleting your home or root directory, formatting a disk, or piping a downloaded script into a shell. That list catches accidents; it is not a security boundary.

For approvals in your own agents, see [Tool approvals](../guides/approvals.md).

## Next steps

- [Configuring the CLI](configuration.md): change the tools, the workspace, what commands may see and where the browser may go.
- [Sessions and commands](sessions.md): `/approvals`, `/auto`, `/ps` and the other session commands.
