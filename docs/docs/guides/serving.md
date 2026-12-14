---
title: Serving an agent
sidebar_label: Serving an agent
description: "Make an agent reachable with domyn serve: over HTTP, from Telegram, Slack and WhatsApp chats, from Kafka topics, or on a relay"
---

# Serving an agent

`domyn serve` runs an agent as a service: it waits for messages, runs a turn for each one and sends the agent's answers back where the message came from. `--channel` says where the messages come from:

| `--channel` | Messages come from | Takes |
|---|---|---|
| `rest` (the default) | HTTP requests to a local server | a `.py` or `.yaml` agent file |
| `multi` | the channels listed in the file's `serve` block: Telegram, Slack, WhatsApp, Kafka, a relay | a `.yaml` agent file |
| `relay` | a relay channel of the Domyn platform | a file, or `module:symbol` |

`--channel relay` is the same as [`domyn connect`](remote-agents.md#serving-an-agent-with-domyn-connect), described with [remote agents](remote-agents.md). This page covers the other two. Every option is listed in the [CLI reference](../reference/cli.md#domyn-serve).

## Over HTTP

```bash
domyn serve agent.py                  # on 0.0.0.0:8000
domyn serve config.yaml --port 9000
```

A `.py` file is searched for its root agent, the one no other agent lists as a sub-agent; `--agent-name` picks one when there are several. A `.yaml` file serves its `entrypoint`. The server answers:

| Request | Answer |
|---|---|
| `GET /health` | `{"status": "healthy", "agent": "<name>"}` |
| `GET /agents` | the name and description of each agent served |
| `GET /agents/{name}` | one agent's name, description and tools |
| `POST /run` | the turn's answer, once the turn has ended |
| `POST /execute` | every event of the turn, as Server-Sent Events, then `event: end` |

`/run` and `/execute` take the same body:

```bash
curl -s localhost:8000/run -H 'content-type: application/json' \
  -d '{"text_input": "What can you do?", "user_id": "me"}'
```

`conversation_id` and `user_id` are optional. `/run` answers with `response`, `conversation_id` and `agent_name`.

Three things to know before building on it:

- **Each request starts from an empty conversation.** The history is not kept between requests, even with the same `conversation_id`. For a conversation over several messages, use a chat channel below, or run the agent from your own code with a [conversation manager](conversations-and-memory.md).
- **An approval cannot be answered.** A turn that reaches a tool needing approval stops there: `/execute` shows the `TOOL_NEEDS_FEEDBACK` event, `/run` answers with an empty `response`.
- **`/run` reads the final `RESPONSE`.** An agent with `stream` on sends its answer as tokens only (see [Events and streaming](events-and-streaming.md)), so `/run` answers with an empty `response`. Leave `stream` off, the default, or read the tokens from `/execute`.

## In chats and from topics: `--channel multi`

`--channel multi` reads the channels from a `serve` block at the top level of the agent's YAML file, beside `agents`:

```yaml
entrypoint: Assistant

agents:
  - name: Assistant
    # ...

serve:
  channels:
    - type: telegram
      token_env: TELEGRAM_BOT_TOKEN
    - type: slack
      bot_token_env: SLACK_BOT_TOKEN
      app_token_env: SLACK_APP_TOKEN
```

```bash
domyn serve config.yaml --channel multi
```

The channels run together in one process and share one agent: a message is answered on the channel it came from. Up to `--max-concurrency` turns (8 by default) run at once; as many more wait, and further messages are refused.

Secrets are never written in the file: each `*_env` key names the environment variable that holds one, and has a default name. As for the rest of the file, the variables can be set in a `.env` file in the folder `domyn serve` runs in, and `${VAR}` is resolved in the `serve` block too.

`serve.transcriber`, beside `channels`, gives every chat channel a [transcriber](transcription.md#voice-notes-in-channels) for voice notes, unless an entry names its own (`transcriber: null` for none):

```yaml
serve:
  transcriber: {type: local}     # voice notes transcribed on this machine
  channels:
    - type: telegram
```

### What each channel does

| | Telegram | Slack | WhatsApp | Kafka |
|---|---|---|---|---|
| Install | `domyn[telegram]` | `domyn[slack]` | nothing more | `domyn[kafka]` |
| Reaches the agent | polling: no public address | Socket Mode: no public address | a webhook: needs a public address | a consumer group |
| One conversation per | chat | Slack thread | phone number | message key |
| Sends back | the answer | the answer | the answer | the events you choose |
| Approvals | buttons in the chat | buttons in the thread | reply buttons in the chat | events on the topic |
| While it works | "typing…", and a status message with `progress` | a status message with `progress` | "typing…" | |
| Voice notes | transcribed | transcribed | transcribed | |

The chat channels send the agent's final answer, its `RESPONSE`. An agent served in a chat must therefore have `stream` off, the default: with `stream` on, the answer goes out as tokens, which no chat channel sends, and the chat gets nothing.

Conversations are kept in memory: a restart of `domyn serve` forgets them, and approvals still waiting with them.

### Approvals and failures in a chat

Telegram, Slack and WhatsApp handle these two the same way.

**Approvals.** When a tool needs [approval](approvals.md), the chat gets the action and its arguments, then **Approve** and **Deny** buttons. An argument too long for one message, or written on several lines, is sent whole in messages of its own just before, and the request names it "(above)": what is approved is read in full. Arguments cannot be edited from the chat. A button answers once, and only in the conversation it was sent to. Writing a new message instead closes the request: the action is not carried out, and a button pressed afterwards says the request is no longer waiting. In a group or a Slack channel, anyone in it can press the buttons.

**Allow similar.** When the tool proposes a pattern for its call (a command tool proposes `$ git *` for `git status`), the request shows it and gets a third button, **Allow similar**: it approves the call and allows, for the rest of the conversation, every call the pattern covers, which then runs without asking. A tool that proposes no pattern gets only Approve and Deny, since a permission for the identical call alone would almost never apply again. A permission lasts as long as the conversation, which `domyn serve` keeps in memory: a restart forgets it. Permissions that outlast the conversation, as the CLI offers, are not available in a chat.

**When a turn fails** (the model times out, the provider refuses the request), the chat is told once, so nobody waits for an answer that will not come.

### Telegram

1. On Telegram, open a chat with @BotFather and send `/newbot`.
2. Choose a name, and a username ending in `bot`.
3. Copy the token BotFather gives you into `TELEGRAM_BOT_TOKEN`.
4. Open the link BotFather gives you (`t.me/<username>`) and press **Start**.

```yaml
serve:
  channels:
    - type: telegram
      token_env: TELEGRAM_BOT_TOKEN   # the default
      poll_timeout: 30                # seconds of each long poll; the default
      transcriber: {type: local}
      progress:                       # optional: a status message, below
        get_client: Client record
        analyse_statements: Financial statements and ratios
```

Each chat is one conversation, and a group is one conversation for everyone in it. While a turn runs, the chat shows "typing…". Once an approval is answered, the request's message is edited to say what was decided.

**A status message.** `progress` names the steps to show, a tool or a sub-agent each, with its label (Slack takes it too). When the first of them starts, the chat gets one message listing them, edited as each one starts and ends:

```
Working on it…
✅ Client record
⏳ Financial statements and ratios
```

It ends with "Done.", "Stopped." or "Waiting for your approval.", and goes on in the same message once the approval is answered. Without `progress`, there is no status message.

The bot's token is part of every address Telegram's API is called at. The channel replaces it with `<token>` in the log lines of `httpx` and of the Telegram library. A file sent to the bot reaches the agent as Telegram's `file_id`, never as its download address, which holds the token: a host that needs the file's bytes asks Telegram for them with `getFile`.

### Slack

1. Create an app at [api.slack.com/apps](https://api.slack.com/apps) and turn on Socket Mode: the app-level token it generates, with the `connections:write` scope (`xapp-…`), goes in `SLACK_APP_TOKEN`.
2. Give the bot the `chat:write` and `im:history` scopes (`channels:history` too for channels it is in, `files:read` for audio clips), and subscribe it to the `message.im` event (`message.channels` for channels).
3. Turn on **Interactivity** (under *Interactivity & Shortcuts*), for the approval buttons. With Socket Mode it needs no request URL: a pressed button arrives through the same connection as the messages.
4. Under *App Home*, turn on the **Messages Tab** and allow users to send messages from it, or nobody can write to the bot directly.
5. Install the app to your workspace and copy its bot token (`xoxb-…`) into `SLACK_BOT_TOKEN`. A scope or an event added later takes a reinstall.

```yaml
serve:
  channels:
    - type: slack
      bot_token_env: SLACK_BOT_TOKEN   # the default
      app_token_env: SLACK_APP_TOKEN   # the default
      progress:                        # optional: a status message, as for Telegram
        get_client: Client record
```

**One thread, one conversation.** The bot answers in a thread of the message it got, and the thread is the conversation: a message written in the thread continues it, with everything said there before. A message written outside it starts another conversation, which knows nothing of the first, in a direct message as in a channel: to go on with a request, reply in its thread. In a channel this keeps different people's requests apart; in a direct message it is what to tell the people using the bot, who would otherwise write one message under another and find the agent has forgotten. In a channel, the bot answers every message it sees. Only the first file of a message reaches the agent.

An approval request is posted in the thread. Once answered, its buttons are replaced by what was decided; a button that answers nothing (pressed twice, or after a new message) is answered to the person who pressed it alone. Nothing the agent writes can mention `@channel` or anyone else: its answers keep their formatting, with Slack's control characters escaped, and the text of its arguments is posted as written, with formatting off.

Slack shows no "typing…" for a bot outside its assistant threads, so `progress` is the way to show that the agent is working: the same status message as on Telegram, posted in the thread and updated in place.

### WhatsApp

WhatsApp Business, through Meta's Cloud API. From a Meta app with WhatsApp enabled, you need a permanent access token, the id of the phone number the bot sends from, a verification token you choose for the webhook, and the app's secret (*App settings → Basic → App secret*):

```yaml
serve:
  channels:
    - type: whatsapp
      token_env: WHATSAPP_TOKEN                   # the default
      phone_number_id_env: WHATSAPP_PHONE_ID      # the default
      verify_token_env: WHATSAPP_VERIFY_TOKEN     # the default
      app_secret_env: WHATSAPP_APP_SECRET         # the default; required
      webhook_host: 0.0.0.0                       # the default
      webhook_port: 8080                          # the default
```

Meta sends the messages to a webhook, so the server must be reachable from the internet: during development, put a tunnel such as ngrok in front of the port, and register its address followed by `/webhook` in the Meta app. Each phone number is one conversation. While a turn runs, the chat shows "typing…": the user's message is marked as read, with WhatsApp's typing indicator, renewed until the answer comes. There is no status message: WhatsApp does not let a business edit a message it sent, so each step would be a message of its own.

An approval request is an interactive message with two reply buttons; the chat is then told what was decided. Its text holds at most 1,024 characters, so a request longer than that is sent as a message of its own just before the buttons. WhatsApp lets a business send such a message only within 24 hours of the user's last message, which a request always is: it answers what the user just asked.

**Only Meta's requests are read.** Meta signs every request to the webhook with the app's secret (the `X-Hub-Signature-256` header). The channel checks it, and refuses with 403 a request whose signature is missing or wrong: without the check, anyone who knows the webhook's address could write in the conversation of any number, as that number, and have the agent answer it. So `domyn serve` does not start without `WHATSAPP_APP_SECRET`. Keep it with the access token: whoever has it can sign requests too, and if it leaks, reset it in the Meta app.

The signature proves that a message comes from the number it names, not that the number may use the agent: anyone can write to the bot's number. The channel drops a button reply Meta delivers twice, but not another message delivered twice.

### Kafka

For agents that work on events rather than with people:

```yaml
serve:
  channels:
    - type: kafka
      bootstrap_servers: localhost:9092
      topics: [alerts, decisions]       # turns in, and approval answers
      output_topic: events
      group_id: domyn-serve             # the default
      max_in_flight: 8                  # turns at once; the default
      options: {}                       # passed to aiokafka: security_protocol, sasl_…
```

A message's key is its conversation. Its value is a turn: a `BaseEvent` as JSON (an `AGENT_START`, or the `TOOL_FEEDBACK` that answers an approval), or any other text, which reaches the agent as its message. The channel writes to `output_topic`, keyed the same way, the event types listed in `events`: by default the approval requests (`TOOL_NEEDS_FEEDBACK`), the final answers (`RESPONSE`), errors and the end of each turn (`AGENT_END`).

While `max_in_flight` turns run, the channel stops reading, so the messages wait in Kafka. An offset is committed once its turn has ended, or stopped on an approval request: a message whose turn a crash cut short is read again on restart, and starts its turn again on whatever the conversation holds, which in memory is nothing.

Anyone who can write to an input topic can start turns and answer approvals: restrict it with Kafka's ACLs.

### A relay

A `relay` entry serves the agent on a relay channel of the Domyn platform beside the others, as `--channel relay` does on its own. Each key falls back to the environment variable `--channel relay` reads:

```yaml
serve:
  channels:
    - type: relay
      api_key_env: DOMYN_API_KEY    # the default
      channel_id: my-channel        # else DOMYN_CHANNEL_ID
      space_id: my-space            # else DOMYN_SPACE_ID
      base_url: relay.example.com   # else DOMYN_BASE_URL
      configuration_id: my-config   # else DOMYN_CONFIGURATION_ID
```

It needs the [platform SDK](../getting-started/installation.md#the-domyn-platform-sdk).

## In code

Every channel is a class in `domyn.agents.channels`, served by an `AgentServer` with an adapter around the agent, which is what `domyn serve` builds:

```python
import asyncio
import os

from domyn.agents.adapters import DomynAgentAdapter
from domyn.agents.channels.telegram import TelegramChannel
from domyn.agents.server import AgentServer

channel = TelegramChannel(token=os.environ["TELEGRAM_BOT_TOKEN"], transcriber={"type": "local"})
adapter = DomynAgentAdapter(root=agent, application_name=agent.name)
asyncio.run(AgentServer(channel=channel, adapter=adapter).serve())
```

`AgentServer` also takes `auth`, a check of your own on who may start a turn.

## Next steps

- [Tool approvals](approvals.md): which tools ask, and how a decision is remembered
- [Transcription](transcription.md): the transcribers voice notes go through
- [Remote agents](remote-agents.md): the relay, and an agent served to another application's team
