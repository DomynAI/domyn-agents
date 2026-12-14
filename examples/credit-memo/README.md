# Credit memo

This example shows an agent doing a bank's work from a phone. A relationship manager asks on
Telegram, typing or with a voice note, for the credit memo of a client's request. The agent
reads three years of the client's financial statements, writes the memo, and shows it in the
chat; the relationship manager reads it and approves it with a button. The machine prepares,
the person signs.

It shows five things:

- an agent served on Telegram with `domyn serve`, a voice note transcribed on this machine;
- an approval asked and answered in the chat: the memo in full, then Approve and Deny;
- one status message in the chat, showing the steps while the agent works;
- financial statements read from PDFs on this machine, and ratios computed by code: the
  model never copies a figure nor does a sum, it judges;
- the judgement left to the model: which figures to stand on (a one-off gain the notes
  describe) and what to recommend.

## How it works

```
relationship manager (Telegram: text or voice note)
        │  voice note → text, on this machine
        ▼
  CreditAnalyst ── get_client            sector, credit in place, repayment history
        │      └─ analyse_statements    clients/<client>/*.pdf → figures, notes, ratios
        ▼
  submit_memo ── the memo in full, then [Approve] [Deny] in the chat ──► memos/<client>.md
        │
        ▼
  summary in the chat
```

1. You write to the bot, or send a voice note: the client, the amount, the purpose and the
   duration. The agent asks for whatever is missing.
2. In one step it looks the client up (`get_client`) and gets the analysis of its
   statements (`analyse_statements`): the three PDFs read on this machine, each year's
   figures and notes, and the ratios computed by code (net debt to EBITDA, debt service
   cover, interest cover, equity ratio, margins, growth).
3. When a year has "other income", the ratios come twice, with and without it, and the
   agent decides from the notes which ones the memo stands on.
4. It writes the memo once, as the `memo` of `submit_memo`. The memo arrives in the chat in
   full, then a message with two buttons: Approve submits it to `memos/`; Deny stops it.
5. A short summary arrives in the chat: the recommendation and the numbers behind it.

Meanwhile the chat shows "typing…" and one status message, edited as the steps start
(`progress` in `config.yaml` names them):

```
Working on it…
✅ Client record
⏳ Financial statements and ratios
```

The model makes three calls in all, with its reasoning turned off (`generation_params` in
`config.yaml`): on the free model a memo takes around 30 seconds, against 70 with the model
thinking before each answer, measured on Verdeblu. Free models are shared, so a busy hour
takes longer.

## The clients

All fictional, with statements for 2023, 2024 and 2025 (`make_statements.py` writes them):

| Client | The story |
|---|---|
| Officine Brambati Srl | A sound manufacturer: growing revenue, falling debt, repayments on time |
| Lumen Retail Srl | Shrinking sales, losses, debt and unsold stock rising, late repayments |
| Verdeblu Logistica Srl | Looks healthy in 2025, but only through a one-off gain on a warehouse sale, written in the notes |

## Files

- `config.yaml`: the agent, its tools and skill, and the Telegram channel.
- `bank.py`: the clients (`get_client`), the statements and their ratios
  (`analyse_statements`), submitting (`submit_memo`).
- `skills/credit-analysis/`: how to analyse a request and write the memo.
- `clients/`: the financial statements, as PDFs.
- `make_statements.py`: the numbers of the statements, checked to add up, and the PDFs
  written from them. The PDFs are in the repository already: after changing a number,
  write them again with `uv run --with reportlab python make_statements.py`.

## Run it

**A Telegram bot.** The agent answers from a bot, and you write to the bot from your own
account:

1. On Telegram, open a chat with @BotFather and send `/newbot`.
2. Choose a name (shown in chats) and a username ending in `bot`, such as
   `my_credit_memo_bot`.
3. BotFather answers with the bot's token: copy it, it goes in `.env` below.
4. Open the link BotFather gives you (`t.me/<username>`) and press **Start**: you can now
   write to the bot.

`/deletebot` to BotFather removes the bot when you are done.

**Settings.** Copy `.env.example` to `.env` in this folder, and fill in your OpenRouter key
(see [Setup](../README.md#setup)) and the bot's token.

**Voice notes** are transcribed on this machine: install `ffmpeg` (`brew install ffmpeg` on
macOS, `apt install ffmpeg` on Debian or Ubuntu). The model, about 600 MB, is downloaded on
the first voice note. Typed messages need neither.

Then start it:

```bash
cd examples/credit-memo
uv run --extra telegram --extra audio domyn serve config.yaml --channel multi
```

and write to your bot.

## Try it

- *Officine Brambati asks for a 1.5 million working capital line, 18 months. Can you do
  the memo?* A favourable memo, with an Approve button before it is submitted.
- *Memo for Lumen Retail: 1 million for a new store, 36 months.* Unfavourable: losses,
  rising debt, and the late repayments of 2025.
- *Verdeblu Logistica wants 2 million for new trucks over five years.* The 2025 EBITDA
  includes a gain on a warehouse sale that will not recur: the memo should stand on the
  EBITDA without it (800, not 2,300), and say why.
- Send the same request as a voice note, in Italian or English.
- Press **Deny** on a submission and see what the analyst says; write a new message while
  a submission waits, then press its old button: it is no longer waiting.

### On a model you serve

Any OpenAI-compatible endpoint works, a vLLM server or a gateway in front of one: replace the
provider in `config.yaml` with

```yaml
llm_providers:
  - name: llm
    type: vllm
    model_name: ${VLLM_MODEL}
    url: ${VLLM_URL}        # the full URL: https://host/v1/chat/completions
    api_key: ${VLLM_API_KEY}
    timeout: 300
    generation_params: {max_tokens: 6000}
```

and set the three variables in `.env`. The server needs native tool calling (`--enable-auto-tool-choice` and the model's
`--tool-call-parser`) and a context of at least 16k tokens.

A reasoning model may spend most of its time thinking: measured with DeepSeek-V4.1-Flash
on a slow endpoint, a memo took 84 s thinking and 26 s without. Where the model allows
it, turn thinking off in `generation_params` (for DeepSeek,
`chat_template_kwargs: {thinking: false}`), and keep `max_tokens` above the provider's
default of 2,000, which a reasoning model can spend before writing the memo.

## Limits

- Conversations are kept in memory: a submission waiting for its button is lost if
  `domyn serve` restarts.
- The example is served on Telegram. Slack and WhatsApp show the same approval buttons:
  replace the `telegram` entry in `config.yaml` with theirs (see
  [Serving an agent](../../docs/docs/guides/serving.md)). WhatsApp needs a public URL
  for its webhook. On Slack each thread is a conversation: to go on with a memo, reply
  in the bot's thread, since a message written outside it starts from nothing.
- The figures are read from the PDFs by their table labels, which works because the
  example's statements share one layout (`make_statements.py` writes them). A bank reads
  statements of every shape through a spreading system that does this part.
- The memo is saved on this machine; the chat shows it before the approval and gets the
  summary after.

## Learn more

- [Approvals](../../docs/docs/guides/approvals.md)
- [Transcription](../../docs/docs/guides/transcription.md)
- [Skills](../../docs/docs/guides/skills.md)
- [Configuration](../../docs/docs/guides/configuration.md)
