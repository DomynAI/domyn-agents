---
title: Context compaction
sidebar_label: Context compaction
description: "Keep a long conversation within the model's context window by dropping old tool outputs and summarizing older turns"
---

# Context compaction

A model reads a limited amount of text per request, its **context window**. An agent sends the whole conversation on every model call, so a long conversation, or a few large tool outputs, eventually outgrows it, and the provider rejects the request. Compaction shortens the conversation before that happens. By default (the `agentic` [strategy](#strategies)) the model does it itself: it is given a `compact_context` tool and told when its context is filling up, so it can drop, summarize or replace with a note of its own the tool calls it is done with (see [Letting the model choose](#letting-the-model-choose)). When a request reaches the threshold anyway, the conversation is compacted automatically: old tool outputs are replaced with a one-line note, and, if that is not enough, the model summarizes the older part of the conversation. When a request is rejected anyway, it compacts and sends it again.

Compaction runs in the `tool_use` and `tool_use_thought` [planner strategies](planner-strategies.md), not in `react`.

## When it happens

Compaction needs to know the window. Set `context_window` on the [LLM provider](llm-providers.md) to declare it. Without it, the agent asks the provider before each turn: vLLM, OpenRouter, Anthropic and a gateway that publishes it report it, and for OpenAI and Cerebras, which do not, a catalogue shipped with the package has it. When nothing answers, nothing is compacted automatically until the provider rejects a request as too long (see below). The [interactive CLI](../cli/configuration.md) assumes 150,000 tokens when it cannot find out, and raises that to the size of any larger request the model takes, its answer included. An assumed window refuses nothing (below), and once the model has gone past it nothing is compacted against it either, as it is then only a size the window is not below, and `/context` shows no threshold, unless `max_context_tokens` (below) is set with the `two_phase` strategy, which still compacts at its size: a rejection decides, and the window it states replaces the assumption; one that states none makes the assumed window compact again.

Before each model call, the agent measures the size of the whole request: the conversation, the tool definitions, and the [skills](skills.md) and memories added for this turn. When it exceeds the **threshold**, the window minus `reserve_tokens`, the conversation is compacted first, and the shorter version is sent. The reserve leaves room for the reply: unless it is set, it is the `max_tokens` of the provider's `generation_params` (or `body`; `max_completion_tokens` counts too, and `max_output_tokens` for OpenAI), so a request always leaves the reply the room it asks for, and 16,384 when the provider sets none. The threshold is never below a tenth of the window: a reserve that leaves less (a `max_tokens` as large as the window, say) would otherwise compact every request, and a warning in the log names the setting to lower. A `max_tokens` larger than half the window is lowered to half before any of this, in the requests too (the provider's `max_tokens_share`, see [LLM providers](llm-providers.md)), so the prompt keeps the other half.

Only the conversation is compacted. The tool definitions and the turn's skills and memories count towards the threshold but are never shortened, so an agent whose tools alone take most of the window cannot get under it: the `tool_definition_tokens` in the `llm_start` event's `metadata["context_usage"]` says how much they take.

## How the size is estimated

The estimate counts three characters per token, rounding up, plus a small allowance per message, per tool call. On its own it is off both ways: it overcounts prose, and undercounts token-dense text such as hashes, UUIDs or encoded data by more than two times. So the size is anchored to the provider's own count: each response says how many tokens its request had (`usage`), and the next request is that count plus an estimate of what was added since. After a compaction, the share of the difference that belongs to the text kept is carried over. What was added since the last count is only estimated, so a request that is mostly fresh, dense tool output can still be undercounted, and rejected.

## What gets compacted

The conversation is split in three parts:

- **The head**: the system prompt and the conversation's first message. Never summarized, since it frames the whole conversation, unless that message alone is larger than the tail: a pasted document is no framing.
- **The tail**: the most recent messages, about `keep_recent_tokens` (20,000 by default) worth, and never more than half the room the conversation has under the threshold, so that a small window can still be compacted. Never compacted, since it is what the agent is working on. An earlier message from the user larger than the whole tail stays out of it, so it can be summarized; the last message is always in it.
- **The middle**: everything in between, which is what gets shortened.

The cut never separates a tool call from its result, which providers would reject.

The automatic compaction (`two_phase`, which is also what `agentic` runs at the threshold) happens in two phases:

1. **Pruning.** Each tool output before the tail longer than 200 characters is replaced with a note saying what it was, such as `[fetch_report output dropped to save context — 3 lines. Read it again with read_tool_result(result_id="event_…")]`, with the exit code when the output had one. The agent can read the output again with that call, since the conversation keeps it whole. A sub-agent's task or report, pruned the same way, has no tool output to read and its note gives no call. It needs no model call, and in an agent conversation tool outputs are usually most of the text.
2. **Summarizing.** If the request is still over the threshold, or over the share of it `prune_target` sets (below), the agent's model is asked to summarize the middle: what was done in it, what the user said there, what was established and what was tried and failed. It lists no open points or next steps, which the steps after it may already have settled, and does not restate the task, which the first and latest messages keep. The summary replaces the middle, as one message starting with `[The earlier conversation has been summarized to save context. This summary replaces it; it was written automatically, not by the user.]`. When the model's reasoning is sent back to it, the same request also summarizes the reasoning of the middle, and that summary opens the reasoning of the first assistant message after it (the `reasoning` option below). The model reads the user's messages and an earlier summary whole, and every other message up to its first 2,000 characters; what it is sent stays under the threshold, so the oldest messages are left out first, and the one that crosses it is cut to its start and end; an earlier summary takes at most half of it, so newer messages always have room; when none fits, nothing is summarized. The user's latest message is never summarized, wherever the tail begins. If the summary fails, or is no shorter than what it would replace, the pruning is kept; in the second case the same part is not summarized again while it stays the same.

With `prune_target` at 1, the default of `two_phase` on its own, a pruning that leaves the request just under the threshold is enough, and over a long task the next requests cross it again and compact again, each dropping a few more outputs. A lower `prune_target`, such as 0.8, the default when `two_phase` is `agentic`'s fallback, summarizes whenever pruning leaves less than a fifth of the threshold free, so each compaction leaves room for more turns.

The conversation itself is never rewritten: every event stays in the history. What was dropped and the summaries are recorded in the conversation's state, for each agent, and applied again on every later request, so a compaction lasts and a summary is paid for once. A conversation can hold several summaries, each standing for a stretch of its own (see [Letting the model choose](#letting-the-model-choose)). When a later summary covers an earlier one, or is written right beside it, the earlier one is part of what it summarizes and is replaced by it, so two summaries are never next to each other.

## A message larger than the window

No phase shortens a message from the user. One estimated over twice the window on its own, with the system prompt, the tool definitions and the turn's skills and memories, such as a large pasted document, is refused before anything is sent: the turn ends with an `error_occurred` event whose `error_code` is `RequestTooLong`, and the message is left out of the conversation, as a message the provider rejects is (below). Twice the window, because the estimate can count prose at up to about twice its real tokens: a message estimated between the two is sent, and if the provider rejects it, it is left out then.

A message from earlier in the conversation over twice the window, after the window got smaller, and a sub-agent's report over it are left out too, and the turn goes on. When the system prompt, tool definitions, skills and memories are over the window by themselves, no message is to blame and none is left out.

All of this needs a known window, declared or reported, and an acting strategy: with `noop`, with compaction disabled, or against the CLI's assumed window, nothing is refused before the provider answers.

## When the provider rejects a request

The estimate can still fall short, or the window can be unknown. When the provider rejects a request because the prompt is too long, the agent compacts the conversation to about half its estimated size and sends the request again, if the compaction changed it or the window the rejection states lowered the `max_tokens` it asks for. When neither did, a message over the window the rejection states, with what every request carries, or, when it states none, alone over half the request as estimated, such as a large pasted document, is left out of the conversation, and the request is sent again without it; so is a sub-agent's report over the window. No phase shortens a message from the user. With no such message the same request is not sent again: the user's latest message is left out, with an `error_occurred` event whose `error_code` is `RequestTooLong`, when it is over half the request, since a request the window holds can still be rejected for the room its answer needs; otherwise the turn ends with `ConversationTooLong` and nothing is left out. It compacts and retries once per turn: a retry rejected too is handled as a rejection the compaction did not help, so each rejection leaves a message out or ends the turn. When the rejection states the window, as vLLM, OpenAI, OpenRouter, Anthropic and LiteLLM's do (`maximum context length is 32768 tokens`), that window is used for the requests that follow, and remembered for the same endpoint and model until the process exits.

Every later request carries a one-line note in place of a message left out, saying a message was not sent because it did not fit, so the agent can tell the user what happened. The conversation itself still holds the message. A message from earlier in the conversation left out this way lets the turn go on: `context_compacted` says so, with the message in `metadata["excluded"]`.

This needs no `context_window`. It works with every provider: a rejection is recognized by its HTTP status, 400 or 413, and by the provider's wording, such as `maximum context length` or `prompt is too long`. Any other error is not retried. With the `noop` strategy, or with compaction disabled, nothing is retried.

## Strategies

| `strategy` | What it does |
|---|---|
| `agentic` | **Default.** Gives the model a `compact_context` tool to prune, summarize or replace with its own text the tool calls it chooses, and tells it when the context is filling up. At the threshold, `fallback` (`two_phase` by default) compacts as it would on its own. See [Letting the model choose](#letting-the-model-choose). |
| `two_phase` | Prunes, and summarizes only if pruning was not enough (`prune_target`). |
| `prune_only` | Prunes only, and never calls a model. A conversation whose text alone exceeds the threshold stays over it. |
| `noop` | Never compacts automatically. The threshold is not reported either, since it would never be acted on. |

## Letting the model choose

With the `agentic` strategy, the default, the model decides what to compact, before the threshold is reached. It is the default because, evaluated against `two_phase`, it did better: the model knows which stretch of its work it is done with, a size does not. It is given a `compact_context` tool, on the same terms as `read_tool_result`: to an agent with tools of its own or agents to hand off to, and not when one of its own tools has that name. Under every other strategy the tool is not offered and requests are unchanged.

The model names the tool calls to compact by the numbers of the first and the last, both included, and how to compact them (`mode`: `prune`, the default, `summarize` or `replace`), with `keep`, what of those calls it still needs:

```json
{"first": 3, "last": 7}
{"first": 3, "last": 7, "mode": "summarize", "keep": "the file names"}
{"first": 3, "last": 7, "mode": "replace", "keep": "config.yaml and setup.py read; the port is 8080 in both."}
```

- Every response of the model that called tools has a number, from 1, shared by all the calls it made. In each request, every tool result starts with its call's number and the estimated size of the call and of the result, such as `[call 4 · call ~300 tokens · output ~1,900 tokens]`; the call's size includes the text and reasoning of the message that made it, counted on its first result. The tag is added to the request only, never stored, and the summarizer never sees it. Nothing else is tagged, since a model imitates what it reads as its own.
- The numbers never change: they are counted on the whole conversation, compacted calls included, so a call that is pruned or summarized keeps its number and so does every call after it. Two calls in one response therefore use the same numbers, and run one after the other, each on what the previous one left.
- Only calls made before the one compacting can be named. A range that reaches past them is cut rather than refused, and the tool's result says what was asked for, what was left out, and why. The result names the calls it compacted with the tools they called, such as `call 3 (read_file, grep)`, so the model can check it named the ones it meant.

With `prune`, the default, no model is called: the results of those calls longer than `prune_tool_results_over_chars` are each replaced by a line saying what it was and how to read it again (with `read_tool_result`), while the calls and every message stay. That saves the output tokens.

With `summarize`, everything from the first call named to the last result of the last one is replaced by one summary, the messages between them included, written by a separate model call, as in `two_phase`, reasoning included (the `reasoning` option): the model chooses the calls, but does not see the reasoning of the messages it summarizes. That also saves the call tokens and the messages between. A response is always taken whole, with all its results, which providers require. A summary right before or right after is taken in, and so is one inside; a call already summarized stands for its summary. The user's latest request (`keep_last_user_messages`) is never part of it: over it, the longest part on one side is summarized, and the result says so. `keep` is handed to the summarizer as what the summary must preserve.

With `replace`, the same stretch, chosen the same way, is replaced by `keep` itself, as the model wrote it, and no model is called: for a stretch whose gist is short and which the model can state itself, it saves the summarizing call and its wait. `keep` is then required, and a text no shorter than the stretch it would replace is refused, since it would save nothing. No summary of the reasoning is written, so the reasoning summary of an earlier summary it takes in is not carried on.

Any of the three is recorded like an automatic compaction and takes effect from the agent's next step on. The tool's result says which calls were pruned, summarized or replaced, about how many tokens were saved and what share of the context that was. A summary that cannot be written (the summarizing call fails, times out or returns nothing) falls back to pruning the outputs of the calls named, and the tool's result says the summary could not be written, and why, before saying what was pruned; when none of them is long enough to prune either, nothing is recorded and the model is told why.

Once a request reaches `usage_notice_share` of the threshold (80% by default), it ends with a line saying how full the context is and suggesting the tool, such as `[Context usage, written automatically, not by the user: about 84,200 of 100,000 tokens (84%) used before the conversation is compacted automatically. …]`, and adding that a short stretch that would save few tokens is not worth compacting. The line is a suggestion, not an order: worded as an order, it had models compact short stretches one after the other. It is added to the last user message when the request ends with one, and is never stored in the conversation, so it disappears once the context is smaller. It needs a known window, like the threshold.

`agentic` does not compact automatically at `max_context_tokens`: it is the size the line asks the model to keep the context under, 128,000 when it is not set (`about 110,000 tokens used, 86% of the 128,000 to keep the context under. …`), counted from `usage_notice_share` of it and repeated past it. The automatic compaction, which chooses nothing, waits until a request would not fit the window, and its `two_phase` summarizes whenever pruning leaves the request above 80% of the threshold (`prune_target`).

Changing the strategy later keeps the summaries the model made: only the tool and the usage line go.

`domyn run-headless` runs with this strategy and these values, written into its configuration (see [Unattended tasks](../cli/run-headless.md#what-the-agent-works-with)).

## Configuring

### In Python

The strategy and its limits are the `compactor` of the planner strategy:

```python
from domyn.agents.planner_strategy import (
    CompactionPolicy,
    Compactor,
    PruneOnlyCompaction,
)
from domyn.agents.planner_strategy import ToolUseWithThoughtPlannerStrategy

planner = ToolUseWithThoughtPlannerStrategy(
    compactor=Compactor(
        strategy=PruneOnlyCompaction(),
        policy=CompactionPolicy(reserve_tokens=8000, keep_recent_tokens=4000),
    ),
)
```

The strategies are `TwoPhaseCompaction`, `PruneOnlyCompaction`, `NoOpCompaction` and `AgenticCompaction`. `TwoPhaseCompaction(llm_provider=...)` sends the summaries to another model, for example a cheaper one, instead of the agent's; so does `AgenticCompaction(llm_provider=...)` for the summaries the model asks for, and `AgenticCompaction(fallback=PruneOnlyCompaction())` compacts at the threshold without calling a model.

### In YAML

In a [YAML configuration](configuration.md), the `compactor` is set on the strategy entry:

```yaml
planner_strategies:
  - name: default
    type: tool_use_thought
    compactor:
      strategy: prune_only
      reserve_tokens: 8000
      keep_recent_tokens: 4000
```

An unknown `strategy` name falls back to `agentic`, the default, with a warning in the log. A `react` strategy declared with a `compactor` is rejected when the file is loaded.

### In the interactive CLI

`~/.domyn/config.yaml` is a YAML configuration too: the setup wizard writes the `compactor` block under `planner_strategies`, and `context_window` on the provider. Edit them there.

### Options

| Option | Type | Default | Description |
|---|---|---|---|
| `strategy` | `str` | `agentic` | See [Strategies](#strategies). In Python, the `strategy` of the `Compactor`. |
| `reserve_tokens` | `int` | the provider's `max_tokens`, else `16384` | Room kept free below the window, for the reply. |
| `keep_recent_tokens` | `int` | `20000` | Size of the recent part of the conversation that is never compacted. |
| `max_context_tokens` | `int` | 128,000 with `agentic`, none otherwise | With `agentic`, the default, the size the model is asked to keep the context under; the automatic compaction still waits for the window minus `reserve_tokens` (see [Letting the model choose](#letting-the-model-choose)). In Python, `AgenticCompaction(target_tokens=...)` sets the size used when it is not set. With `two_phase` and `prune_only`, compact once a request passes this many tokens, even when the window holds more: the threshold is the smaller of this and the window minus `reserve_tokens`, and wins over the tenth-of-the-window floor. Only when the window is known. |
| `prune_target` | `float`, 0 to 1 | `0.8` with `agentic`, `1` with `two_phase` | With `two_phase`, and the `two_phase` fallback of `agentic`, the share of the threshold pruning alone has to bring the request under for the compaction to stop there; above it, the middle is summarized too. `1` stops at the threshold itself, `0` always summarizes. In Python, `TwoPhaseCompaction(prune_target=0.8)`. |
| `fallback` | `str` | `two_phase` | With `agentic`, the strategy that compacts at the threshold when the model did not; a `two_phase` fallback has a `prune_target` of 0.8 unless it is set. An unknown name, or `agentic`, falls back to `two_phase` with a warning. |
| `usage_notice_share` | `float` | `0.8` | With `agentic`, the share of the threshold from which a request ends with a line on the context's usage; of `max_context_tokens` instead when it is set and below the threshold. Above 0, at most 1. |
| `reasoning` | `ignore`, `read` or `carry` | `carry` | With `two_phase` and `agentic`, what the summary does with the model's reasoning on the messages it replaces. `ignore`: not read, the summary is written from the messages and the short thought of each call. `read`: read in place of the short thoughts, for a fuller account of why; each message is still cut at 2,000 characters. `carry`: read, and summarized in a part of its own, in the same request, which is put before the reasoning of the first assistant message after the summary, between `[My earlier reasoning has been summarized to save context. Summary:]` and `[End of the summary of my earlier reasoning. My reasoning continues here.]`, so the model's next steps continue from it. Only reasoning sent back to the model is there to read or to carry to (`send_reasoning` on the provider, see [Planner strategies](planner-strategies.md)): without it, `carry` reads as `read`. In Python, `ConversationSummarizer(reasoning=SummaryReasoning.CARRY)` as the `summarizer` of `TwoPhaseCompaction`. It replaces `read_full_reasoning`, which is refused: `false` is `ignore`, `true` is `read`. |

`CompactionPolicy` has a few more, in Python only:

| Option | Type | Default | Description |
|---|---|---|---|
| `enabled` | `bool` | `True` | `False` turns automatic compaction off. |
| `protect_first_n` | `int` | `1` | Messages after the system prompt that are never compacted, unless larger than the verbatim tail. |
| `keep_last_user_messages` | `int` | `1` | The latest user messages a summary never replaces, the model's included. |
| `prune_tool_results_over_chars` | `int` | `200` | Tool outputs at or below this length are never pruned. |
| `keep_recent_tool_results` | `int` | `3` | For a [compaction on request](#compacting-on-request): how many of the latest results it leaves alone. |

## Compacting on request

To compact now rather than at the threshold, run a turn with a `COMPACTION_REQUESTED` event instead of a user message:

```python
from domyn.agents import BaseEvent, ExecutionEventType, Part

request = BaseEvent(
    event_type=ExecutionEventType.COMPACTION_REQUESTED,
    author="user",
    content=[Part(text="compact")],
)
async for event in runner.run(..., user_input=request, conversation_id=conversation_id):
    ...
```

It drops the older tool outputs of the agent the user is talking to, and calls no model. It leaves alone the last three results (`keep_recent_tool_results`), counting both tool outputs and the `agent_end` event that closes each agent's run, so after a few turns of one tool call each, only the latest tool output is kept. It does not need a `context_window`, and works with every strategy, `noop` included. The stream is only `context_compaction_start` and `context_compacted`, whose text says how many outputs were dropped and whose `metadata["tokens_saved"]` says how much the next request shrinks. The request is not added to the conversation. The shorter conversation is used from the next request.

In the interactive CLI, `/compact` sends this request, and `/context` shows what the last request contained: the conversation, the [memories](conversations-and-memory.md#long-term-memory) recalled for the turn (counted apart, with how many, though they are part of the conversation's total) and the tool definitions, the correction the provider's count gave them, their total, the share of the window used, and how far the request is from the threshold.

## Events

An automatic compaction shows in the event stream as `context_compaction_start`, before the work starts, and `context_compacted`, when it ends. A summary takes a model call, so an interface can use them to explain the pause, and why the agent may no longer have the details of earlier turns. After a rejected request, `context_compaction_start` carries `rejected: true` in its `metadata`.

`context_compacted` reports two different things in its `metadata`: `changed`, whether anything was dropped or summarized, and `sufficient`, whether the result is under the threshold. A message left out because it does not fit the window shows as a `context_compacted` with `metadata["excluded"]`, or, when it is the user's latest, as the `error_occurred` that ends the turn. A compaction can change a lot and still not be sufficient: with `prune_only`, a conversation whose text alone is over the threshold reports `changed: false, sufficient: false` on every request.

Every `llm_start` also carries `metadata["context_usage"]`, the measurement of the request about to be sent. [Event types](../reference/events.md) lists the fields of all three.

## Next steps

- [LLM providers](llm-providers.md): setting `context_window`.
- [Planner strategies](planner-strategies.md): the strategies that compact, and their other options.
- [Conversations and memory](conversations-and-memory.md): where the conversation and its state are kept.
