"""The model call that summarizes a stretch of the conversation."""

import json
import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from domyn.agents.llm.base import (
    LLMMessage,
    LLMToolCall,
)
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    is_request,
    is_summary_message,
)
from domyn.agents.planner_strategy.context_management.compaction.plan import Budget

_SUMMARY_TAG = re.compile(r"<summary>(.*?)(?:</summary>|<reasoning>|\Z)", re.DOTALL)
_REASONING_TAG = re.compile(r"<reasoning>(.*?)(?:</reasoning>|\Z)", re.DOTALL)


class SummaryReasoning(StrEnum):
    """What the summarizer does with the model's reasoning (`reasoning_content`).

    Only reasoning the provider sends back is on the messages (`send_reasoning`,
    `reasoning_key_in_use`); without it the three read the same. The short thought
    of each call is not this reasoning: it is the call's own `reasoning` argument,
    read in every mode when a message has no text of its own.
    """

    IGNORE = "ignore"
    """Not read: the summary is written from the messages' text, calls and short
    thoughts."""

    READ = "read"
    """Read in place of the short thoughts, for a fuller account of why; the summary
    is still the one user message."""

    CARRY = "carry"
    """Read, and summarized in a part of its own, which is put before the reasoning of
    the first assistant message after the summary: the line of thought the model
    continues from. Only when the agent's provider sends reasoning back; otherwise
    as `READ`."""


class Summary(BaseModel):
    """What the summarizer wrote."""

    text: str
    """The summary of the conversation: the user message standing in for it."""
    reasoning: str | None = None
    """The summary of the agent's reasoning, when it was asked for and written."""


class ConversationSummarizer(BaseModel):
    """Turns a stretch of conversation into one paragraph, by asking a model.

    Separate from the strategy so it can be replaced on its own: the prompt is
    the part most likely to need tuning per deployment, and it should not require
    reimplementing the phase logic around it.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    system_prompt: str = (
        "You are compacting a conversation between a user and an AI agent so it "
        "fits in a smaller context window. The summary replaces only the stretch "
        "below: the start of the conversation and the user's latest request stay "
        "as they are, around it. Write an account of what happened in this "
        "stretch, so the agent can carry on without the original text.\n\n"
        "Keep:\n"
        "- What the user said in this stretch: constraints and preferences they "
        "stated, and any decision they made.\n"
        "- What was done and established: values found, files touched, results "
        "obtained, conclusions reached.\n"
        "- What was tried and failed, and why, so it is not tried again.\n\n"
        "Report only what was done. Do not list open points, pending work or next "
        "steps, and do not restate the task. Be specific: keep names, paths, "
        "identifiers and numbers verbatim. Do not add advice, opinions or a "
        "preamble. Do not invent anything that is not in the text. Write prose, "
        "not a transcript."
    )
    reasoning_prompt: str = (
        "\n\nAnswer in two parts, each inside its tags, with nothing outside them:\n"
        "<summary>\nThe summary described above.\n</summary>\n"
        "<reasoning>\nThe agent's own line of thought in this stretch, as its notes "
        "to itself, in the first person: the plan it was following, what it had "
        "concluded and why, the hypotheses it had not settled, and what it meant to "
        "do next. Only what its reasoning and actions show; do not repeat the facts "
        "the summary already states.\n</reasoning>"
    )
    """Appended to the system prompt when the reasoning is summarized too
    (`SummaryReasoning.CARRY`)."""
    user_preamble: str = "Summarize this conversation:\n\n"
    reasoning: SummaryReasoning = Field(
        default=SummaryReasoning.CARRY,
        description=(
            "What to do with the model's whole reasoning on the messages summarized "
            "(`SummaryReasoning`). Read, it takes the place of each call's short "
            "thought, at many more characters, cut first by `max_chars_per_message`."
        ),
    )
    max_chars_per_message: int = Field(
        default=2_000,
        gt=0,
        description=(
            "Cap on each message fed to the summarizer, but a request and a summary: "
            "what the user wrote, and what an earlier summary kept of it, are the "
            "history the next summary has to keep."
        ),
    )
    max_chars_per_call: int = Field(
        default=500,
        gt=0,
        description=(
            "Cap on the arguments of each tool call fed to the summarizer, so the "
            "paths, commands and values a call names reach the summary while a "
            "long one (a file's whole content) does not fill the message's cap."
        ),
    )
    max_transcript_chars: int = Field(
        default=120_000,
        gt=0,
        description=(
            "Cap on the whole transcript, which the per-message cap does not "
            "give: three hundred messages of two thousand characters is 200k "
            "tokens, so the summarization request would be rejected too — and "
            "then the turn has no way out at all. ~40k tokens at three "
            "characters per token, which fits any window we would be compacting "
            "for."
        ),
    )

    focus_preamble: str = (
        "\n\nThe agent asked that the summary to preserve, in particular, what follows. "
        "It is a request about what to keep, not part of the conversation:\n"
    )
    """Put after the transcript before the agent's own ``focus``, when it gives one."""

    @staticmethod
    def takes_reasoning(agent_provider: Any) -> bool:
        """Whether the agent's provider sends reasoning back to the model.

        The reasoning's summary needs somewhere to go: without it, it would be
        written and never reach the model.
        """
        return isinstance(getattr(agent_provider, "reasoning_key_in_use", None), str)

    async def summarize(
        self,
        messages: list[LLMMessage],
        *,
        llm_provider: Any,
        carry_reasoning: bool = False,
        focus: str = "",
        budget: Budget | None = None,
    ) -> Summary:
        """Ask for the summary, or raise for the caller to handle.

        ``carry_reasoning`` asks for the reasoning's own summary as well, in the same
        request, when the mode is `CARRY`: the caller says whether the agent's
        provider takes reasoning back, as only then is there a place to put it. One
        request for both, so the two are written from the same reading and cannot
        contradict each other.

        ``focus`` is what the agent asked the summary to keep, when it chose the
        stretch itself (``compact_context``): it knows what its task still needs,
        which the summarizer cannot tell.

        With ``budget``, the transcript is kept under its threshold too: the request
        goes to the same model, and one it rejects leaves the turn with no way out.
        """
        carry = carry_reasoning and self.reasoning is SummaryReasoning.CARRY
        tokens_left = None
        if budget is not None:
            # The summarizer's own instructions, sent with any transcript.
            prompt_tokens = budget.estimator.estimate_messages(self._request("", carry, focus))
            tokens_left = max(0, budget.threshold_tokens - prompt_tokens)
        transcript = self._transcript(messages, tokens_left, budget.estimator if budget else None)
        response = await llm_provider.generate(self._request(transcript, carry, focus))
        text = (getattr(response, "content", "") or "").strip()
        summary = self._parse_summary(text) if carry else Summary(text=text)
        if not summary.text:
            raise ValueError("the summarizer returned nothing")
        return summary

    def _request(self, transcript: str, carry: bool = False, focus: str = "") -> list[LLMMessage]:
        system = self.system_prompt + (self.reasoning_prompt if carry else "")
        request = self.user_preamble + transcript
        if focus.strip():
            request += self.focus_preamble + focus.strip()
        return [
            LLMMessage(role="system", content=system),
            LLMMessage(role="user", content=request),
        ]

    def _transcript(
        self, messages: list[LLMMessage], tokens_left: int | None = None, estimator: Any = None
    ) -> str:
        """The stretch as text, kept under the cap (and under ``tokens_left``, as
        ``estimator`` counts them) by dropping the *oldest* part.

        Oldest and not newest: what happened last is what the agent is still
        working on, and a summary missing the recent half is worse than one
        missing the distant half. An earlier summary is the exception, taken first:
        it is all that is left of what came before it. The message that crosses the
        cap keeps its start and its end, so a long paste is not lost whole. What was
        cut is stated rather than silently absent, so the summary does not present
        itself as complete. Raises when no message fits: a summary of that note
        alone would replace what it never read.
        """
        rendered = [(message, self._render(message)) for message in messages]
        summaries = [text for message, text in rendered if text and is_summary_message(message)]
        others = [text for message, text in rendered if text and not is_summary_message(message)]
        chars_left = self.max_transcript_chars
        blank_line = "\n\n"
        if tokens_left is not None and estimator is not None:
            note = f"[{len(others)} earlier messages omitted, too long to include]"
            tokens_left = max(0, tokens_left - estimator.estimate_text(note + blank_line))

        def fit(text: str) -> str | None:
            """``text`` whole, or its start and end in what is left; ``None`` if nothing is."""
            nonlocal chars_left, tokens_left
            chars = chars_left
            if tokens_left is not None and estimator is not None:
                tokens = max(1, estimator.estimate_text(text + blank_line))
                chars = min(chars_left, len(text) * tokens_left // tokens)
                tokens_left -= min(tokens_left, tokens)
            if len(text) > chars:
                chars_left -= min(chars_left, chars)
                return self._start_and_end(text, chars)
            chars_left -= len(text)
            return text

        # An earlier summary larger than the room (after a switch to a smaller
        # window) takes at most half of it, so newer messages still get some.
        for_others = tokens_left - tokens_left // 2 if others and tokens_left is not None else 0
        if tokens_left is not None:
            tokens_left -= for_others
        from_summaries = []
        for text in summaries:
            piece = fit(text)
            if piece is not None:
                from_summaries.append(piece)
        if tokens_left is not None:
            tokens_left += for_others
        kept: list[str] = []
        for text in reversed(others):
            piece = fit(text) if chars_left > 0 else None
            if piece is None:
                break
            kept.append(piece)
        kept.reverse()
        if others and not kept:
            raise ValueError("no message of the span fits under the threshold")

        dropped = len(others) - len(kept)
        if dropped:
            get_logger().info(
                f"summarizer input capped: {dropped} of {len(others)} messages left out"
            )
            kept.insert(0, f"[{dropped} earlier messages omitted, too long to include]")
        return blank_line.join(from_summaries + kept)

    def _render(self, message: LLMMessage) -> str:
        """One message as plain text, for the summarizer to read."""
        body = message.content if isinstance(message.content, str) else ""
        reads = self.reasoning is not SummaryReasoning.IGNORE
        reasoning = (message.reasoning_content or "").strip() if reads else ""
        if message.tool_calls:
            names = ", ".join(self._render_call(call) for call in message.tool_calls)
            # The short thoughts are never a message's text: they are only in each
            # call's `reasoning` argument, and without them a call reaches the
            # summary with no reason behind it. They are read when the message
            # has no text of its own and the whole reasoning is not: it is read
            # unless the mode is `IGNORE`, and only reasoning sent back is here.
            if not body.strip() and not reasoning:
                thoughts = []
                for call in message.tool_calls:
                    try:
                        arguments = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        continue
                    thought = arguments.get("reasoning") if isinstance(arguments, dict) else None
                    if isinstance(thought, str) and thought.strip():
                        thoughts.append(thought.strip())
                body = "\n".join(thoughts)
            body = f"{body} (calls: {names})".strip()
        # Last, so the cap below cuts it before the text and the calls.
        if reasoning:
            body = f"{body}\n(reasoning: {reasoning})".strip()
        if not body:
            return ""
        if len(body) > self.max_chars_per_message and not (
            is_request(message) or is_summary_message(message)
        ):
            body = body[: self.max_chars_per_message] + " …(truncated)"
        who = message.name or message.role
        return f"{who}: {body}"

    def _render_call(self, call: LLMToolCall) -> str:
        """``name(arguments)``, the arguments as the model wrote them but for its
        short thought, which `_render` reads on its own, cut at `max_chars_per_call`."""
        raw = call.function.arguments or ""
        try:
            arguments = json.loads(raw or "{}")
        except json.JSONDecodeError:
            arguments = None
        if isinstance(arguments, dict):
            arguments.pop("reasoning", None)
            raw = json.dumps(arguments, ensure_ascii=False) if arguments else ""
        if len(raw) > self.max_chars_per_call:
            raw = raw[: self.max_chars_per_call] + " …(truncated)"
        return f"{call.function.name}({raw})"

    @staticmethod
    def _parse_summary(text: str) -> Summary:
        """The two parts of a summary written with `reasoning_prompt`.

        Forgiving, since this is a model's output: a missing closing tag ends a part
        at the next one or at the end, and an answer with no `<summary>` tag is the
        summary whole, less any `<reasoning>` part. A reasoning part that is missing or
        empty is ``None``: the conversation's summary is still there to use.
        """
        found = _REASONING_TAG.search(text)
        reasoning = found.group(1).strip() if found else ""
        tagged = _SUMMARY_TAG.search(text)
        if tagged:
            body = tagged.group(1)
        else:
            body = text[: found.start()] + text[found.end() :] if found else text
        return Summary(text=body.strip(), reasoning=reasoning or None)

    @staticmethod
    def _start_and_end(text: str, size: int) -> str | None:
        """``text`` in about ``size`` characters: its start and its end, with the count of
        what was left out between them. ``None`` when not even a start and an end fit."""
        half = (size - 60) // 2
        if half <= 0:
            return None
        left_out = len(text) - 2 * half
        return f"{text[:half]} …({left_out} characters left out)… {text[len(text) - half :]}"
