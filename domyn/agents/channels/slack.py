"""SlackChannel — InputChannel implementation via Slack Bolt (Socket Mode).

Setup
-----
1. Create a Slack App at https://api.slack.com/apps:
   - Enable Socket Mode and generate an ``SLACK_APP_TOKEN`` (starts with ``xapp-``),
     with the ``connections:write`` scope.
   - Add the Bot Token OAuth scopes ``chat:write`` and ``im:history``
     (``channels:history`` for channels, ``files:read`` for audio clips).
   - Subscribe to the ``message.im`` (or ``message.channels``) bot event.
   - Turn on Interactivity, for the approval buttons (no request URL with Socket Mode).
   - Under App Home, turn on the Messages Tab and let users send messages from it.
   - Install the app to your workspace and copy the ``SLACK_BOT_TOKEN`` (``xoxb-``).
2. Install the dependency::

       uv add "domyn[slack]"

3. Use as the channel in AgentServer::

       from domyn.agents.channels.slack import SlackChannel
       from domyn.agents.server import AgentServer

       channel = SlackChannel(
           bot_token=os.environ["SLACK_BOT_TOKEN"],
           app_token=os.environ["SLACK_APP_TOKEN"],
       )
       server = AgentServer(channel=channel, adapter=adapter)
       await server.serve()

How it works
------------
* ``receive()`` starts a Slack Bolt app in Socket Mode (no public endpoint needed).
  Each incoming DM or channel mention is converted to an ``AGENT_START`` event:
  the message text becomes a text ``Part``; the first attachment in
  ``event["files"]`` (image/audio/video/other) becomes a
  ``Part(file=File(file_id=url_private, type=...))``; an audio clip is also
  transcribed into a text ``Part`` when a ``transcriber`` is given (see
  ``channels/_voice.py``).
* ``send_event()`` / ``send_event_priority()`` call ``chat.postMessage`` for final
  (non-partial) ``RESPONSE`` events with only text; when the content contains a
  ``Part.file`` the file is downloaded (via ``httpx``) and re-uploaded with
  ``files.upload_v2``.
* **Approvals.** A ``TOOL_NEEDS_FEEDBACK`` (a call that waits for the user) is posted in
  the thread as the action and its arguments, with Approve and Deny buttons. A pressed
  button reaches the app through Socket Mode like a message (the app needs
  Interactivity turned on, and nothing public), and ``receive()`` yields it as the
  ``TOOL_FEEDBACK`` answering that request; the message is then updated to say what was
  decided, without its buttons. When the tool proposes a pattern for its call, a third
  button, Allow similar, also allows for the rest of the thread every call it covers. A button answers once, and only in the thread the
  request was posted in; a new message in that thread closes the request (the runner
  closes the waiting call), and a button pressed after that, or after a restart, is
  told, to its presser only, that the request is no longer waiting. A long argument
  (over 300 characters, or on several lines) is posted whole just before, in messages
  of its own, and the request names it "(above)". The shared rules are in
  ``channels/_approvals.py``.
* **A turn that fails** (``ERROR_OCCURRED``, or an ``AGENT_END`` carrying an error) is
  told in the thread once, or the user would wait for an answer that never comes.
* **Progress.** With ``progress`` (a label for each tool or sub-agent worth showing), one
  status message in the thread lists the steps as they start, ticking the ones done, and
  is updated in place (``channels/_progress.py``). Slack has no "typing…" for a bot
  outside assistant threads, so this is the only sign that the agent is working.
* Nothing the agent writes can mention ``@channel`` or a user, or disguise a link: Slack's
  control characters (``&``, ``<``, ``>``) are escaped in its answers, which keep their
  formatting, and in its arguments, which are posted with formatting off.
* ``conversation_id`` is the Slack ``channel`` ID (DM or channel) combined with
  the ``thread_ts`` when available, so parallel threads stay isolated: **one thread is
  one conversation**. A message written outside a thread, in a DM too, starts another
  conversation with no context of the earlier ones; the bot answers it in a thread of
  its own, which is where the user goes on.

Limitations
-----------
* Only the first attachment per message is forwarded.
* Downloading ``url_private`` requires the bot token as a Bearer header —
  handled internally, but any code reusing ``File.file_id`` directly must do the
  same.
* Block Kit is used for the approval buttons only; reactions are not implemented.
* Anyone in the channel can press an approval button.
* The bot responds to every message in a DM; add a mention filter for public channels.
* No rate-limit handling beyond what Slack Bolt provides by default.
"""

import asyncio
import re
from collections.abc import AsyncGenerator, Mapping
from typing import TYPE_CHECKING, Any

from domyn.agents.audio import Transcriber
from domyn.agents.channels import _approvals
from domyn.agents.channels._approvals import (
    LABELS,
    Answered,
    FailureNotices,
    PendingApprovals,
    Verdict,
    failure_text,
    is_failure,
    outcome,
    verdicts,
)
from domyn.agents.channels._parts import extract_file, extract_text
from domyn.agents.channels._progress import DONE, STOPPED, WAITING, Progress, StatusMessage
from domyn.agents.channels._voice import as_transcriber, transcribe_voice
from domyn.agents.core import BaseEvent, ExecutionEventType, File, FileType, Part, RelayMessage
from domyn.agents.core.user_agent import http_client
from domyn.agents.logger import get_logger

logger = get_logger()

if TYPE_CHECKING:
    from slack_sdk.web.async_client import AsyncWebClient

# A section block holds at most 3000 characters; a message's text is posted in pieces of
# the same size.
MAX_MESSAGE_CHARS = 3000
# The action ids of the approval buttons: ``domyn_approve``, ``domyn_similar``, ``domyn_deny``.
APPROVAL_ACTIONS = re.compile(r"^domyn_(approve|similar|deny)$")

_SLACK_MIMETYPE_PREFIX: dict[str, FileType] = {
    "image": FileType.IMAGE,
    "audio": FileType.AUDIO,
    "video": FileType.VIDEO,
}


class SlackChannel:
    """InputChannel that bridges Slack (Socket Mode) to AgentServer.

    Parameters
    ----------
    bot_token:
        Slack Bot User OAuth Token (``xoxb-…``).
    app_token:
        Slack App-Level Token for Socket Mode (``xapp-…``).
    transcriber:
        Turns audio clips into text for the agent: a ``Transcriber`` or its
        configuration (``{"type": "local"}``). Without one, the agent is told a
        voice message arrived that could not be transcribed.
    progress:
        The steps to show in a status message while the agent works: the name of
        a tool or of a sub-agent, and the label shown for it. None shows none.
    """

    def __init__(
        self,
        bot_token: str,
        app_token: str,
        transcriber: Transcriber | Mapping[str, Any] | None = None,
        progress: Mapping[str, str] | None = None,
    ) -> None:
        self._bot_token = bot_token
        self._app_token = app_token
        self.transcriber = as_transcriber(transcriber)
        self._queue: asyncio.Queue[tuple[str, BaseEvent]] = asyncio.Queue()
        self._stop = asyncio.Event()
        # Approval requests waiting for a button, and the threads told their turn failed.
        self._pending = PendingApprovals()
        self._failed = FailureNotices()
        self._progress = Progress(progress)  # each thread's status message, while it lasts

        try:
            import slack_bolt  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                'slack-bolt is required for SlackChannel. Run: uv add "domyn[slack]"'
            ) from exc

    # ------------------------------------------------------------------
    # InputChannel contract
    # ------------------------------------------------------------------

    async def send_event(self, conversation_id: str, event: BaseEvent) -> None:
        """Send agent response to Slack (best-effort)."""
        await self._maybe_send(conversation_id, event)

    async def send_event_priority(self, conversation_id: str, event: BaseEvent) -> None:
        """Send agent response to Slack (guaranteed)."""
        await self._maybe_send(conversation_id, event)

    async def receive(self) -> AsyncGenerator[tuple[str, RelayMessage], None]:
        """Start Slack Socket Mode handler and yield AGENT_START per message."""
        from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
        from slack_bolt.async_app import AsyncApp

        app = AsyncApp(token=self._bot_token)

        @app.event("message")  # type: ignore[untyped-decorator]
        async def handle_message(event: dict[str, Any], say: object) -> None:
            await self._on_message(event)

        @app.action(APPROVAL_ACTIONS)  # type: ignore[untyped-decorator]
        async def handle_button(ack: Any, body: dict[str, Any], client: Any) -> None:
            await ack()  # within three seconds, or Slack shows the user an error
            answered = await self._answer(body, client)
            if answered is not None:
                await self._queue.put(answered)

        handler = AsyncSocketModeHandler(app, self._app_token)
        await handler.connect_async()
        logger.info("SlackChannel: Socket Mode connected")

        try:
            while not self._stop.is_set():
                try:
                    conversation_id, event = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                    yield conversation_id, RelayMessage(payload=event)
                except TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break
        finally:
            await handler.close_async()

    async def close(self) -> None:
        """Disconnect from Slack Socket Mode."""
        self._stop.set()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _on_message(self, event: dict[str, Any]) -> None:
        """Queue the AGENT_START of a message, unless it is a bot's (ours included)."""
        if event.get("bot_id"):
            return
        text: str = event.get("text", "").strip()
        parts = _message_to_parts(event, text)
        if not parts:
            return
        # url_private is downloaded with the bot token.
        parts = await transcribe_voice(
            parts, self.transcriber, {"Authorization": f"Bearer {self._bot_token}"}
        )

        channel_id: str = event.get("channel", "")
        thread_ts: str = event.get("thread_ts", event.get("ts", ""))
        # Use channel+thread as conversation_id so threads stay isolated.
        conversation_id = f"{channel_id}:{thread_ts}"
        # A new message instead of an answer closes the call that was waiting.
        self._pending.forget(conversation_id)
        self._failed.turn_starts(conversation_id)
        self._progress.turn_starts(conversation_id)

        start_event = BaseEvent(
            event_type=ExecutionEventType.AGENT_START,
            author="user",
            content=parts,
            conversation_id=conversation_id,
        )
        await self._queue.put((conversation_id, start_event))
        logger.debug("SlackChannel: AGENT_START channel=%s parts=%d", channel_id, len(parts))

    def _client(self) -> "AsyncWebClient":
        from slack_sdk.web.async_client import AsyncWebClient

        return AsyncWebClient(token=self._bot_token)

    async def _maybe_send(self, conversation_id: str, event: BaseEvent) -> None:
        """Post a text/file message for final (non-partial) RESPONSE events, an approval
        request with its buttons for TOOL_NEEDS_FEEDBACK, and a line when a turn fails."""
        if getattr(event, "is_partial", False):
            return
        kind = event.event_type
        if kind in (ExecutionEventType.TOOL_START, ExecutionEventType.AGENT_START):
            label = self._progress.label(event)
            if label is not None:
                await self._show_status(
                    conversation_id, self._progress.started(conversation_id, label)
                )
            return
        if kind == ExecutionEventType.TOOL_NEEDS_FEEDBACK:
            await self._show_status(
                conversation_id, self._progress.ended(conversation_id, WAITING, keep=True)
            )
            await self._ask(conversation_id, event)
            return
        if is_failure(event):
            await self._show_status(
                conversation_id, self._progress.ended(conversation_id, STOPPED, failed=True)
            )
            if self._failed.first(conversation_id):
                await self._post(conversation_id, failure_text(event))
            return
        if kind == ExecutionEventType.AGENT_END and "request_id" in (event.metadata or {}):
            # The adapter's end of a turn that sent no answer: close a status message
            # left open.
            await self._show_status(conversation_id, self._progress.ended(conversation_id, DONE))
            return
        if kind != ExecutionEventType.RESPONSE:
            return
        await self._show_status(conversation_id, self._progress.ended(conversation_id, DONE))

        text = extract_text(event)
        file_part = extract_file(event)
        if not text and file_part is None:
            return

        # conversation_id is "channel_id:thread_ts"
        parts = conversation_id.split(":", 1)
        channel_id = parts[0]
        thread_ts = parts[1] if len(parts) > 1 else None

        client = self._client()
        try:
            if file_part is not None and file_part.file is not None:
                await self._send_file(client, channel_id, thread_ts, file_part.file, text)
            else:
                # Escaped, formatting kept: bold and code still show, but nothing the
                # agent writes can mention @channel or a user, or disguise a link.
                kwargs: dict[str, Any] = {"channel": channel_id, "text": _escape(text)}
                if thread_ts:
                    kwargs["thread_ts"] = thread_ts
                await client.chat_postMessage(**kwargs)
            logger.debug("SlackChannel: sent reply to channel=%s", channel_id)
        except Exception as exc:
            logger.warning(
                "SlackChannel: failed to send message to %s: %s", channel_id, type(exc).__name__
            )
            logger.debug("SlackChannel: send failure detail: %s", exc, exc_info=True)

    async def _post(self, conversation_id: str, text: str, **extra: Any) -> dict[str, Any] | None:
        """Post ``text`` in the conversation's thread as it is written: Slack's control
        characters escaped and formatting off. The response, or None when it failed."""
        channel_id, _, thread_ts = conversation_id.partition(":")
        kwargs: dict[str, Any] = {"channel": channel_id, "text": _escape(text), "mrkdwn": False}
        if thread_ts:
            kwargs["thread_ts"] = thread_ts
        try:
            response = await self._client().chat_postMessage(**kwargs, **extra)
        except Exception as exc:
            logger.warning(
                f"SlackChannel: failed to post to channel={channel_id}: {type(exc).__name__}"
            )
            logger.debug(f"SlackChannel: post failure detail: {exc}")
            return None
        return dict(getattr(response, "data", None) or {"ok": True})

    async def _show_status(self, conversation_id: str, status: StatusMessage | None) -> None:
        """Post the status message in the thread, or update it to its new text."""
        if status is None or not status.changed():
            return
        text = status.text()
        if status.message_id is None:
            posted = await self._post(conversation_id, text)
            if posted is None:
                return
            status.message_id = posted.get("ts")
        else:
            channel_id = conversation_id.partition(":")[0]
            try:
                await self._client().chat_update(
                    channel=channel_id, ts=status.message_id, text=_escape(text)
                )
            except Exception as exc:
                logger.debug(f"SlackChannel: could not update the status message: {exc}")
                return
        status.shown = text

    async def _ask(self, conversation_id: str, request: BaseEvent) -> None:
        """Post an approval request with its Approve and Deny buttons. A long argument
        goes whole in messages of its own first, so what is approved is read in full."""
        for text in _approvals.long_arguments(request, MAX_MESSAGE_CHARS):
            if await self._post(conversation_id, text) is None:
                return
        token = PendingApprovals.new_token()
        text = _approvals.approval_text(request, MAX_MESSAGE_CHARS)
        blocks = [
            {"type": "section", "text": {"type": "plain_text", "text": text}},
            {
                "type": "actions",
                "block_id": "domyn_approval",
                "elements": [_button(verdict, token) for verdict in verdicts(request)],
            },
        ]
        if await self._post(conversation_id, text, blocks=blocks) is None:
            return
        self._pending.wait(token, conversation_id, request)
        logger.debug(f"SlackChannel: approval request sent to {conversation_id}")

    async def _answer(self, body: dict[str, Any], client: Any) -> tuple[str, BaseEvent] | None:
        """The TOOL_FEEDBACK a pressed button gives, or None for a button that answers
        nothing (an old request, another thread's), whose presser is told why."""
        action = (body.get("actions") or [{}])[0]
        channel_id = (body.get("channel") or {}).get("id", "")
        message = body.get("message") or {}
        thread_ts = message.get("thread_ts") or message.get("ts", "")
        answer = self._pending.answer(action.get("value", ""), f"{channel_id}:{thread_ts}")
        if not isinstance(answer, Answered):
            try:
                await client.chat_postEphemeral(
                    channel=channel_id,
                    user=(body.get("user") or {}).get("id", ""),
                    text=answer.value,
                    thread_ts=thread_ts or None,
                )
            except Exception as exc:
                logger.debug(f"SlackChannel: could not answer a button: {exc}")
            return None

        decided = outcome(answer.approve, answer.allowed)
        request_text = ((message.get("blocks") or [{}])[0].get("text") or {}).get("text", "")
        try:  # the request without its buttons, and what was decided
            await client.chat_update(
                channel=channel_id,
                ts=message.get("ts", ""),
                text=_escape(f"{request_text}\n\n{decided}"),
                blocks=[
                    {
                        "type": "section",
                        "text": {"type": "plain_text", "text": f"{request_text}\n\n{decided}"},
                    }
                ],
            )
        except Exception as exc:
            logger.debug(f"SlackChannel: could not update the approval message: {exc}")
        self._failed.turn_starts(answer.conversation_id)
        self._progress.turn_starts(answer.conversation_id, resumes=True)
        logger.debug(f"SlackChannel: {decided} in {answer.conversation_id}")
        return answer.conversation_id, answer.feedback

    async def _send_file(
        self,
        client: "AsyncWebClient",
        channel_id: str,
        thread_ts: str | None,
        file: File,
        caption: str,
    ) -> None:
        """Download the File.file_id and re-upload it to Slack via files.upload_v2."""
        async with http_client() as download:
            resp = await download.get(file.file_id)
            resp.raise_for_status()
            content = resp.content

        kwargs: dict[str, Any] = {
            "channel": channel_id,
            "file": content,
            "filename": file.file_id.rsplit("/", 1)[-1] or "file",
        }
        if caption:
            kwargs["initial_comment"] = _escape(caption)
        if thread_ts:
            kwargs["thread_ts"] = thread_ts
        await client.files_upload_v2(**kwargs)


_STYLES = {Verdict.APPROVE: "primary", Verdict.DENY: "danger"}  # Allow similar: plain


def _button(verdict: Verdict, token: str) -> dict[str, Any]:
    button = {
        "type": "button",
        "text": {"type": "plain_text", "text": LABELS[verdict]},
        "action_id": f"domyn_{verdict}",
        "value": f"{verdict}:{token}",
    }
    if verdict in _STYLES:
        button["style"] = _STYLES[verdict]
    return button


def _escape(text: str) -> str:
    """Slack's control characters as entities: ``<!channel>`` stays text, not a mention."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _message_to_parts(event: dict[str, Any], text: str) -> list[Part]:
    """Convert a Slack message event into text + file Parts.

    The first entry in ``event["files"]`` (if any) becomes a
    ``Part(file=File(file_id=url_private, type=...))``; ``url_private`` requires
    the bot token as a Bearer header to download.
    """
    parts: list[Part] = []
    files = event.get("files") or []
    if files:
        first = files[0]
        mimetype: str = first.get("mimetype", "")
        file_type = FileType.DOCUMENT
        for prefix, ftype in _SLACK_MIMETYPE_PREFIX.items():
            if mimetype.startswith(prefix):
                file_type = ftype
                break
        url = first.get("url_private")
        if url:
            parts.append(Part(file=File(file_id=url, type=file_type)))
    if text:
        parts.append(Part(text=text))
    return parts
