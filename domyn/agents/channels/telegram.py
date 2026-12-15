"""TelegramChannel — InputChannel implementation for Telegram Bot API.

Setup
-----
1. Create a bot via @BotFather and obtain ``TELEGRAM_BOT_TOKEN``.
2. Install the dependency::

       uv add "domyn[telegram]"

3. Use as the channel in AgentServer::

       from domyn.agents.channels.telegram import TelegramChannel
       from domyn.agents.server import AgentServer

       channel = TelegramChannel(token=os.environ["TELEGRAM_BOT_TOKEN"])
       server = AgentServer(channel=channel, adapter=adapter)
       await server.serve()

How it works
------------
* ``receive()`` polls ``getUpdates`` (long-poll) and yields one ``AGENT_START``
  per incoming message.  Text messages become a text ``Part``; photos, voice
  notes, audio and documents are attached as a
  ``Part(file=File(file_id=..., type=...))`` holding Telegram's own ``file_id``
  (caption, if any, is kept as text), never the download URL ``getFile`` gives,
  which carries the bot token and would reach the history, the hooks and every
  client of the events; a host that needs the bytes resolves the id with
  ``getFile``. A file Telegram will not serve (over 20 MB) is left out.
  A voice note or audio file is also transcribed into a text ``Part`` after it,
  when a ``transcriber`` is given (see ``channels/_voice.py``): only then is the
  URL asked for, and used for that download alone.
* ``send_event()`` / ``send_event_priority()`` call ``sendMessage`` /
  ``sendPhoto`` / ``sendAudio`` / ``sendDocument`` depending on whether the
  RESPONSE event's content contains a ``Part.file``, when the event type is
  ``RESPONSE`` (non-partial).
* **Approvals.** A ``TOOL_NEEDS_FEEDBACK`` (a call that waits for the user) is sent
  as a message naming the action and its arguments, with two buttons, Approve and
  Deny. Pressing one comes back through ``getUpdates`` as a callback query, which
  ``receive()`` yields as the ``TOOL_FEEDBACK`` answering that request; the message
  is then edited to say what was decided. A request is remembered until it is
  answered, or until the chat sends a new message instead (the runner closes the
  waiting call then): a button pressed after that, or after a restart, is told the
  request is no longer waiting. Only the chat the request was sent to can answer it.
  The arguments cannot be changed from the chat: approving runs the call as asked. When
  the tool proposes a pattern for its call, a third button, Allow similar, also allows
  for the rest of the conversation every call the pattern covers. A long
  argument (over 300 characters, or on several lines: a memo) is sent whole, in messages
  of its own just before the request, split between paragraphs to fit Telegram's limit,
  and the request names it "(above)": what is approved is read in full.
* **While the agent works** the chat shows "typing…", renewed every few seconds, from
  the message (or the button) until the answer, an approval request or a failure.
* **Progress.** With ``progress`` (a label for each tool or sub-agent worth showing),
  one status message lists the steps as they start, ticking the ones done, and is
  edited in place rather than sent again: the chat gets one message, not one per step.
  It appears at the first labelled step, and ends saying the work is done, waits for an
  approval, or stopped. Tools and agents with no label are not shown.
* **A turn that fails** (``ERROR_OCCURRED``, or an ``AGENT_END`` carrying an error) is
  told in the chat once, in a line saying the request could not be finished: without it
  the user would wait for an answer that never comes.
* All other event types are silently ignored — Telegram has no concept of
  intermediate trace events.
* **The token stays out of the logs.** Telegram puts it in every request's URL, which
  the HTTP client logs at INFO; a filter on the ``httpx``, ``httpcore`` and ``telegram``
  loggers replaces it with ``<token>``.
* ``conversation_id`` is the Telegram ``chat_id`` (as a string).

Limitations
-----------
* Only one attachment per message is forwarded (Telegram media groups /
  albums are not reassembled).
* Outbound files are sent by ``File.file_id``: a Telegram ``file_id`` (a file
  received earlier) or a URL, which Telegram fetches server-side, so it must be
  publicly reachable.
* No webhook support: long polling only.
* In a group chat, anyone in the group can press an approval button.
* No rate limiting, and no retry on send (a failed getUpdates is retried after 5 s).
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Mapping
from typing import TYPE_CHECKING, Any

from domyn.agents.audio import Transcriber, TranscriptionError
from domyn.agents.channels import _approvals
from domyn.agents.channels._approvals import (
    LABELS,
    Answered,
    FailureNotices,
    PendingApprovals,
    failure_text,
    is_failure,
    outcome,
    verdicts,
)
from domyn.agents.channels._parts import extract_file, extract_text
from domyn.agents.channels._progress import DONE, STOPPED, WAITING, Progress, StatusMessage
from domyn.agents.channels._voice import as_transcriber, transcribe_voice
from domyn.agents.core import BaseEvent, ExecutionEventType, File, FileType, Part, RelayMessage
from domyn.agents.logger import get_logger

logger = get_logger()

if TYPE_CHECKING:
    import telegram


class TelegramChannel:
    """InputChannel that bridges Telegram chats to AgentServer.

    Parameters
    ----------
    token:
        Telegram Bot API token (from @BotFather).
    poll_timeout:
        Long-poll timeout in seconds for ``getUpdates``.  Default: 30.
    transcriber:
        Turns voice notes and audio into text for the agent: a ``Transcriber``
        or its configuration (``{"type": "local"}``). Without one, the agent is
        told a voice message arrived that could not be transcribed.
    progress:
        The steps to show in a status message while the agent works: the name of
        a tool or of a sub-agent, and the label shown for it. None shows none.
    """

    def __init__(
        self,
        token: str,
        poll_timeout: int = 30,
        transcriber: Transcriber | Mapping[str, Any] | None = None,
        progress: Mapping[str, str] | None = None,
    ) -> None:
        self._token = token
        self._poll_timeout = poll_timeout
        self.transcriber = as_transcriber(transcriber)
        self._stop = asyncio.Event()
        # offset tracks the last processed update_id to avoid duplicates
        self._offset: int = 0
        # Approval requests waiting for a button, by the token in the button's data.
        self._pending = PendingApprovals()
        # The "typing…" of each chat whose turn is running, and the chats already told
        # that their turn failed (an error comes as several events).
        self._typing: dict[str, asyncio.Task[None]] = {}
        self._failed = FailureNotices()
        self._progress = Progress(progress)  # each chat's status message, while it lasts
        _hide_token(token)

        # Lazy import: only required when this channel is actually used.
        try:
            import telegram  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                'python-telegram-bot is required for TelegramChannel. Run: uv add "domyn[telegram]"'
            ) from exc

    # ------------------------------------------------------------------
    # InputChannel contract
    # ------------------------------------------------------------------

    async def send_event(self, conversation_id: str, event: BaseEvent) -> None:
        """Send the agent response back to the Telegram chat (best-effort)."""
        await self._maybe_send(conversation_id, event)

    async def send_event_priority(self, conversation_id: str, event: BaseEvent) -> None:
        """Send the agent response back to the Telegram chat (guaranteed)."""
        await self._maybe_send(conversation_id, event)

    async def receive(self) -> AsyncGenerator[tuple[str, RelayMessage], None]:
        """Long-poll Telegram and yield one AGENT_START per incoming message."""
        import telegram

        bot = telegram.Bot(token=self._token)

        logger.info("TelegramChannel: starting long-poll (timeout=%ds)", self._poll_timeout)

        while not self._stop.is_set():
            try:
                updates = await bot.get_updates(
                    offset=self._offset,
                    timeout=self._poll_timeout,
                    allowed_updates=["message", "callback_query"],
                )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("TelegramChannel: getUpdates failed: %s", type(exc).__name__)
                logger.debug("TelegramChannel: getUpdates failure detail: %s", exc, exc_info=True)
                await asyncio.sleep(5)
                continue

            for update in updates:
                self._offset = update.update_id + 1

                query = getattr(update, "callback_query", None)
                if query is not None:
                    answered = await self._answer(bot, query)
                    if answered is not None:
                        self._turn_starts(answered[0], resumes=True)
                        yield answered[0], RelayMessage(payload=answered[1])
                    continue

                message = getattr(update, "message", None)
                if message is None:
                    continue

                parts = await _message_to_parts(bot, message)
                if not parts:
                    continue
                # The download URL carries the bot token: asked for only now.
                parts = await transcribe_voice(
                    parts, self.transcriber, resolve_url=lambda fid: _file_url(bot, fid)
                )

                chat_id = str(message.chat_id)
                conversation_id = chat_id  # one conversation per chat
                # A new message instead of an answer closes the call that was waiting.
                self._forget(conversation_id)
                self._turn_starts(conversation_id)

                event = BaseEvent(
                    event_type=ExecutionEventType.AGENT_START,
                    author="user",
                    content=parts,
                    conversation_id=conversation_id,
                )
                logger.debug(
                    "TelegramChannel: AGENT_START chat_id=%s parts=%d", chat_id, len(parts)
                )
                yield conversation_id, RelayMessage(payload=event)

    async def close(self) -> None:
        """Stop the long-poll loop."""
        self._stop.set()
        for conversation_id in list(self._typing):
            self._stop_typing(conversation_id)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _maybe_send(self, conversation_id: str, event: BaseEvent) -> None:
        """Send a text/media reply for final (non-partial) RESPONSE events, and an
        approval request with its buttons for TOOL_NEEDS_FEEDBACK."""
        kind = event.event_type
        if getattr(event, "is_partial", False):
            return
        if kind in (ExecutionEventType.TOOL_START, ExecutionEventType.AGENT_START):
            label = self._progress.label(event)
            if label is not None:
                await self._show_status(
                    conversation_id, self._progress.started(conversation_id, label)
                )
            return
        if kind == ExecutionEventType.TOOL_NEEDS_FEEDBACK:
            self._stop_typing(conversation_id)
            await self._show_status(
                conversation_id, self._progress.ended(conversation_id, WAITING, keep=True)
            )
            await self._ask(conversation_id, event)
            return
        if is_failure(event):
            self._stop_typing(conversation_id)
            await self._show_status(
                conversation_id, self._progress.ended(conversation_id, STOPPED, failed=True)
            )
            if self._failed.first(conversation_id):
                await self._send_text(conversation_id, failure_text(event))
            return
        if kind == ExecutionEventType.AGENT_END and "request_id" in (event.metadata or {}):
            # The adapter's end of a turn that sent no answer (a streamed one, which
            # the chat does not get): stop typing, and close a status message left open.
            self._stop_typing(conversation_id)
            await self._show_status(conversation_id, self._progress.ended(conversation_id, DONE))
            return
        if kind != ExecutionEventType.RESPONSE:
            return
        self._stop_typing(conversation_id)
        await self._show_status(conversation_id, self._progress.ended(conversation_id, DONE))

        text = extract_text(event)
        file_part = extract_file(event)
        if not text and file_part is None:
            return

        import telegram

        bot = telegram.Bot(token=self._token)
        chat_id = int(conversation_id)
        try:
            if file_part is not None and file_part.file is not None:
                await _send_file(bot, chat_id, file_part.file, caption=text or None)
            else:
                await bot.send_message(chat_id=chat_id, text=text)
            logger.debug("TelegramChannel: sent reply to chat_id=%s", conversation_id)
        except Exception as exc:
            logger.warning(
                "TelegramChannel: failed to send message to chat_id=%s: %s",
                conversation_id,
                type(exc).__name__,
            )
            logger.debug("TelegramChannel: send failure detail: %s", exc, exc_info=True)

    async def _send_text(self, conversation_id: str, text: str) -> None:
        import telegram

        try:
            await telegram.Bot(token=self._token).send_message(
                chat_id=int(conversation_id), text=text
            )
        except Exception as exc:
            logger.warning(
                f"TelegramChannel: failed to send message to chat_id={conversation_id}: "
                f"{type(exc).__name__}"
            )
            logger.debug(f"TelegramChannel: send failure detail: {exc}")

    def _turn_starts(self, conversation_id: str, resumes: bool = False) -> None:
        """A turn starts for a chat: forget its last failure, show "typing…". The status
        message goes on after an approval (``resumes``); a new message starts another."""
        self._failed.turn_starts(conversation_id)
        self._progress.turn_starts(conversation_id, resumes)
        self._stop_typing(conversation_id)
        self._typing[conversation_id] = asyncio.create_task(self._keep_typing(conversation_id))

    def _stop_typing(self, conversation_id: str) -> None:
        task = self._typing.pop(conversation_id, None)
        if task is not None:
            task.cancel()

    async def _keep_typing(self, conversation_id: str) -> None:
        """Telegram shows "typing…" for about five seconds per call: renew it until stopped,
        and give up after ``TYPING_SECONDS`` in case the end of the turn never comes."""
        import telegram

        bot = telegram.Bot(token=self._token)
        loop = asyncio.get_running_loop()
        until = loop.time() + TYPING_SECONDS
        while loop.time() < until:
            try:
                await bot.send_chat_action(chat_id=int(conversation_id), action="typing")
            except Exception as exc:
                logger.debug(f"TelegramChannel: could not show typing: {exc}")
            await asyncio.sleep(4)

    async def _show_status(self, conversation_id: str, status: StatusMessage | None) -> None:
        """Send the status message, or edit it to its new text."""
        import telegram

        if status is None or not status.changed():
            return
        text = status.text()
        bot = telegram.Bot(token=self._token)
        try:
            if status.message_id is None:
                sent = await bot.send_message(chat_id=int(conversation_id), text=text)
                status.message_id = getattr(sent, "message_id", None)
            else:
                await bot.edit_message_text(
                    chat_id=int(conversation_id), message_id=status.message_id, text=text
                )
            status.shown = text
        except Exception as exc:
            logger.debug(f"TelegramChannel: could not show progress: {exc}")

    async def _ask(self, conversation_id: str, request: BaseEvent) -> None:
        """Send an approval request with its Approve and Deny buttons."""
        import telegram

        token = PendingApprovals.new_token()
        keyboard = telegram.InlineKeyboardMarkup(
            [
                [
                    telegram.InlineKeyboardButton(
                        LABELS[verdict], callback_data=f"{verdict}:{token}"
                    )
                    for verdict in verdicts(request)
                ]
            ]
        )
        bot = telegram.Bot(token=self._token)
        try:
            # A long argument (a memo, a script) goes whole in messages of its own first,
            # so what is approved is read in full; the buttons come last.
            for text in long_arguments(request):
                await bot.send_message(chat_id=int(conversation_id), text=text)
            await bot.send_message(
                chat_id=int(conversation_id), text=approval_text(request), reply_markup=keyboard
            )
        except Exception as exc:
            logger.warning(
                "TelegramChannel: failed to send an approval request to chat_id=%s: %s",
                conversation_id,
                type(exc).__name__,
            )
            logger.debug("TelegramChannel: approval send failure detail: %s", exc, exc_info=True)
            return
        self._pending.wait(token, conversation_id, request)
        logger.debug("TelegramChannel: approval request sent to chat_id=%s", conversation_id)

    async def _answer(self, bot: "telegram.Bot", query: Any) -> tuple[str, BaseEvent] | None:
        """The TOOL_FEEDBACK a pressed button gives, or None for a button that answers
        nothing (an old request, another chat's, data that is not ours)."""
        chat_id = str(query.message.chat_id) if query.message is not None else ""
        answer = self._pending.answer(query.data or "", chat_id)
        if not isinstance(answer, Answered):
            await _reply_to_button(bot, query, answer.value)
            return None

        decided = outcome(answer.approve, answer.allowed)
        await _reply_to_button(bot, query, "Approved" if answer.approve else "Denied")
        if query.message is not None:
            try:
                await bot.edit_message_text(
                    chat_id=query.message.chat_id,
                    message_id=query.message.message_id,
                    text=f"{query.message.text or ''}\n\n{decided}",
                )
            except Exception as exc:
                logger.debug(f"TelegramChannel: could not edit the approval message: {exc}")
        logger.debug(f"TelegramChannel: {decided} from chat_id={answer.conversation_id}")
        return answer.conversation_id, answer.feedback

    def _forget(self, conversation_id: str) -> None:
        """Drop the requests waiting in a chat."""
        self._pending.forget(conversation_id)


TYPING_SECONDS = 600
MAX_MESSAGE_CHARS = 3500  # under Telegram's 4096, with room for the outcome line


def approval_text(request: BaseEvent) -> str:
    """The message asking for an approval, sized for Telegram (``_approvals``)."""
    return _approvals.approval_text(request, MAX_MESSAGE_CHARS)


def long_arguments(request: BaseEvent) -> list[str]:
    """The long arguments of a request, whole, in messages sized for Telegram."""
    return _approvals.long_arguments(request, MAX_MESSAGE_CHARS)


class _HideToken(logging.Filter):
    """Replaces the bot's token in a log line with ``<token>``."""

    def __init__(self, token: str) -> None:
        super().__init__()
        self.token = token

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if self.token in message:
            record.msg = message.replace(self.token, "<token>")
            record.args = None
        return True


def _hide_token(token: str) -> None:
    """Keep the token out of the HTTP client's log lines: Telegram puts it in every URL."""
    if not token:
        return
    for name in ("httpx", "httpcore", "telegram"):
        named = logging.getLogger(name)
        if not any(isinstance(f, _HideToken) and f.token == token for f in named.filters):
            named.addFilter(_HideToken(token))


async def _reply_to_button(bot: "telegram.Bot", query: Any, text: str) -> None:
    """Answer a pressed button (Telegram shows a spinner on it until then)."""
    try:
        await bot.answer_callback_query(callback_query_id=query.id, text=text)
    except Exception as exc:
        logger.debug(f"TelegramChannel: could not answer a button: {exc}")


async def _message_to_parts(bot: "telegram.Bot", message: "telegram.Message") -> list[Part]:
    """Convert a Telegram message into a list of Parts (text + at most one file).

    Handles photos (largest size), voice notes, audio and documents. The ``File``
    holds Telegram's ``file_id``, never the URL ``getFile`` gives, which carries the
    bot token; ``getFile`` is asked only to leave out a file Telegram will not serve.
    """
    parts: list[Part] = []
    caption = getattr(message, "caption", None) or getattr(message, "text", None)

    file_id: str | None = None
    file_type: FileType | None = None

    photos = getattr(message, "photo", None)
    voice = getattr(message, "voice", None)
    audio = getattr(message, "audio", None)
    document = getattr(message, "document", None)

    if photos:
        file_id = photos[-1].file_id  # largest resolution is last
        file_type = FileType.IMAGE
    elif voice is not None:
        file_id = voice.file_id
        file_type = FileType.AUDIO
    elif audio is not None:
        file_id = audio.file_id
        file_type = FileType.AUDIO
    elif document is not None:
        file_id = document.file_id
        file_type = FileType.DOCUMENT

    if file_id is not None and file_type is not None:
        try:
            tg_file = await bot.get_file(file_id)
            # Telegram leaves file_path empty for a file it will not serve
            # (over the 20 MB bot download limit).
            if tg_file.file_path:
                parts.append(Part(file=File(file_id=file_id, type=file_type)))
        except Exception as exc:
            logger.warning(
                f"TelegramChannel: failed to resolve file_id={file_id}: {type(exc).__name__}"
            )
            logger.debug(f"TelegramChannel: file resolution failure detail: {exc}", exc_info=True)

    if caption:
        parts.append(Part(text=caption))

    return parts


async def _file_url(bot: "telegram.Bot", file_id: str) -> str:
    """The URL to download a file from. It carries the bot token: use it, never keep it."""
    try:
        tg_file = await bot.get_file(file_id)
    except Exception as exc:
        logger.warning(f"TelegramChannel: could not resolve a file: {type(exc).__name__}")
        logger.debug(f"TelegramChannel: file resolution failure detail: {exc}")
        raise TranscriptionError("Telegram did not give the file's URL") from exc
    if not tg_file.file_path:
        raise TranscriptionError("Telegram does not serve this file")
    return str(tg_file.file_path)


async def _send_file(
    bot: "telegram.Bot",
    chat_id: int,
    file: File,
    caption: str | None,
) -> None:
    """Send a File Part to Telegram using the API method matching its type."""
    if file.type == FileType.IMAGE:
        await bot.send_photo(chat_id=chat_id, photo=file.file_id, caption=caption)
    elif file.type == FileType.AUDIO:
        await bot.send_audio(chat_id=chat_id, audio=file.file_id, caption=caption)
    else:
        await bot.send_document(chat_id=chat_id, document=file.file_id, caption=caption)
