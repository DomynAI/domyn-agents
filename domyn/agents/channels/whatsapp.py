"""WhatsAppChannel — InputChannel implementation via WhatsApp Cloud API (Meta).

Setup
-----
1. Create a Meta App, enable WhatsApp Business and get:
   - ``WHATSAPP_TOKEN``      — permanent system user token
   - ``WHATSAPP_PHONE_ID``   — phone number ID (sender)
   - ``WHATSAPP_VERIFY_TOKEN`` — arbitrary string you set for webhook verification
   - ``WHATSAPP_APP_SECRET`` — the app's secret (App settings → Basic), which Meta signs
     every webhook request with
2. No extra dependencies needed — uses ``httpx`` (already a core dependency) for
   outbound HTTP and the stdlib ``asyncio`` HTTP server for the inbound webhook.

3. Expose a public webhook endpoint (e.g. with ngrok during development) and
   register it in the Meta App dashboard pointing to ``/webhook``.

4. Use as the channel in AgentServer::

       from domyn.agents.channels.whatsapp import WhatsAppChannel
       from domyn.agents.server import AgentServer

       channel = WhatsAppChannel(
           token=os.environ["WHATSAPP_TOKEN"],
           phone_number_id=os.environ["WHATSAPP_PHONE_ID"],
           verify_token=os.environ["WHATSAPP_VERIFY_TOKEN"],
           app_secret=os.environ["WHATSAPP_APP_SECRET"],
           webhook_host="0.0.0.0",
           webhook_port=8080,
       )
       server = AgentServer(channel=channel, adapter=adapter)
       await server.serve()

How it works
------------
* ``receive()`` starts a minimal ``asyncio`` HTTP server that handles the Meta
  webhook.  Each incoming message is converted to an ``AGENT_START`` event and
  yielded: text messages become a text ``Part``; image/audio/video/document
  messages have their ``media_id`` resolved (one extra Graph API GET) to a
  temporary downloadable URL and attached as ``Part(file=File(file_id=..., type=...))``;
  a voice note is also transcribed into a text ``Part`` when a ``transcriber``
  is given (see ``channels/_voice.py``)
  (caption, if any, is kept as text).  The GET used by Meta for webhook
  verification is handled automatically.
* ``send_event()`` / ``send_event_priority()`` use ``httpx.AsyncClient`` to POST
  to the WhatsApp Cloud API ``/messages`` endpoint for final (non-partial)
  ``RESPONSE`` events — as a text message, or as an image/audio/document message
  (by ``link``) when the content contains a ``Part.file``.
* **Approvals.** A ``TOOL_NEEDS_FEEDBACK`` (a call that waits for the user) is sent as an
  interactive message: the action and its arguments, with two reply buttons, Approve and
  Deny, and a third, Allow similar, when the tool proposes a pattern for its call (it
  also allows, for the rest of the conversation, every call the pattern covers; the
  pattern is in the message, as a button's title holds 20 characters). A pressed button comes back through the webhook as a message of type
  ``interactive``, which ``receive()`` yields as the ``TOOL_FEEDBACK`` answering that
  request, and the chat is told what was decided. A button answers once, and only from
  the number the request was sent to; a new message from that number closes the request
  (the runner closes the waiting call), and a button pressed after that, or after a
  restart, is told the request is no longer waiting. An interactive message's text holds
  at most 1024 characters: a long argument (over 300 characters, or on several lines) is
  sent whole just before, in messages of its own, and the request names it "(above)"; a
  request still longer than that is sent as text before the buttons. Meta delivers a
  message more than once at times: a button reply already seen is dropped. The shared
  rules are in ``channels/_approvals.py``.
* **A turn that fails** (``ERROR_OCCURRED``, or an ``AGENT_END`` carrying an error) is
  told in the chat once, or the user would wait for an answer that never comes.
* **While the agent works** the chat shows "typing…": the user's message (or button
  reply) is marked as read with a typing indicator, which WhatsApp drops after 25 s, so
  it is sent again every ``TYPING_RENEW_SECONDS`` until the answer, an approval request
  or a failure, and given up after ``TYPING_SECONDS``. There is no status message:
  WhatsApp does not let a business edit a message it sent, so each step would be a
  message of its own.
* **Only Meta's requests are read.** Meta signs every webhook request with the app's
  secret (``X-Hub-Signature-256``, an HMAC-SHA256 of the body); a request whose
  signature is missing or wrong is refused with 403 and starts nothing. Without the
  check, anyone who knows the webhook's address could write in the conversation of any
  number, as that number, and have the agent answer it. The request is read whole, by
  its ``Content-Length`` (at most ``MAX_BODY_BYTES``), since the signature covers every
  byte of it.
* ``conversation_id`` is the sender's WhatsApp phone number (wa_id).

Limitations
-----------
* Outbound files are sent by ``link`` (``File.file_id`` must be a publicly
  reachable URL); uploading raw bytes via the ``/media`` endpoint is not
  implemented.
* Downloading the resolved media URL requires the same Bearer token used for
  the Graph API — the URL alone is not enough (Meta signs it to the app).
* No deduplication of ordinary messages (Meta may deliver the same message more than
  once); button replies are deduplicated.
* Anyone can write to the bot's number: the signature proves a message comes from
  that number, not that the number may use the agent.
"""

import asyncio
import hashlib
import hmac
import json
import urllib.parse
from asyncio import StreamReader, StreamWriter
from collections import deque
from collections.abc import AsyncGenerator, Mapping
from typing import Any

from domyn.agents.audio import Transcriber
from domyn.agents.channels import _approvals
from domyn.agents.channels._approvals import (
    LABELS,
    Answered,
    FailureNotices,
    PendingApprovals,
    action_name,
    failure_text,
    is_failure,
    outcome,
    verdicts,
)
from domyn.agents.channels._parts import extract_file, extract_text
from domyn.agents.channels._voice import as_transcriber, transcribe_voice
from domyn.agents.core import BaseEvent, ExecutionEventType, File, FileType, Part, RelayMessage
from domyn.agents.core.user_agent import http_client
from domyn.agents.logger import get_logger

logger = get_logger()

_GRAPH_API = "https://graph.facebook.com/v19.0"

TYPING_SECONDS = 600
TYPING_RENEW_SECONDS = 20  # WhatsApp drops the indicator after 25 s
MAX_TEXT_CHARS = 4000  # a text message's body holds at most 4096 characters
MAX_BUTTON_TEXT_CHARS = 1024  # an interactive message's body
MAX_BODY_BYTES = 1_000_000  # a webhook request's body; Meta's are a few kilobytes
_SEEN_REPLIES = 256  # button replies remembered, to drop one Meta delivers again

_WHATSAPP_MEDIA_TYPES: dict[str, FileType] = {
    "image": FileType.IMAGE,
    "audio": FileType.AUDIO,
    "video": FileType.VIDEO,
    "document": FileType.DOCUMENT,
}


class WhatsAppChannel:
    """InputChannel that bridges WhatsApp Cloud API to AgentServer.

    Parameters
    ----------
    token:
        Meta permanent system user access token.
    phone_number_id:
        The WhatsApp sender phone number ID (from Meta App dashboard).
    verify_token:
        The verification token you registered in the Meta webhook settings.
    app_secret:
        The Meta app's secret, which every webhook request is signed with: a request
        without its signature is refused. Required.
    webhook_host:
        Host to bind the local webhook server.  Default: ``"0.0.0.0"``.
    webhook_port:
        Port to bind the local webhook server.  Default: ``8080``.
    transcriber:
        Turns voice notes into text for the agent: a ``Transcriber`` or its
        configuration (``{"type": "local"}``). Without one, the agent is told a
        voice message arrived that could not be transcribed.
    """

    def __init__(
        self,
        token: str,
        phone_number_id: str,
        verify_token: str,
        app_secret: str,
        webhook_host: str = "0.0.0.0",
        webhook_port: int = 8080,
        transcriber: Transcriber | Mapping[str, Any] | None = None,
    ) -> None:
        self._token = token
        self._phone_number_id = phone_number_id
        self._verify_token = verify_token
        if not app_secret:
            raise ValueError(
                "WhatsAppChannel needs the Meta app's secret (App settings → Basic): "
                "without it, anyone who knows the webhook's address could write as any number."
            )
        self._app_secret = app_secret.encode()
        self._webhook_host = webhook_host
        self._webhook_port = webhook_port
        self.transcriber = as_transcriber(transcriber)
        self._queue: asyncio.Queue[tuple[str, BaseEvent]] = asyncio.Queue()
        self._stop = asyncio.Event()
        self._server: asyncio.Server | None = None
        # Approval requests waiting for a button, the numbers told their turn failed, and
        # the ids of the button replies already handled.
        self._pending = PendingApprovals()
        self._failed = FailureNotices()
        self._seen: deque[str] = deque(maxlen=_SEEN_REPLIES)
        # The "typing…" of each number whose turn is running.
        self._typing: dict[str, asyncio.Task[None]] = {}

    # ------------------------------------------------------------------
    # InputChannel contract
    # ------------------------------------------------------------------

    async def send_event(self, conversation_id: str, event: BaseEvent) -> None:
        """Send agent response to WhatsApp (best-effort)."""
        await self._maybe_send(conversation_id, event)

    async def send_event_priority(self, conversation_id: str, event: BaseEvent) -> None:
        """Send agent response to WhatsApp (guaranteed)."""
        await self._maybe_send(conversation_id, event)

    async def receive(self) -> AsyncGenerator[tuple[str, RelayMessage], None]:
        """Start webhook server and yield AGENT_START for each incoming message."""
        self._server = await asyncio.start_server(
            self._handle_connection,
            self._webhook_host,
            self._webhook_port,
        )
        logger.info(
            "WhatsAppChannel: webhook listening on %s:%d",
            self._webhook_host,
            self._webhook_port,
        )

        async with self._server:
            await self._server.start_serving()
            while not self._stop.is_set():
                try:
                    conversation_id, event = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                    yield conversation_id, RelayMessage(payload=event)
                except TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break

    async def close(self) -> None:
        """Stop the webhook server."""
        self._stop.set()
        for wa_id in list(self._typing):
            self._stop_typing(wa_id)
        if self._server is not None:
            self._server.close()

    # ------------------------------------------------------------------
    # Webhook HTTP server (stdlib asyncio, no extra deps)
    # ------------------------------------------------------------------

    async def _handle_connection(self, reader: StreamReader, writer: StreamWriter) -> None:
        """Handle one HTTP connection from Meta's webhook."""
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            request_line, _, header_block = head.partition(b"\r\n")
            method, path, _ = request_line.decode().split(" ", 2)
            headers = _headers(header_block)

            if method == "GET":
                response = self._handle_verification(path)
            elif method == "POST":
                length = int(headers.get("content-length", "0") or 0)
                if not 0 <= length <= MAX_BODY_BYTES:
                    response = b"HTTP/1.1 413 Content Too Large\r\n\r\n"
                else:
                    # The whole body: the signature covers every byte of it.
                    body = await reader.readexactly(length)
                    if self._signed(body, headers.get("x-hub-signature-256", "")):
                        response = await self._handle_webhook(body)
                    else:
                        logger.warning(
                            "WhatsAppChannel: refused a request without a valid signature"
                        )
                        response = b"HTTP/1.1 403 Forbidden\r\n\r\n"
            else:
                response = b"HTTP/1.1 405 Method Not Allowed\r\n\r\n"

            writer.write(response)
            await writer.drain()
        except Exception as exc:
            logger.debug("WhatsAppChannel: connection handler error: %s", exc)
        finally:
            writer.close()

    def _signed(self, body: bytes, signature: str) -> bool:
        """Whether Meta signed this body with the app's secret (``sha256=<hex>``)."""
        expected = hmac.new(self._app_secret, body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(f"sha256={expected}", signature.strip())

    def _handle_verification(self, path: str) -> bytes:
        """Respond to Meta's hub.challenge verification request."""
        parsed = urllib.parse.urlparse(path)
        params = urllib.parse.parse_qs(parsed.query)
        mode = params.get("hub.mode", [""])[0]
        token = params.get("hub.verify_token", [""])[0]
        challenge = params.get("hub.challenge", [""])[0]

        if mode == "subscribe" and token == self._verify_token and challenge:
            logger.info("WhatsAppChannel: webhook verified")
            body = challenge.encode()
            return (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n"
                b"\r\n" + body
            )
        return b"HTTP/1.1 403 Forbidden\r\n\r\n"

    async def _handle_webhook(self, body: bytes) -> bytes:
        """Parse Meta webhook payload and enqueue AGENT_START events."""
        try:
            data = json.loads(body)
        except Exception:
            return b"HTTP/1.1 400 Bad Request\r\n\r\n"

        try:
            for entry in data.get("entry", []):
                for change in entry.get("changes", []):
                    value = change.get("value", {})
                    for message in value.get("messages", []):
                        wa_id = message.get("from", "")
                        if not wa_id:
                            continue
                        if _button_reply(message) is not None:
                            answered = await self._answer(wa_id, message)
                            if answered is not None:
                                await self._queue.put(answered)
                            continue
                        parts = await self._message_to_parts(message)
                        if not parts:
                            continue  # a reaction, a sticker…: no turn, nothing closed
                        # A new message instead of an answer closes the call that was waiting.
                        self._pending.forget(wa_id)
                        self._failed.turn_starts(wa_id)
                        self._start_typing(wa_id, str(message.get("id") or ""))
                        event = BaseEvent(
                            event_type=ExecutionEventType.AGENT_START,
                            author="user",
                            content=parts,
                            conversation_id=wa_id,
                        )
                        await self._queue.put((wa_id, event))
                        logger.debug(
                            "WhatsAppChannel: AGENT_START wa_id=%s parts=%d",
                            wa_id,
                            len(parts),
                        )
        except Exception as exc:
            logger.warning("WhatsAppChannel: error parsing webhook payload: %s", type(exc).__name__)
            logger.debug("WhatsAppChannel: webhook payload parse detail: %s", exc, exc_info=True)

        return b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK"

    async def _message_to_parts(self, message: dict[str, Any]) -> list[Part]:
        """Convert a WhatsApp message payload into text + file Parts.

        Text messages yield a single text ``Part``.  Media messages (image,
        audio, video, document) have their ``media_id`` resolved to a
        temporary downloadable URL via one extra Graph API GET.
        """
        msg_type = message.get("type") or ""
        parts: list[Part] = []

        if msg_type == "text":
            text = message.get("text", {}).get("body", "")
            if text:
                parts.append(Part(text=text))
            return parts

        file_type = _WHATSAPP_MEDIA_TYPES.get(msg_type)
        if file_type is None:
            return parts

        media = message.get(msg_type, {})
        media_id = media.get("id")
        caption = media.get("caption")
        if media_id:
            uri = await self._resolve_media_url(media_id)
            if uri:
                parts.append(Part(file=File(file_id=uri, type=file_type)))
        if caption:
            parts.append(Part(text=caption))
        # Media URLs are downloaded with the same token as the Graph API.
        return await transcribe_voice(
            parts, self.transcriber, {"Authorization": f"Bearer {self._token}"}
        )

    async def _resolve_media_url(self, media_id: str) -> str | None:
        """Resolve a WhatsApp media_id to a temporary downloadable URL."""
        url = f"{_GRAPH_API}/{media_id}"
        headers = {"Authorization": f"Bearer {self._token}"}
        try:
            async with http_client() as client:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                result = resp.json().get("url")
                return str(result) if result is not None else None
        except Exception as exc:
            logger.warning(
                "WhatsAppChannel: failed to resolve media_id=%s: %s", media_id, type(exc).__name__
            )
            logger.debug("WhatsAppChannel: media resolution failure detail: %s", exc, exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _maybe_send(self, conversation_id: str, event: BaseEvent) -> None:
        """Send a text/media message for final (non-partial) RESPONSE events, an approval
        request with its buttons for TOOL_NEEDS_FEEDBACK, and a line when a turn fails."""
        if getattr(event, "is_partial", False):
            return
        kind = event.event_type
        if kind == ExecutionEventType.TOOL_NEEDS_FEEDBACK:
            self._stop_typing(conversation_id)
            await self._ask(conversation_id, event)
            return
        if is_failure(event):
            self._stop_typing(conversation_id)
            if self._failed.first(conversation_id):
                await self._send(_text_payload(conversation_id, failure_text(event)))
            return
        if kind == ExecutionEventType.AGENT_END and "request_id" in (event.metadata or {}):
            self._stop_typing(conversation_id)  # the adapter's end of the turn
            return
        if kind != ExecutionEventType.RESPONSE:
            return
        self._stop_typing(conversation_id)

        text = extract_text(event)
        file_part = extract_file(event)
        if not text and file_part is None:
            return
        if await self._send(_build_send_payload(conversation_id, text, file_part)):
            logger.debug("WhatsAppChannel: sent reply to wa_id=%s", conversation_id)

    async def _send(self, payload: dict[str, Any], quiet: bool = False) -> bool:
        """POST one message to the Cloud API; whether it was accepted. ``quiet`` logs a
        refusal at debug only, for what is not worth a warning (the typing indicator)."""
        url = f"{_GRAPH_API}/{self._phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        try:
            async with http_client() as client:
                resp = await client.post(url, headers=headers, content=json.dumps(payload))
                if resp.status_code not in (200, 201):
                    log = logger.debug if quiet else logger.warning
                    log(f"WhatsAppChannel: send failed status={resp.status_code}")
                    logger.debug("WhatsAppChannel: send failure body", payload={"body": resp.text})
                    return False
        except Exception as exc:
            log = logger.debug if quiet else logger.warning
            log(f"WhatsAppChannel: failed to send to {payload.get('to')}: {type(exc).__name__}")
            logger.debug("WhatsAppChannel: send failure detail: %s", exc, exc_info=True)
            return False
        return True

    def _start_typing(self, wa_id: str, message_id: str) -> None:
        """Show "typing…" in reply to a message, until the turn stops it."""
        self._stop_typing(wa_id)
        if message_id:
            self._typing[wa_id] = asyncio.create_task(self._keep_typing(message_id))

    def _stop_typing(self, wa_id: str) -> None:
        task = self._typing.pop(wa_id, None)
        if task is not None:
            task.cancel()

    async def _keep_typing(self, message_id: str) -> None:
        """Mark the message as read with a typing indicator, again every
        ``TYPING_RENEW_SECONDS``; given up after ``TYPING_SECONDS``, or at the first
        refusal (an API version without the indicator)."""
        payload = {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": message_id,
            "typing_indicator": {"type": "text"},
        }
        loop = asyncio.get_running_loop()
        until = loop.time() + TYPING_SECONDS
        while loop.time() < until:
            if not await self._send(payload, quiet=True):
                return
            await asyncio.sleep(TYPING_RENEW_SECONDS)

    async def _ask(self, conversation_id: str, request: BaseEvent) -> None:
        """Send an approval request with its Approve and Deny reply buttons. A long
        argument goes whole in messages of its own first, so what is approved is read in
        full; a request too long for the buttons' message goes before them as text."""
        before = _approvals.long_arguments(request, MAX_TEXT_CHARS)
        text = _approvals.approval_text(request, MAX_TEXT_CHARS)
        if len(text) > MAX_BUTTON_TEXT_CHARS:
            before.append(text)
            text = f"Approval needed: {action_name(request)} (above)"
        for piece in before:
            if not await self._send(_text_payload(conversation_id, piece)):
                return
        token = PendingApprovals.new_token()
        payload = {
            "messaging_product": "whatsapp",
            "to": conversation_id,
            "type": "interactive",
            "interactive": {
                "type": "button",
                "body": {"text": text},
                "action": {
                    "buttons": [
                        _reply_button(f"{verdict}:{token}", LABELS[verdict])
                        for verdict in verdicts(request)
                    ]
                },
            },
        }
        if not await self._send(payload):
            return
        self._pending.wait(token, conversation_id, request)
        logger.debug("WhatsAppChannel: approval request sent to wa_id=%s", conversation_id)

    async def _answer(self, wa_id: str, message: dict[str, Any]) -> tuple[str, BaseEvent] | None:
        """The TOOL_FEEDBACK a pressed button gives, or None for a button that answers
        nothing (an old request, another number's, a reply delivered again)."""
        message_id = str(message.get("id") or "")
        if message_id and message_id in self._seen:
            return None
        if message_id:
            self._seen.append(message_id)
        answer = self._pending.answer(_button_reply(message) or "", wa_id)
        if not isinstance(answer, Answered):
            await self._send(_text_payload(wa_id, answer.value))
            return None
        decided = outcome(answer.approve, answer.allowed)
        await self._send(_text_payload(wa_id, decided))
        self._failed.turn_starts(wa_id)
        self._start_typing(wa_id, message_id)
        logger.debug(f"WhatsAppChannel: {decided} from wa_id={wa_id}")
        return answer.conversation_id, answer.feedback


_FILE_TYPE_TO_WHATSAPP = {
    FileType.IMAGE: "image",
    FileType.AUDIO: "audio",
    FileType.VIDEO: "video",
    FileType.DOCUMENT: "document",
}


def _headers(block: bytes) -> dict[str, str]:
    """An HTTP request's headers, by lowercase name."""
    headers: dict[str, str] = {}
    for line in block.decode("latin-1").split("\r\n"):
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip()
    return headers


def _button_reply(message: dict[str, Any]) -> str | None:
    """The id of the reply button a message answers with, or None for any other message."""
    if message.get("type") != "interactive":
        return None
    interactive = message.get("interactive") or {}
    if interactive.get("type") != "button_reply":
        return None
    return str((interactive.get("button_reply") or {}).get("id") or "")


def _reply_button(button_id: str, title: str) -> dict[str, Any]:
    return {"type": "reply", "reply": {"id": button_id, "title": title}}


def _text_payload(conversation_id: str, text: str) -> dict[str, Any]:
    return {
        "messaging_product": "whatsapp",
        "to": conversation_id,
        "type": "text",
        "text": {"body": text},
    }


def _build_send_payload(conversation_id: str, text: str, file_part: Part | None) -> dict[str, Any]:
    """Build the WhatsApp Cloud API /messages payload for text or media."""
    if file_part is not None and file_part.file is not None:
        media_kind = _FILE_TYPE_TO_WHATSAPP.get(
            file_part.file.type or FileType.DOCUMENT, "document"
        )
        media_payload: dict[str, Any] = {"link": file_part.file.file_id}
        if text and media_kind != "audio":
            media_payload["caption"] = text
        return {
            "messaging_product": "whatsapp",
            "to": conversation_id,
            "type": media_kind,
            media_kind: media_payload,
        }
    return _text_payload(conversation_id, text)
