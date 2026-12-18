"""Voice notes in the chat channels: transcribed into text the agent reads.

Also pins the attachments themselves, which were built with a field `File` no
longer has (`uri`, renamed `file_id`) and so never reached the agent at all.
"""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import httpx
import pytest
import respx
from pydantic import Field

from domyn.agents.audio import Transcriber, Transcript, TranscriptionError
from domyn.agents.channels import _voice
from domyn.agents.channels._voice import transcribe_voice
from domyn.agents.core import BaseEvent, ExecutionEventType, File, FileType, Part

AUDIO_URL = "https://files.test/voice/file_7.oga"


class FakeTranscriber(Transcriber):
    type: ClassVar[str] = "fake-voice-test"
    text: str = "Domani alle dieci."
    fail: bool = False
    calls: list[tuple[bytes, str | None]] = Field(default_factory=list)

    async def transcribe(self, audio, *, filename=None):  # type: ignore[no-untyped-def]
        self.calls.append((audio, filename))
        if self.fail:
            raise TranscriptionError("engine broke")
        return Transcript(text=self.text, language="it", duration=1.5)


def audio_part(url: str = AUDIO_URL) -> Part:
    return Part(file=File(file_id=url, type=FileType.AUDIO))


class TestTranscribeVoice:
    @pytest.mark.asyncio
    @respx.mock
    async def test_the_transcription_follows_the_audio_which_stays(self):
        respx.get(AUDIO_URL).mock(return_value=httpx.Response(200, content=b"OggS-audio"))
        transcriber = FakeTranscriber()
        parts = await transcribe_voice([audio_part(), Part(text="caption")], transcriber)

        assert parts[0].file is not None and parts[0].file.file_id == AUDIO_URL
        assert parts[1].text == "[Voice message, transcribed] Domani alle dieci."
        assert parts[1].metadata == {
            "transcribed_from": "audio",
            "language": "it",
            "duration": 1.5,
        }
        assert parts[2].text == "caption"
        assert transcriber.calls == [(b"OggS-audio", "file_7.oga")]

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_channel_headers_are_sent_with_the_download(self):
        route = respx.get(AUDIO_URL).mock(return_value=httpx.Response(200, content=b"x"))
        await transcribe_voice([audio_part()], FakeTranscriber(), {"Authorization": "Bearer tok"})
        assert route.calls.last.request.headers["authorization"] == "Bearer tok"

    @pytest.mark.asyncio
    async def test_without_a_transcriber_the_agent_is_told_why(self):
        parts = await transcribe_voice([audio_part()], None)
        assert parts[1].text == _voice.NO_TRANSCRIBER
        assert "write instead" in parts[1].text

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_transcription_is_said_not_swallowed(self):
        respx.get(AUDIO_URL).mock(return_value=httpx.Response(200, content=b"x"))
        parts = await transcribe_voice([audio_part()], FakeTranscriber(fail=True))
        assert parts[1].text == _voice.FAILED

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_download_is_said_too(self):
        respx.get(AUDIO_URL).mock(return_value=httpx.Response(403))
        parts = await transcribe_voice([audio_part()], FakeTranscriber())
        assert parts[1].text == _voice.FAILED

    @pytest.mark.asyncio
    @respx.mock
    async def test_silence_is_named(self):
        respx.get(AUDIO_URL).mock(return_value=httpx.Response(200, content=b"x"))
        parts = await transcribe_voice([audio_part()], FakeTranscriber(text=""))
        assert parts[1].text == _voice.SILENT

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_oversized_file_is_not_downloaded_whole(self, monkeypatch):
        monkeypatch.setattr(_voice, "MAX_AUDIO_BYTES", 10)
        respx.get(AUDIO_URL).mock(return_value=httpx.Response(200, content=b"x" * 50))
        transcriber = FakeTranscriber()
        parts = await transcribe_voice([audio_part()], transcriber)
        assert parts[1].text == _voice.FAILED and transcriber.calls == []

    @pytest.mark.asyncio
    async def test_other_parts_pass_through(self):
        image = Part(file=File(file_id="https://files.test/a.png", type=FileType.IMAGE))
        parts = await transcribe_voice([Part(text="hi"), image], None)
        assert parts == [Part(text="hi"), image]

    def test_a_url_without_extension_gets_one(self):
        assert _voice._filename("https://lookaside.fbsbx.com/whatsapp?mid=1") == "voice.ogg"
        assert _voice._filename("https://x/y/clip.m4a?t=1") == "clip.m4a"

    def test_a_configuration_is_built_into_a_transcriber(self):
        built = _voice.as_transcriber({"type": "fake-voice-test", "text": "x"})
        assert isinstance(built, FakeTranscriber) and built.text == "x"
        assert _voice.as_transcriber(None) is None


TOKEN = "123456:SECRET-bot-token"
TG_FILE_URL = f"https://api.telegram.test/file/bot{TOKEN}/voice/file_7.oga"


def tg_message(**media: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "chat_id": 42, "caption": None, "text": None, "photo": None,
        "voice": None, "audio": None, "document": None,
    }  # fmt: skip
    fields.update(media)
    return SimpleNamespace(**fields)


async def receive_one(
    channel: Any, message: SimpleNamespace, served_later: bool = True
) -> list[tuple[str, BaseEvent]]:
    """What ``receive()`` yields for one incoming message, with a fake bot whose
    ``getFile`` answers as python-telegram-bot does: the token in the URL. With
    ``served_later`` off, the file is served when the message arrives and no longer
    when it is downloaded."""

    class FakeBot:
        def __init__(self, token: str) -> None:
            self.calls = 0
            self.resolutions = 0

        async def get_updates(self, **kwargs: Any) -> list[Any]:
            self.calls += 1
            if self.calls > 1:
                await channel.close()
                return []
            return [SimpleNamespace(update_id=1, message=message)]

        async def get_file(self, file_id: str) -> Any:
            self.resolutions += 1
            served = served_later or self.resolutions == 1
            return SimpleNamespace(file_path=TG_FILE_URL if served else None)

    with patch("telegram.Bot", FakeBot):
        return [(conv, message.payload) async for conv, message in channel.receive()]


class TestTelegram:
    @pytest.mark.asyncio
    async def test_a_voice_note_becomes_a_file_part_with_telegrams_id(self):
        from domyn.agents.channels.telegram import _message_to_parts

        async def get_file(file_id: str) -> Any:
            return SimpleNamespace(file_path=TG_FILE_URL)

        bot = SimpleNamespace(get_file=get_file)
        message = tg_message(voice=SimpleNamespace(file_id="v1"))
        parts = await _message_to_parts(bot, message)  # type: ignore[arg-type]
        assert parts == [Part(file=File(file_id="v1", type=FileType.AUDIO))]

    @pytest.mark.asyncio
    async def test_a_file_telegram_will_not_serve_is_skipped(self):
        from domyn.agents.channels.telegram import _message_to_parts

        async def get_file(file_id: str) -> Any:
            return SimpleNamespace(file_path=None)

        message = tg_message(caption="hello", voice=SimpleNamespace(file_id="v1"))
        parts = await _message_to_parts(SimpleNamespace(get_file=get_file), message)  # type: ignore[arg-type]
        assert parts == [Part(text="hello")]

    @pytest.mark.asyncio
    @respx.mock
    async def test_receive_yields_the_transcription_and_no_token(self):
        from domyn.agents.channels import TelegramChannel

        respx.get(TG_FILE_URL).mock(return_value=httpx.Response(200, content=b"OggS"))
        transcriber = FakeTranscriber()
        channel = TelegramChannel(token=TOKEN, transcriber=transcriber)

        received = await receive_one(channel, tg_message(voice=SimpleNamespace(file_id="v1")))

        assert len(received) == 1
        conversation_id, event = received[0]
        assert conversation_id == "42"
        assert event.content[0].file == File(file_id="v1", type=FileType.AUDIO)
        assert event.content[1].text == "[Voice message, transcribed] Domani alle dieci."
        assert transcriber.calls == [(b"OggS", "file_7.oga")]
        assert TOKEN not in event.model_dump_json()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("media", "file_type"),
        [
            ({"photo": [SimpleNamespace(file_id="small"), SimpleNamespace(file_id="p1")]}, FileType.IMAGE),
            ({"document": SimpleNamespace(file_id="p1")}, FileType.DOCUMENT),
            ({"audio": SimpleNamespace(file_id="p1")}, FileType.AUDIO),
        ],
    )  # fmt: skip
    async def test_no_attachment_puts_the_token_in_the_event(self, media, file_type):
        from domyn.agents.channels import TelegramChannel

        channel = TelegramChannel(token=TOKEN)

        received = await receive_one(channel, tg_message(caption="look", **media))

        event = received[0][1]
        assert event.content[0].file == File(file_id="p1", type=file_type)
        assert TOKEN not in event.model_dump_json()

    @pytest.mark.asyncio
    async def test_a_url_telegram_no_longer_gives_is_a_failed_transcription(self):
        from domyn.agents.channels import TelegramChannel

        channel = TelegramChannel(token=TOKEN, transcriber=FakeTranscriber())

        received = await receive_one(
            channel, tg_message(voice=SimpleNamespace(file_id="v1")), served_later=False
        )

        assert received[0][1].content[1].text == _voice.FAILED

    @pytest.mark.asyncio
    async def test_a_failed_get_file_at_download_is_a_failed_transcription(self):
        from domyn.agents.channels.telegram import _file_url

        async def get_file(file_id: str) -> Any:
            raise httpx.ConnectError("unreachable")

        bot = SimpleNamespace(get_file=get_file)
        parts = [Part(file=File(file_id="v1", type=FileType.AUDIO))]

        result = await transcribe_voice(
            parts, FakeTranscriber(), resolve_url=lambda fid: _file_url(bot, fid)
        )

        assert result[1].text == _voice.FAILED

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_download_logs_no_token(self, caplog: pytest.LogCaptureFixture):
        from domyn.agents.channels import TelegramChannel
        from domyn.agents.channels.telegram import _file_url

        # The channel hides its token from httpx's request log.
        TelegramChannel(token=TOKEN)
        respx.get(TG_FILE_URL).mock(return_value=httpx.Response(404))

        async def get_file(file_id: str) -> Any:
            return SimpleNamespace(file_path=TG_FILE_URL)

        bot = SimpleNamespace(get_file=get_file)
        parts = [Part(file=File(file_id="v1", type=FileType.AUDIO))]

        with caplog.at_level(logging.DEBUG):
            result = await transcribe_voice(
                parts, FakeTranscriber(), resolve_url=lambda fid: _file_url(bot, fid)
            )

        assert result[1].text == _voice.FAILED
        assert "answered 404" in caplog.text
        assert TOKEN not in caplog.text


class TestWhatsApp:
    @pytest.mark.asyncio
    @respx.mock
    async def test_a_voice_note_is_resolved_downloaded_with_the_token_and_transcribed(self):
        from domyn.agents.channels.whatsapp import _GRAPH_API, WhatsAppChannel

        media_url = "https://lookaside.fbsbx.test/whatsapp_business/attachments/?mid=9"
        respx.get(f"{_GRAPH_API}/media-9").mock(
            return_value=httpx.Response(200, json={"url": media_url})
        )
        download = respx.get(media_url).mock(return_value=httpx.Response(200, content=b"OggS"))
        transcriber = FakeTranscriber()
        channel = WhatsAppChannel(
            token="wa-tok",
            phone_number_id="p",
            verify_token="v",
            app_secret="s",
            transcriber=transcriber,
        )

        parts = await channel._message_to_parts({"type": "audio", "audio": {"id": "media-9"}})

        assert parts[0] == Part(file=File(file_id=media_url, type=FileType.AUDIO))
        assert parts[1].text == "[Voice message, transcribed] Domani alle dieci."
        assert download.calls.last.request.headers["authorization"] == "Bearer wa-tok"
        assert transcriber.calls == [(b"OggS", "voice.ogg")]

    @pytest.mark.asyncio
    async def test_text_is_untouched(self):
        from domyn.agents.channels import WhatsAppChannel

        channel = WhatsAppChannel(token="t", phone_number_id="p", verify_token="v", app_secret="s")
        parts = await channel._message_to_parts({"type": "text", "text": {"body": "ciao"}})
        assert parts == [Part(text="ciao")]


class TestSlack:
    def test_an_audio_clip_becomes_a_file_part(self):
        from domyn.agents.channels.slack import _message_to_parts

        event = {
            "files": [
                {"mimetype": "audio/webm", "url_private": "https://files.slack.test/clip.webm"}
            ]
        }
        parts = _message_to_parts(event, "")
        assert parts == [
            Part(file=File(file_id="https://files.slack.test/clip.webm", type=FileType.AUDIO))
        ]

    def test_the_transcriber_is_kept(self):
        from domyn.agents.channels import SlackChannel

        transcriber = FakeTranscriber()
        channel = SlackChannel(bot_token="b", app_token="a", transcriber=transcriber)
        assert channel.transcriber is transcriber


def test_an_outgoing_file_is_read_from_file_id() -> None:
    """The send side read `File.uri` too: an agent's file reply raised."""
    from domyn.agents.channels.telegram import _send_file

    sent: dict[str, Any] = {}

    async def send_audio(**kwargs: Any) -> None:
        sent.update(kwargs)

    bot = SimpleNamespace(send_audio=send_audio)
    asyncio.run(
        _send_file(bot, 1, File(file_id="https://x/a.mp3", type=FileType.AUDIO), caption=None)  # type: ignore[arg-type]
    )
    assert sent["audio"] == "https://x/a.mp3"


def test_events_still_carry_the_parts() -> None:
    event = BaseEvent(
        event_type=ExecutionEventType.AGENT_START, author="user", content=[audio_part()]
    )
    assert event.content[0].file is not None
