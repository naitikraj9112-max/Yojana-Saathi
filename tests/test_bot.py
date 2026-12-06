"""Tests for Telegram bot command, voice, and text handlers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from yojana_saathi.assistant import YojanaAssistant
from yojana_saathi.bot import YojanaTelegramBot, _infer_codec, _split_telegram_text
from yojana_saathi.config import Settings
from yojana_saathi.db import YojanaDatabase
from yojana_saathi.models import CitizenProfile, ProfileExtractionResult
from yojana_saathi.sarvam_client import TranscriptionResult, heuristic_extract_profile


class _BotTestBackend:
    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "voice.ogg",
        codec: str = "ogg",
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(
            transcript="Main kisan hoon, mere paas 2 acre zameen hai.",
            language_code="hi-IN",
        )

    async def extract_profile(
        self,
        user_text: str,
        current_profile: CitizenProfile,
        history: list[dict[str, str]],
        detected_language: str | None = None,
    ) -> ProfileExtractionResult:
        return heuristic_extract_profile(user_text)

    async def generate_reply(
        self,
        user_text: str,
        language_code: str,
        profile: CitizenProfile,
        rag_context: str,
        follow_up_questions: list[str],
        history: list[dict[str, str]],
    ) -> tuple[str, str]:
        return ("PM-KISAN match.", "Aapke liye PM-KISAN yojana hai.")

    async def synthesize_speech(self, text: str, *, language_code: str) -> bytes:
        return b"OggS-fake-opus-audio"


SCHEMES_FILE = Path(__file__).resolve().parents[1] / "data" / "schemes.json"


def _make_update(chat_id: int = 999, text: str | None = None, has_voice: bool = False) -> SimpleNamespace:
    msg = SimpleNamespace(
        text=text,
        voice=SimpleNamespace(file_id="file-123", mime_type="audio/ogg") if has_voice else None,
        audio=None,
        reply_text=AsyncMock(),
        reply_voice=AsyncMock(),
    )
    return SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        message=msg,
    )


def _make_context(voice_payload: bytes = b"ogg-bytes") -> SimpleNamespace:
    async def _download(buf):
        buf.write(voice_payload)

    tg_file = SimpleNamespace(download_to_memory=AsyncMock(side_effect=_download))
    bot = SimpleNamespace(
        send_chat_action=AsyncMock(),
        get_file=AsyncMock(return_value=tg_file),
    )
    return SimpleNamespace(bot=bot)


@pytest.mark.asyncio
async def test_telegram_commands_and_voice_flow(tmp_path: Path) -> None:
    settings = Settings(
        sarvam_api_key="test",
        telegram_bot_token="test",
        sarvam_stt_model="saaras:v4",
        sarvam_stt_mode="codemix",
        sarvam_tts_model="bulbul:v4-flash",
        sarvam_extractor_model="sarvam-105b",
        sarvam_chat_model="sarvam-105b-conversations",
        db_path=tmp_path / "bot.db",
        schemes_path=SCHEMES_FILE,
        enable_tts=True,
    )
    db = YojanaDatabase(settings.db_path)
    db.seed_schemes_from_file(SCHEMES_FILE)
    assistant = YojanaAssistant(settings=settings, db=db, backend=_BotTestBackend())
    bot_handlers = YojanaTelegramBot(assistant=assistant, db=db)

    try:
        ctx = _make_context()

        # /start
        start_upd = _make_update()
        await bot_handlers.start_cmd(start_upd, ctx)  # type: ignore[arg-type]
        assert "Yojana Saathi" in start_upd.message.reply_text.call_args.args[0]

        # Voice message
        voice_upd = _make_update(has_voice=True)
        await bot_handlers.handle_voice(voice_upd, ctx)  # type: ignore[arg-type]
        assert voice_upd.message.reply_text.await_count == 2  # transcript + answer
        assert voice_upd.message.reply_voice.await_count == 1
        sent_voice = voice_upd.message.reply_voice.call_args.kwargs["voice"]
        assert sent_voice.getvalue() == b"OggS-fake-opus-audio"

        # /profile reflects persisted farmer details
        prof_upd = _make_update()
        await bot_handlers.profile_cmd(prof_upd, ctx)  # type: ignore[arg-type]
        assert '"farmer"' in prof_upd.message.reply_text.call_args.args[0]

        # /reset clears profile
        reset_upd = _make_update()
        await bot_handlers.reset_cmd(reset_upd, ctx)  # type: ignore[arg-type]
        assert db.get_or_create_session("999").profile.populated_summary() == {}
    finally:
        db.close()


def test_bot_helpers() -> None:
    assert _infer_codec("audio/ogg", None) == ("voice.ogg", "ogg")
    assert _infer_codec("audio/mpeg", "note.mp3") == ("audio.mp3", "mp3")
    chunks = _split_telegram_text("line\n" * 1500, limit=1000)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)
