"""Tests for YojanaAssistant orchestration, heuristic extraction, and TTS utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from yojana_saathi.assistant import YojanaAssistant
from yojana_saathi.config import Settings, resolve_tts_language, resolve_tts_speaker
from yojana_saathi.db import YojanaDatabase
from yojana_saathi.models import CitizenProfile, ProfileExtractionResult
from yojana_saathi.sarvam_client import (
    TranscriptionResult,
    _extract_partial_json_fields,
    heuristic_extract_profile,
    sanitize_for_speech,
    split_text_for_tts,
)


SCHEMES_FILE = Path(__file__).resolve().parents[1] / "data" / "schemes.json"


class FakeSarvamBackend:
    """Deterministic async test double replacing live Sarvam AI HTTP calls."""

    def __init__(self) -> None:
        self.tts_calls: list[tuple[str, str]] = []

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "voice.ogg",
        codec: str = "ogg",
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(
            transcript="Main kisan hoon, mere paas 2 acre zameen hai. Mujhe kya milega?",
            language_code="hi-IN",
            language_probability=0.98,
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
        return (
            "PM-KISAN aur PMFBY aapke liye upyukt hain. Documents: Aadhaar, Khatauni, Bank Passbook.",
            "Aapke liye PM-KISAN aur fasal bima yojana uplabdh hain.",
        )

    async def synthesize_speech(self, text: str, *, language_code: str) -> bytes:
        self.tts_calls.append((text, language_code))
        return b"OggS-fake-opus-audio"


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="test-key",
        telegram_bot_token="test-token",
        sarvam_stt_model="saaras:v4",
        sarvam_stt_mode="codemix",
        sarvam_tts_model="bulbul:v4-flash",
        sarvam_extractor_model="sarvam-105b",
        sarvam_chat_model="sarvam-105b-conversations",
        db_path=tmp_path / "assistant.db",
        schemes_path=SCHEMES_FILE,
        enable_tts=True,
    )


def test_heuristic_extractor_parses_multilingual_cues() -> None:
    res = heuristic_extract_profile(
        "Main kisan hoon, age 45 years, UP se hoon, mere paas 2.5 acre zameen hai"
    )
    assert res.profile_updates.occupation == "farmer"
    assert res.profile_updates.age == 45
    assert res.profile_updates.state == "Uttar Pradesh"
    assert res.profile_updates.land_acres == 2.5
    assert res.profile_updates.owns_cultivable_land is True


def test_tts_helpers_and_language_fallbacks() -> None:
    assert resolve_tts_language("as-IN") == "bn-IN"
    assert resolve_tts_language("ur-IN") == "hi-IN"
    assert resolve_tts_speaker("ta-IN") == "gokul_ta_narration"
    assert sanitize_for_speech("**Hello** check https://pmkisan.gov.in now!") == "Hello check now!"

    long_text = ". ".join(["This is sentence number " + str(i) for i in range(120)]) + "."
    chunks = split_text_for_tts(long_text, max_chars=400)
    assert len(chunks) > 1
    assert all(len(c) <= 400 for c in chunks)

    truncated_json = '{"display_text": "PM-KISAN match.\\nCheck pmkisan.gov.in", "spoken_text": "Namaste'
    disp, spk = _extract_partial_json_fields(truncated_json)
    assert "PM-KISAN match." in disp
    assert spk == ""


@pytest.mark.asyncio
async def test_voice_message_end_to_end_pipeline(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    db = YojanaDatabase(settings.db_path)
    db.seed_schemes_from_file(SCHEMES_FILE)
    backend = FakeSarvamBackend()
    assistant = YojanaAssistant(settings=settings, db=db, backend=backend)

    try:
        resp = await assistant.handle_voice_message("user-1", b"fake-ogg-bytes")
        assert resp.language_code == "hi-IN"
        assert resp.transcript is not None and "kisan" in resp.transcript
        assert resp.profile.occupation == "farmer"
        assert resp.profile.land_acres == 2.0
        assert any(m.scheme.id == "pm_kisan" for m in resp.matched_schemes)
        assert resp.audio_bytes == b"OggS-fake-opus-audio"
        assert len(backend.tts_calls) == 1

        # Second turn: reset profile conversationally
        reset_resp = await assistant.handle_text_message("user-1", "Please reset and start over")
        assert reset_resp.profile.populated_summary() == {}
    finally:
        db.close()


@pytest.mark.asyncio
async def test_offline_text_mode_works_without_backend(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    db = YojanaDatabase(settings.db_path)
    db.seed_schemes_from_file(SCHEMES_FILE)
    assistant = YojanaAssistant(settings=settings, db=db, backend=None)

    try:
        resp = await assistant.handle_text_message(
            "offline-1",
            "I am a 22 year old student with family income 1.5 lakh per year",
        )
        assert resp.language_code == "en-IN"
        assert resp.audio_bytes is None
        assert any(m.scheme.id == "nsp_post_matric" for m in resp.matched_schemes)
        assert "scholarships.gov.in" in resp.display_text
    finally:
        db.close()
