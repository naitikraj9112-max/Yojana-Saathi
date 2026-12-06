"""End-to-end orchestration for voice/text turns: STT -> Profile -> Rules -> RAG -> Reply -> TTS."""

from __future__ import annotations

import logging
import time

from .config import SUPPORTED_LANGUAGES, Settings, resolve_tts_language
from .db import YojanaDatabase
from .eligibility import suggest_next_questions
from .models import AssistantResponse, CitizenProfile, EligibilityEvaluation
from .rag import format_rag_context, retrieve_relevant_schemes
from .sarvam_client import (
    SpeechReasoningBackend,
    heuristic_extract_profile,
    infer_language_from_script,
    sanitize_for_speech,
)


logger = logging.getLogger(__name__)


def build_offline_reply(
    language_code: str,
    profile: CitizenProfile,
    matches: list[EligibilityEvaluation],
    follow_up_questions: list[str],
) -> tuple[str, str]:
    """Deterministic fallback reply formatter for offline preview or API resilience."""
    lang = resolve_tts_language(language_code)
    is_hi = lang == "hi-IN"

    if not matches:
        msg = (
            "कृपया अपनी उम्र, राज्य और काम बताएं ताकि मैं आपके लिए सही सरकारी योजनाएं ढूंढ सकूं।"
            if is_hi
            else "Please tell me your age, state, and occupation so I can match you with government schemes."
        )
        return msg, msg

    lines: list[str] = []
    spoken_parts: list[str] = []

    if is_hi:
        lines.append("आपकी जानकारी के आधार पर ये प्रमुख योजनाएं मिली हैं:")
        spoken_parts.append("आपकी जानकारी के आधार पर ये प्रमुख योजनाएं मिली हैं।")
    else:
        lines.append("Based on your details, here are the closest matching government schemes:")
        spoken_parts.append("Based on your details, here are your matching government schemes.")

    top_matches = matches[:3]
    for idx, ev in enumerate(top_matches, start=1):
        s = ev.scheme
        status_label = (
            "Eligible / Strong match"
            if ev.tier == "eligible"
            else "Check criteria" if ev.tier == "potentially_eligible" else "Not eligible"
        )
        docs = ", ".join(s.required_documents[:4])
        first_step = s.apply_steps[0] if s.apply_steps else f"Visit {s.official_url}"
        lines.append(
            f"\n{idx}. {s.short_name} [{status_label}]\n"
            f"   Benefit: {s.benefit_summary}\n"
            f"   Documents: {docs}\n"
            f"   First step: {first_step}\n"
            f"   Official portal: {s.official_url}"
        )
        if idx <= 2:
            spoken_parts.append(
                f"{s.short_name}: {s.benefit_summary} First step: {first_step}"
            )

    if follow_up_questions:
        lines.append("\nTo check more schemes accurately:")
        for q in follow_up_questions:
            lines.append(f"- {q}")
        spoken_parts.append(follow_up_questions[0])

    display_text = "\n".join(lines).strip()
    spoken_text = sanitize_for_speech(" ".join(spoken_parts))[:1200]
    return display_text, spoken_text


class YojanaAssistant:
    """Coordinates SQLite state, Sarvam AI speech/LLM, deterministic rules, and RAG."""

    def __init__(
        self,
        settings: Settings,
        db: YojanaDatabase,
        backend: SpeechReasoningBackend | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.backend = backend

    async def handle_voice_message(
        self,
        chat_id: str,
        audio_bytes: bytes,
        *,
        filename: str = "voice.ogg",
        codec: str = "ogg",
    ) -> AssistantResponse:
        """Process a voice note end-to-end: STT -> reasoning/rules -> TTS."""
        if self.backend is None:
            raise RuntimeError("Voice transcription requires a configured SarvamBackend.")

        session = self.db.get_or_create_session(chat_id)
        lang_hint = session.language_code if session.language_code != "unknown" else None
        stt = await self.backend.transcribe_audio(
            audio_bytes,
            filename=filename,
            codec=codec,
            language_hint=lang_hint,
        )
        if not stt.transcript:
            lang = resolve_tts_language(stt.language_code or session.language_code)
            msg = (
                "मुझे आपकी आवाज़ स्पष्ट सुनाई नहीं दी। कृपया थोड़ा और साफ बोलकर दोबारा भेजें।"
                if lang == "hi-IN"
                else "I could not hear the voice note clearly. Please record again and send it."
            )
            audio = (
                await self.backend.synthesize_speech(msg, language_code=lang)
                if self.settings.enable_tts
                else None
            )
            return AssistantResponse(
                transcript="",
                language_code=lang,
                display_text=msg,
                spoken_text=msg,
                audio_bytes=audio,
                profile=session.profile,
            )

        return await self.handle_text_message(
            chat_id,
            stt.transcript,
            detected_language=stt.language_code,
            input_type="voice",
            transcript=stt.transcript,
        )

    async def handle_text_message(
        self,
        chat_id: str,
        user_text: str,
        *,
        detected_language: str | None = None,
        input_type: str = "text",
        transcript: str | None = None,
    ) -> AssistantResponse:
        """Process a text utterance (or transcribed voice utterance) through rules + RAG."""
        started = time.perf_counter()
        session = self.db.get_or_create_session(chat_id)
        history = self.db.get_recent_turns(chat_id, limit=8)

        # 1. Extract structured profile updates & intent
        if self.backend is not None:
            extraction = await self.backend.extract_profile(
                user_text=user_text,
                current_profile=session.profile,
                history=history,
                detected_language=detected_language or session.language_code,
            )
        else:
            extraction = heuristic_extract_profile(user_text)

        # Handle conversational reset requests cleanly
        if extraction.intent == "reset_profile":
            session = self.db.reset_session(chat_id, keep_language=True)
            lang = resolve_tts_language(
                detected_language or extraction.language_code or session.language_code
            )
            reset_msg = (
                "आपकी पुरानी जानकारी साफ़ कर दी गई है। कृपया बताएं आप किसके लिए योजना ढूंढ रहे हैं — आपकी उम्र, राज्य और काम क्या है?"
                if lang == "hi-IN"
                else "Your previous profile has been cleared. Tell me your age, state, and occupation to start fresh."
            )
            audio = (
                await self.backend.synthesize_speech(reset_msg, language_code=lang)
                if (self.backend is not None and self.settings.enable_tts)
                else None
            )
            return AssistantResponse(
                transcript=transcript,
                language_code=lang,
                display_text=reset_msg,
                spoken_text=reset_msg,
                audio_bytes=audio,
                profile=session.profile,
            )

        # Determine active user language (explicit /language lock takes priority)
        if session.language_locked and session.language_code in SUPPORTED_LANGUAGES:
            active_lang = session.language_code
        else:
            active_lang = detected_language or extraction.language_code
            if not active_lang or active_lang == "unknown":
                active_lang = (
                    session.language_code
                    if session.language_code != "unknown"
                    else infer_language_from_script(user_text)
                )

        updated_profile, _ = session.profile.merge_updates(
            extraction.profile_updates.populated_summary()
        )

        # 2. Deterministic rule evaluation + SQLite FTS5 RAG
        matches = retrieve_relevant_schemes(
            self.db,
            query=user_text,
            profile=updated_profile,
            target_scheme_query=extraction.target_scheme_query,
            top_k=5,
        )
        follow_ups = suggest_next_questions(updated_profile, matches, max_questions=2)
        rag_context = format_rag_context(matches)

        # 3. Generate plain-language reply (display + spoken)
        if self.backend is not None:
            display_text, spoken_text = await self.backend.generate_reply(
                user_text=user_text,
                language_code=active_lang,
                profile=updated_profile,
                rag_context=rag_context,
                follow_up_questions=follow_ups,
                history=history,
            )
        else:
            display_text, spoken_text = build_offline_reply(
                language_code=active_lang,
                profile=updated_profile,
                matches=matches,
                follow_up_questions=follow_ups,
            )

        # 4. Synthesize OGG/Opus voice reply if enabled and backend available
        audio_bytes: bytes | None = None
        if self.backend is not None and self.settings.enable_tts and spoken_text:
            try:
                audio_bytes = await self.backend.synthesize_speech(
                    spoken_text, language_code=active_lang
                )
            except Exception as exc:
                logger.warning("TTS synthesis failed, falling back to text only: %s", exc)
                audio_bytes = None

        # 5. Persist updated session, conversation history, and analytics log
        session.language_code = active_lang
        session.profile = updated_profile
        session.last_matched_ids = [m.scheme.id for m in matches]
        self.db.save_session(session)
        self.db.append_turn(chat_id, "user", user_text, detected_language=active_lang)
        self.db.append_turn(chat_id, "assistant", display_text, detected_language=active_lang)

        latency_ms = int((time.perf_counter() - started) * 1000)
        self.db.log_interaction(
            chat_id=chat_id,
            input_type=input_type,
            detected_language=active_lang,
            matched_scheme_ids=session.last_matched_ids,
            latency_ms=latency_ms,
        )

        return AssistantResponse(
            transcript=transcript,
            language_code=active_lang,
            display_text=display_text,
            spoken_text=spoken_text,
            audio_bytes=audio_bytes,
            profile=updated_profile,
            matched_schemes=matches,
            follow_up_questions=follow_ups,
        )
