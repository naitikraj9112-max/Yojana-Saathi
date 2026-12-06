"""Async Sarvam AI client wrappers for Saaras STT, Bulbul TTS, and Sarvam-105B chat."""

from __future__ import annotations

import base64
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sarvamai import AsyncSarvamAI
from sarvamai.errors import BadRequestError

from .config import (
    SCHEME_KEYTERMS,
    SUPPORTED_LANGUAGES,
    Settings,
    resolve_tts_language,
    resolve_tts_speaker,
)
from .models import (
    STATE_ALIASES,
    CitizenProfile,
    ProfileExtractionResult,
    UserIntent,
    normalize_state_name,
)


@dataclass(frozen=True)
class TranscriptionResult:
    """Result from speech-to-text transcription."""

    transcript: str
    language_code: str
    language_probability: float | None = None


class SpeechReasoningBackend(Protocol):
    """Protocol implemented by SarvamBackend and test doubles."""

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "voice.ogg",
        codec: str = "ogg",
        language_hint: str | None = None,
    ) -> TranscriptionResult: ...

    async def extract_profile(
        self,
        user_text: str,
        current_profile: CitizenProfile,
        history: list[dict[str, str]],
        detected_language: str | None = None,
    ) -> ProfileExtractionResult: ...

    async def generate_reply(
        self,
        user_text: str,
        language_code: str,
        profile: CitizenProfile,
        rag_context: str,
        follow_up_questions: list[str],
        history: list[dict[str, str]],
    ) -> tuple[str, str]: ...

    async def synthesize_speech(
        self,
        text: str,
        *,
        language_code: str,
    ) -> bytes: ...


def infer_language_from_script(text: str) -> str:
    """Infer BCP-47 Indian language code from Unicode script characters when available."""
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:  # Devanagari (Hindi/Marathi)
            return "hi-IN"
        if 0x0B80 <= code <= 0x0BFF:  # Tamil
            return "ta-IN"
        if 0x0980 <= code <= 0x09FF:  # Bengali
            return "bn-IN"
        if 0x0C00 <= code <= 0x0C7F:  # Telugu
            return "te-IN"
        if 0x0A80 <= code <= 0x0AFF:  # Gujarati
            return "gu-IN"
        if 0x0C80 <= code <= 0x0CFF:  # Kannada
            return "kn-IN"
        if 0x0D00 <= code <= 0x0D7F:  # Malayalam
            return "ml-IN"
        if 0x0B00 <= code <= 0x0B7F:  # Odia
            return "od-IN"
        if 0x0A00 <= code <= 0x0A7F:  # Gurmukhi (Punjabi)
            return "pa-IN"

    # Common Hinglish cues in Latin script
    lowered = f" {text.lower()} "
    hinglish_markers = (
        " hoon ",
        " mere ",
        " mujhe ",
        " kya ",
        " kisan ",
        " zameen ",
        " paas ",
        " yojana ",
        " milega ",
        " chahiye ",
        " mera ",
        " meri ",
        " umar ",
        " saal ",
        " rupaye ",
        " gaon ",
    )
    if sum(1 for m in hinglish_markers if m in lowered) >= 2:
        return "hi-IN"
    return "en-IN"


def heuristic_extract_profile(user_text: str) -> ProfileExtractionResult:
    """Fast regex/keyword extractor used offline and as a safety net alongside LLM extraction."""
    lower = user_text.lower()
    updates: dict[str, Any] = {}

    intent: UserIntent = "discover_schemes"
    if any(w in lower for w in ("reset", "start over", "new profile", "naya shuru")):
        intent = "reset_profile"
    elif any(w in lower for w in ("document", "kagaz", "kaagaz", "documents", "checklist")):
        intent = "ask_documents"
    elif any(w in lower for w in ("apply", "kaise bhare", "form", "registration", "process")):
        intent = "ask_apply_steps"
    elif lower.strip() in {"hi", "hello", "namaste", "vanakkam", "nomoshkar", "/start"}:
        intent = "greeting"

    # Age extraction
    age_patterns = [
        r"(?:age|umar|umra|aged?)\s*(?:is|hai|:)?\s*(\d{1,3})",
        r"(\d{1,3})\s*(?:years?\s*old|yrs?\b|saal|साल|वर्ष)",
        r"i\s*am\s*(\d{1,3})\b",
    ]
    for pat in age_patterns:
        match = re.search(pat, lower)
        if match:
            age_val = int(match.group(1))
            if 1 <= age_val <= 115:
                updates["age"] = age_val
                break

    # Land acreage extraction
    land_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:acre|acres|एकड़|hectare|hectares|bigha)",
        lower,
    )
    if land_match:
        updates["land_acres"] = float(land_match.group(1))
        updates["owns_cultivable_land"] = True

    # Income extraction (monthly / annual)
    lakh_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|लाख)", lower)
    if lakh_match:
        val = int(float(lakh_match.group(1)) * 100_000)
        updates["annual_income_inr"] = val
    else:
        inc_match = re.search(
            r"(?:income|salary|kamai|kamaai|aamdani|earn)\s*(?:is|hai|of|:)?\s*(?:rs\.?|₹)?\s*(\d{4,7})",
            lower,
        )
        if inc_match:
            val = int(inc_match.group(1))
            if any(w in lower for w in ("month", "monthly", "mahina", "mahine", "per month")):
                updates["monthly_income_inr"] = val
            else:
                updates["annual_income_inr"] = val

    # Occupation keywords
    occ_map: list[tuple[tuple[str, ...], str]] = [
        (("kisan", "farmer", "farming", "kheti", "किसान", "விவசாயி", "কৃষক"), "farmer"),
        (("student", "studying", "college", "school", "padhai", "छात्र", "மாணவர்", "ছাত্র"), "student"),
        (("street vendor", "hawker", "thela", "patri", "rehri", "ठेला"), "street_vendor"),
        (("carpenter", "tailor", "darzi", "potter", "blacksmith", "mason", "artisan", "craft", "badhai", "kumhar"), "artisan"),
        (("driver", "auto", "rickshaw", "cab", "taxi"), "driver"),
        (("construction", "beldar", "rajmistri"), "construction_worker"),
        (("domestic", "maid", "househelp"), "domestic_worker"),
        (("mazdoor", "labour", "labor", "daily wage", "unorganized", "unorganised", "gig", "delivery", "मजदूर", "श्रमिक"), "unorganized_worker"),
        (("shop", "dukan", "business", "vyapar", "दुकान"), "small_business"),
    ]
    for keywords, occ in occ_map:
        if any(k in lower for k in keywords):
            updates["occupation"] = occ
            break

    # Gender & marital / special conditions
    if any(w in lower for w in ("female", "woman", "mahila", "aurat", "ladki", "pregnant", "widow", "vidhwa", "महिला", "विधवा")):
        updates["gender"] = "female"
    elif any(w in lower for w in ("male", "man", "purush", "aadmi", "पुरुष")):
        updates["gender"] = "male"

    if any(w in lower for w in ("widow", "vidhwa", "विधवा")):
        updates["marital_status"] = "widow"
        updates["gender"] = "female"
    elif any(w in lower for w in ("married", "shadi", "shaadi", "विवाहित")):
        updates["marital_status"] = "married"

    if any(w in lower for w in ("pregnant", "garbhvati", "lactating", "maternity", "गर्भवती")):
        updates["pregnant_or_lactating"] = True
        updates["gender"] = "female"

    if any(w in lower for w in ("bpl", "below poverty", "antyodaya", "बीपीएल")):
        updates["bpl_card"] = True

    if any(w in lower for w in ("rural", "village", "gaon", "gram", "गाँव", "गांव")):
        updates["residence_type"] = "rural"
    elif any(w in lower for w in ("urban", "city", "town", "shahar", "नगर", "शहर")):
        updates["residence_type"] = "urban"

    if any(w in lower for w in ("girl child", "daughter", "beti", "बेटी")) and any(
        w in lower for w in ("year", "saal", "under 10", "young", "baby", "child", "chhoti")
    ):
        updates["has_girl_child_under_10"] = True

    if any(w in lower for w in ("disabled", "disability", "divyang", "viklang", "udid", "दिव्यांग")):
        updates["severe_disability_80_plus"] = True

    if any(w in lower for w in ("kacha", "kachcha", "no house", "no pucca house", "homeless", "ghar nahi")):
        updates["owns_pucca_house"] = False

    # Social category
    for cat_kw, cat_val in (
        (("sc ", "scheduled caste", "dalit"), "sc"),
        (("st ", "scheduled tribe", "adivasi"), "st"),
        (("obc", "other backward"), "obc"),
        (("minority", "muslim", "christian", "sikh", "jain"), "minority"),
        (("ews",), "ews"),
    ):
        if any(k in f" {lower} " for k in cat_kw):
            updates["social_category"] = cat_val
            break

    # State detection from known aliases
    for alias, canonical in sorted(STATE_ALIASES.items(), key=lambda x: -len(x[0])):
        if len(alias) <= 2:
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                updates["state"] = canonical
                break
        elif alias in lower:
            updates["state"] = canonical
            break

    return ProfileExtractionResult(
        intent=intent,
        language_code=infer_language_from_script(user_text),
        profile_updates=CitizenProfile.model_validate(updates),
    )


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def split_text_for_tts(text: str, max_chars: int = 2300) -> list[str]:
    """Split text on sentence boundaries so each TTS request stays within Bulbul's 2,500-char limit."""
    clean = " ".join(text.split())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    sentences = re.split(r"(?<=[.!?।])\s+", clean)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(sent) > max_chars:
            # Hard split unusually long sentence on spaces
            words = sent.split(" ")
            for word in words:
                candidate = f"{current} {word}".strip() if current else word
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = word[:max_chars]
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def sanitize_for_speech(text: str) -> str:
    """Clean markdown, URLs, and symbols so TTS sounds natural."""
    cleaned = re.sub(r"https?://\S+", "", text)
    cleaned = re.sub(r"[*_`#>\[\]]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _extract_partial_json_fields(raw: str) -> tuple[str, str]:
    """Recover display_text/spoken_text if an LLM JSON response hit max_tokens mid-string."""
    def _unquote(s: str) -> str:
        return (
            s.replace("\\n", "\n")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
            .strip()
        )

    disp_match = re.search(
        r'"display_text"\s*:\s*"((?:\\.|[^"\\])*)"',
        raw,
        flags=re.DOTALL,
    )
    if not disp_match:
        disp_match = re.search(
            r'"display_text"\s*:\s*"((?:\\.|[^"\\])*)',
            raw,
            flags=re.DOTALL,
        )
    spoken_match = re.search(
        r'"spoken_text"\s*:\s*"((?:\\.|[^"\\])*)"',
        raw,
        flags=re.DOTALL,
    )
    display = _unquote(disp_match.group(1)) if disp_match else ""
    spoken = _unquote(spoken_match.group(1)) if spoken_match else ""
    return display, spoken


class SarvamBackend:
    """Production async backend powered by Sarvam AI (Saaras v4, Sarvam-105B, Bulbul v4-flash)."""

    def __init__(self, settings: Settings) -> None:
        if not settings.sarvam_api_key:
            raise ValueError(
                "SARVAM_API_KEY is missing. Set it in your .env file or environment."
            )
        self.settings = settings
        self.client = AsyncSarvamAI(api_subscription_key=settings.sarvam_api_key)

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "voice.ogg",
        codec: str = "ogg",
        language_hint: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe citizen voice note using Sarvam Saaras STT."""
        mime_map = {
            "ogg": "audio/ogg",
            "opus": "audio/ogg",
            "wav": "audio/wav",
            "mp3": "audio/mpeg",
            "m4a": "audio/mp4",
        }
        mime_type = mime_map.get(codec, "audio/ogg")
        kwargs: dict[str, Any] = {
            "file": (filename, audio_bytes, mime_type),
            "model": self.settings.sarvam_stt_model,
            "mode": self.settings.sarvam_stt_mode,
            "language_code": language_hint or "unknown",
            "input_audio_codec": codec,
        }
        if self.settings.sarvam_stt_model == "saaras:v4":
            kwargs["keyterms"] = SCHEME_KEYTERMS

        try:
            resp = await self.client.speech_to_text.transcribe(**kwargs)
            detected = resp.language_code or language_hint or infer_language_from_script(resp.transcript)
            if detected == "unknown":
                detected = infer_language_from_script(resp.transcript)
            return TranscriptionResult(
                transcript=resp.transcript.strip(),
                language_code=detected,
                language_probability=resp.language_probability,
            )
        except BadRequestError as exc:
            if "30 seconds" not in str(exc) and "batch" not in str(exc).lower():
                raise
            return await self._transcribe_via_batch(
                audio_bytes,
                filename=filename,
                codec=codec,
                language_hint=language_hint,
            )

    async def _transcribe_via_batch(
        self,
        audio_bytes: bytes,
        *,
        filename: str,
        codec: str,
        language_hint: str | None,
    ) -> TranscriptionResult:
        """Fallback to Sarvam Batch STT API for voice notes exceeding the 30-second REST limit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            audio_path = tmp_path / filename
            audio_path.write_bytes(audio_bytes)
            out_dir = tmp_path / "out"

            job_kwargs: dict[str, Any] = {
                "model": self.settings.sarvam_stt_model,
                "mode": self.settings.sarvam_stt_mode,
                "language_code": language_hint or "unknown",
                "input_audio_codec": codec,
            }
            if self.settings.sarvam_stt_model == "saaras:v4":
                job_kwargs["keyterms"] = SCHEME_KEYTERMS

            job = await self.client.speech_to_text_job.create_job(**job_kwargs)
            await job.upload_files([str(audio_path)])
            await job.start()
            status = await job.wait_until_complete(poll_interval=2, timeout=120)
            if status.job_state.lower() == "failed":
                raise RuntimeError(f"Batch STT job {job.job_id} failed")
            await job.download_outputs(str(out_dir))

            result_file = out_dir / f"{filename}.json"
            payload = json.loads(result_file.read_text(encoding="utf-8"))
            transcript = str(payload.get("transcript", "")).strip()
            detected = payload.get("language_code") or language_hint or infer_language_from_script(transcript)
            if detected == "unknown":
                detected = infer_language_from_script(transcript)
            return TranscriptionResult(
                transcript=transcript,
                language_code=detected,
                language_probability=payload.get("language_probability"),
            )

    async def extract_profile(
        self,
        user_text: str,
        current_profile: CitizenProfile,
        history: list[dict[str, str]],
        detected_language: str | None = None,
    ) -> ProfileExtractionResult:
        """Extract structured citizen profile deltas and intent using Sarvam-105B."""
        heuristic = heuristic_extract_profile(user_text)
        system_prompt = (
            "You extract structured Indian citizen profile details for government scheme matching.\n"
            "Return ONLY a valid JSON object matching this schema:\n"
            "{\n"
            '  "intent": "discover_schemes" | "ask_scheme_details" | "ask_documents" | "ask_apply_steps" | "reset_profile" | "greeting",\n'
            '  "language_code": BCP-47 code like "hi-IN", "en-IN", "ta-IN", "bn-IN", etc.,\n'
            '  "target_scheme_query": string or null (specific scheme mentioned by user),\n'
            '  "profile_updates": {\n'
            '    "age": integer or null,\n'
            '    "gender": "male" | "female" | "other" | null,\n'
            '    "state": canonical Indian state/UT name or null,\n'
            '    "residence_type": "rural" | "urban" | null,\n'
            '    "occupation": "farmer"|"student"|"unorganized_worker"|"artisan"|"street_vendor"|"daily_wage"|"domestic_worker"|"driver"|"construction_worker"|"small_business"|"salaried"|"unemployed"|"homemaker"|"retired"|null,\n'
            '    "social_category": "general"|"obc"|"sc"|"st"|"minority"|"ews"|null,\n'
            '    "annual_income_inr": integer or null,\n'
            '    "monthly_income_inr": integer or null,\n'
            '    "bpl_card": boolean or null,\n'
            '    "owns_cultivable_land": boolean or null,\n'
            '    "land_acres": number or null,\n'
            '    "owns_pucca_house": boolean or null,\n'
            '    "is_income_tax_payer": boolean or null,\n'
            '    "is_govt_employee": boolean or null,\n'
            '    "is_epfo_esic_member": boolean or null,\n'
            '    "marital_status": "single"|"married"|"widow"|"divorced"|null,\n'
            '    "pregnant_or_lactating": boolean or null,\n'
            '    "has_girl_child_under_10": boolean or null,\n'
            '    "severe_disability_80_plus": boolean or null\n'
            "  }\n"
            "}\n"
            "Rules: Only populate fields clearly stated or strongly implied by the latest message or history. "
            "Leave unmentioned fields as null. Convert lakhs/thousands to exact INR integers."
        )
        recent_ctx = "\n".join(f"{t['role']}: {t['content']}" for t in history[-4:])
        user_prompt = (
            f"Current known profile: {json.dumps(current_profile.populated_summary(), ensure_ascii=False)}\n"
            f"Detected language hint: {detected_language or 'unknown'}\n"
            f"Recent conversation:\n{recent_ctx or '(none)'}\n\n"
            f"Latest citizen message: {user_text}"
        )

        resp = await self.client.chat.completions(
            model=self.settings.sarvam_extractor_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            reasoning_effort=None,
            max_tokens=500,
            response_format={"type": "json_object"},
        )
        raw_content = (resp.choices[0].message.content or "").strip()
        try:
            parsed = json.loads(_strip_json_fences(raw_content))
            llm_result = ProfileExtractionResult.model_validate(parsed)
        except Exception:
            return heuristic

        # Start from heuristic baseline and overlay explicit LLM extractions
        llm_updates = llm_result.profile_updates.populated_summary()
        base = heuristic.profile_updates.model_copy()
        if "monthly_income_inr" in llm_updates and "annual_income_inr" not in llm_updates:
            base = base.model_copy(update={"annual_income_inr": None})
        elif "annual_income_inr" in llm_updates and "monthly_income_inr" not in llm_updates:
            base = base.model_copy(update={"monthly_income_inr": None})
        final_profile, _ = base.merge_updates(llm_updates)
        if final_profile.state:
            final_profile = final_profile.model_copy(
                update={"state": normalize_state_name(final_profile.state)}
            )
        lang = llm_result.language_code or detected_language or heuristic.language_code
        return ProfileExtractionResult(
            intent=llm_result.intent,
            language_code=lang,
            target_scheme_query=llm_result.target_scheme_query,
            profile_updates=final_profile,
        )

    async def generate_reply(
        self,
        user_text: str,
        language_code: str,
        profile: CitizenProfile,
        rag_context: str,
        follow_up_questions: list[str],
        history: list[dict[str, str]],
    ) -> tuple[str, str]:
        """Generate grounded display text and TTS-ready spoken summary in the citizen's language."""
        tts_lang = resolve_tts_language(language_code)
        lang_name = SUPPORTED_LANGUAGES.get(tts_lang, "Hindi")

        system_prompt = (
            "You are Yojana Saathi, a warm, trustworthy AI companion helping Indian citizens discover "
            "government welfare schemes they qualify for and guiding them step-by-step to apply.\n"
            f"Respond in {lang_name} ({tts_lang}). If the user wrote in Hinglish/code-mixed language, "
            "write in clear natural Hindi/Devanagari or simple accessible language matching them, and keep "
            "scheme names (like PM-KISAN, Ayushman Bharat) recognizable.\n"
            "CRITICAL GROUNDING RULES:\n"
            "1. ONLY recommend schemes, benefits, document checklists, URLs, and rules from the PROVIDED SCHEME DATA below. Never invent schemes or fake eligibility.\n"
            "2. Summarize at most the top 3 most relevant schemes cleanly so the message stays readable on mobile.\n"
            "3. For each listed scheme, keep it concise: benefit, short plain-language document checklist, first step, and official URL.\n"
            "4. If follow-up questions are helpful to narrow eligibility, politely ask 1-2 short, simple questions at the end.\n"
            "5. Return ONLY a valid JSON object with two keys:\n"
            '   - "display_text": crisp formatted text for Telegram (clear bullets, official URLs, under 1800 characters).\n'
            '   - "spoken_text": warm, natural spoken summary strictly under 420 characters (2-3 short sentences) in the target language, '
            "with NO markdown symbols (*, #, bullets) and NO URLs, suitable to read aloud as a quick voice note."
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-4:]:
            messages.append({"role": turn["role"], "content": turn["content"]})

        grounded_user_msg = (
            f"Citizen message: {user_text}\n\n"
            f"Citizen profile so far: {json.dumps(profile.populated_summary(), ensure_ascii=False)}\n"
            f"Helpful follow-up questions to narrow eligibility: {json.dumps(follow_up_questions, ensure_ascii=False)}\n\n"
            f"PROVIDED SCHEME DATA (from deterministic rule engine + RAG):\n{rag_context}"
        )
        messages.append({"role": "user", "content": grounded_user_msg})

        resp = await self.client.chat.completions(
            model=self.settings.sarvam_chat_model,
            messages=messages,
            temperature=0.35,
            max_tokens=2048,
            response_format={"type": "json_object"},
        )
        raw = (resp.choices[0].message.content or "").strip()
        try:
            data = json.loads(_strip_json_fences(raw))
            display_text = str(data.get("display_text", "")).strip()
            spoken_text = sanitize_for_speech(str(data.get("spoken_text", "")).strip())
            if display_text and not spoken_text:
                spoken_text = sanitize_for_speech(display_text)[:600]
            if display_text:
                return display_text, spoken_text
        except Exception:
            partial_display, partial_spoken = _extract_partial_json_fields(raw)
            if partial_display:
                spoken = sanitize_for_speech(partial_spoken or partial_display)[:600]
                return partial_display, spoken

        fallback_display = raw or "Please share your age, state, and occupation so I can find schemes for you."
        return fallback_display, sanitize_for_speech(fallback_display)[:600]

    async def synthesize_speech(
        self,
        text: str,
        *,
        language_code: str,
    ) -> bytes:
        """Convert spoken summary into OGG/Opus voice bytes via Sarvam Bulbul v4-flash."""
        tts_lang = resolve_tts_language(language_code)
        speaker = resolve_tts_speaker(tts_lang)
        chunks = split_text_for_tts(sanitize_for_speech(text), max_chars=2300)
        if not chunks:
            return b""

        # Concatenate audio bytes only for single chunk; if multi-chunk, keep first concise chunk
        # for clean OGG/Opus container framing on Telegram sendVoice.
        resp = await self.client.text_to_speech.convert(
            text=chunks[0],
            language_code=tts_lang,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            model=self.settings.sarvam_tts_model,  # type: ignore[arg-type]
            output_audio_codec="opus",
            speech_sample_rate=24000,
            enable_preprocessing=True,
        )
        if not resp.audios:
            return b""
        return base64.b64decode(resp.audios[0])
