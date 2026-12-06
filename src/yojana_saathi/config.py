"""Configuration, model defaults, and Sarvam AI language/speaker mappings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


SUPPORTED_LANGUAGES: dict[str, str] = {
    "hi-IN": "Hindi",
    "en-IN": "English (India)",
    "ta-IN": "Tamil",
    "bn-IN": "Bengali",
    "te-IN": "Telugu",
    "mr-IN": "Marathi",
    "gu-IN": "Gujarati",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "od-IN": "Odia",
    "pa-IN": "Punjabi",
}

# Verified speaker IDs from sarvamai.types.text_to_speech_speaker.TextToSpeechSpeaker
TTS_SPEAKER_BY_LANGUAGE: dict[str, str] = {
    "hi-IN": "sanchita_hi_assistant",
    "en-IN": "shalini_en_companion",
    "bn-IN": "roopa_bn_conversational",
    "ta-IN": "gokul_ta_narration",
    "te-IN": "kavitha_te_conversation",
    "mr-IN": "ishita_mr_conversational",
    "gu-IN": "pooja_gu_conversational",
    "kn-IN": "chaitra_kn_conversation",
    "pa-IN": "anand_pa_conversation",
    "ml-IN": "shubh_enhi_companion",
    "od-IN": "shubh_enhi_companion",
}

# Fallback mapping when STT detects a regional language not supported directly by Bulbul v4-flash TTS
STT_TO_TTS_FALLBACK: dict[str, str] = {
    "as-IN": "bn-IN",
    "ur-IN": "hi-IN",
    "ne-IN": "hi-IN",
    "mai-IN": "hi-IN",
    "kok-IN": "mr-IN",
    "doi-IN": "hi-IN",
    "ks-IN": "hi-IN",
    "sd-IN": "hi-IN",
    "sa-IN": "hi-IN",
    "sat-IN": "hi-IN",
    "mni-IN": "en-IN",
    "brx-IN": "hi-IN",
}

# Up to 50 keyterms (<=64 chars each) to bias Saaras v4 STT recognition for welfare terms
SCHEME_KEYTERMS: list[str] = [
    "PM-KISAN",
    "PMFBY",
    "Kisan Credit Card",
    "Ayushman Bharat",
    "PM-JAY",
    "e-Shram",
    "PM-SYM",
    "Ujjwala Yojana",
    "Sukanya Samriddhi",
    "PMMVY",
    "Matru Vandana",
    "PM Vishwakarma",
    "PM SVANidhi",
    "Mudra Yojana",
    "PM Awas Yojana",
    "Ladli Behna",
    "Lakhpati Didi",
    "IGNOAPS",
    "IGNWPS",
    "IGNDPS",
    "PMKVY",
    "NSP scholarship",
    "Aadhaar",
    "Ration Card",
    "BPL card",
    "Khatauni",
    "Khasra",
    "Samagra ID",
    "UDID card",
    "CSC",
    "Anganwadi",
    "kisan",
    "zameen",
    "vidhwa",
    "pension",
]


def resolve_tts_language(language_code: str | None) -> str:
    """Map any detected BCP-47 code to one of the 11 languages supported by Bulbul TTS."""
    if not language_code or language_code == "unknown":
        return "hi-IN"
    if language_code in SUPPORTED_LANGUAGES:
        return language_code
    return STT_TO_TTS_FALLBACK.get(language_code, "hi-IN")


def resolve_tts_speaker(language_code: str) -> str:
    """Return a verified Bulbul v4-flash speaker ID for the target TTS language."""
    tts_lang = resolve_tts_language(language_code)
    return TTS_SPEAKER_BY_LANGUAGE.get(tts_lang, "shubh_enhi_companion")


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    sarvam_api_key: str
    telegram_bot_token: str
    sarvam_stt_model: str
    sarvam_stt_mode: str
    sarvam_tts_model: str
    sarvam_extractor_model: str
    sarvam_chat_model: str
    db_path: Path
    schemes_path: Path
    enable_tts: bool

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Load settings from `.env` and process environment."""
        load_dotenv(dotenv_path=env_file, override=False)

        def _bool(name: str, default: bool) -> bool:
            raw = os.getenv(name)
            if raw is None:
                return default
            return raw.strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip(),
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            sarvam_stt_model=os.getenv("SARVAM_STT_MODEL", "saaras:v4").strip(),
            sarvam_stt_mode=os.getenv("SARVAM_STT_MODE", "codemix").strip(),
            sarvam_tts_model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash").strip(),
            sarvam_extractor_model=os.getenv("SARVAM_EXTRACTOR_MODEL", "sarvam-105b").strip(),
            sarvam_chat_model=os.getenv(
                "SARVAM_CHAT_MODEL", "sarvam-105b-conversations"
            ).strip(),
            db_path=Path(os.getenv("YOJANA_DB_PATH", "data/yojana_saathi.db")),
            schemes_path=Path(os.getenv("YOJANA_SCHEMES_PATH", "data/schemes.json")),
            enable_tts=_bool("YOJANA_ENABLE_TTS", True),
        )
