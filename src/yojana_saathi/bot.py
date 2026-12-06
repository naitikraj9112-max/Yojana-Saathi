"""Telegram bot handlers for Yojana Saathi voice and text interactions."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import httpx
from telegram import (
    Bot,
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .assistant import YojanaAssistant
from .config import SUPPORTED_LANGUAGES, Settings
from .db import YojanaDatabase
from .sarvam_client import SarvamBackend


logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_CHARS = 4000

BOT_PROFILE_NAME = "Yojana Saathi"
BOT_SHORT_DESCRIPTION = (
    "Voice-first AI companion for Indian govt welfare schemes in Hindi, Tamil, "
    "Bengali & English. Powered by Sarvam AI."
)
BOT_DESCRIPTION = (
    "Namaste! I am Yojana Saathi — a voice-first AI companion that tells every Indian "
    "citizen which government welfare schemes they qualify for and helps them apply.\n\n"
    "Send a voice note or text in Hindi, English, Tamil, Bengali, Telugu, Marathi, "
    "or other Indian languages:\n"
    "• 20+ Central & State Schemes\n"
    "• Deterministic eligibility checks\n"
    "• Plain-language document checklists\n"
    "• Step-by-step guidance & voice replies\n\n"
    "Tap Start and tell me your occupation, age, and state!"
)
BOT_COMMANDS: list[BotCommand] = [
    BotCommand("start", "Start Yojana Saathi & choose language"),
    BotCommand("language", "Select preferred language"),
    BotCommand("profile", "View saved citizen profile details"),
    BotCommand("reset", "Clear profile (for shared phones)"),
    BotCommand("help", "How to use Yojana Saathi"),
]


def _split_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _infer_codec(mime_type: str | None, file_name: str | None) -> tuple[str, str]:
    """Return (filename, sarvam_codec) from Telegram audio metadata."""
    mime = (mime_type or "").lower()
    name = (file_name or "").lower()
    if "mpeg" in mime or name.endswith(".mp3"):
        return ("audio.mp3", "mp3")
    if "mp4" in mime or "m4a" in mime or name.endswith(".m4a"):
        return ("audio.m4a", "m4a")
    if "wav" in mime or name.endswith(".wav"):
        return ("audio.wav", "wav")
    if "flac" in mime or name.endswith(".flac"):
        return ("audio.flac", "flac")
    return ("voice.ogg", "ogg")


def _language_keyboard() -> InlineKeyboardMarkup:
    buttons = [
        [
            InlineKeyboardButton("Auto Detect", callback_data="lang:unknown"),
            InlineKeyboardButton("हिंदी (Hindi)", callback_data="lang:hi-IN"),
        ],
        [
            InlineKeyboardButton("English", callback_data="lang:en-IN"),
            InlineKeyboardButton("தமிழ் (Tamil)", callback_data="lang:ta-IN"),
        ],
        [
            InlineKeyboardButton("বাংলা (Bengali)", callback_data="lang:bn-IN"),
            InlineKeyboardButton("తెలుగు (Telugu)", callback_data="lang:te-IN"),
        ],
        [
            InlineKeyboardButton("मराठी (Marathi)", callback_data="lang:mr-IN"),
            InlineKeyboardButton("ગુજરાતી (Gujarati)", callback_data="lang:gu-IN"),
        ],
    ]
    return InlineKeyboardMarkup(buttons)


class YojanaTelegramBot:
    """Encapsulates Telegram command and message handlers backed by YojanaAssistant."""

    def __init__(self, assistant: YojanaAssistant, db: YojanaDatabase) -> None:
        self.assistant = assistant
        self.db = db

    async def start_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        chat_id = str(update.effective_chat.id)
        self.db.get_or_create_session(chat_id)
        welcome = (
            "Namaste! Main Yojana Saathi hoon.\n\n"
            "Apni bhasha (Hindi, Tamil, Bengali, English, etc.) mein ek voice note ya message bhejein — "
            "jaise: \"Main kisan hoon, mere paas 2 acre zameen hai. Mujhe kya milega?\"\n\n"
            "Commands:\n"
            "/language - Choose your preferred language\n"
            "/profile - View details saved so far\n"
            "/reset - Clear profile (helpful on shared phones)\n"
            "/help - Show usage tips"
        )
        await update.message.reply_text(welcome, reply_markup=_language_keyboard())

    async def help_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        await update.message.reply_text(
            "Just send a voice note or text telling me:\n"
            "1. Your work (farmer, student, street vendor, artisan, worker, etc.)\n"
            "2. Your age & state\n"
            "3. Approximate family income or BPL/Ration card status\n\n"
            "I will match eligible government schemes, give you a plain-language document checklist, "
            "and guide you on the first step to apply — with both text and voice reply!\n\n"
            "Use /reset anytime if someone else on a shared phone wants to check their schemes."
        )

    async def reset_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        chat_id = str(update.effective_chat.id)
        self.db.reset_session(chat_id, keep_language=True)
        await update.message.reply_text(
            "Profile cleared! Send a voice note or message to start a fresh scheme check."
        )

    async def profile_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        chat_id = str(update.effective_chat.id)
        session = self.db.get_or_create_session(chat_id)
        summary = session.profile.populated_summary()
        lang_label = (
            SUPPORTED_LANGUAGES.get(session.language_code, session.language_code)
            if session.language_code != "unknown"
            else "Auto-detect"
        )
        if not summary:
            await update.message.reply_text(
                f"Language: {lang_label}\nNo profile details saved yet. Send a voice note or message!"
            )
            return
        formatted = json.dumps(summary, indent=2, ensure_ascii=False)
        await update.message.reply_text(
            f"Language: {lang_label}\nSaved profile:\n{formatted}"
        )

    async def language_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        await update.message.reply_text(
            "Choose your preferred language (or Auto Detect):",
            reply_markup=_language_keyboard(),
        )

    async def language_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not query or not query.data:
            return
        await query.answer()
        lang_code = query.data.split(":", 1)[1]
        chat_id = str(query.message.chat_id) if query.message else str(query.from_user.id)
        session = self.db.get_or_create_session(chat_id)
        if lang_code == "unknown":
            session.language_code = "unknown"
            session.language_locked = False
            label = "Auto Detect"
        else:
            session.language_code = lang_code
            session.language_locked = True
            label = SUPPORTED_LANGUAGES.get(lang_code, lang_code)
        self.db.save_session(session)
        await query.edit_message_text(f"Language updated to: {label}")

    async def handle_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        media = update.message.voice or update.message.audio
        if not media:
            return
        chat_id = str(update.effective_chat.id)
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.RECORD_VOICE)

        try:
            tg_file = await context.bot.get_file(media.file_id)
            buf = io.BytesIO()
            await tg_file.download_to_memory(buf)
            audio_bytes = buf.getvalue()
            filename, codec = _infer_codec(
                getattr(media, "mime_type", None),
                getattr(media, "file_name", None),
            )

            resp = await self.assistant.handle_voice_message(
                chat_id=chat_id,
                audio_bytes=audio_bytes,
                filename=filename,
                codec=codec,
            )
            if resp.transcript:
                await update.message.reply_text(f"You said: {resp.transcript}")
            for chunk in _split_telegram_text(resp.display_text):
                await update.message.reply_text(chunk)
            if resp.audio_bytes:
                voice_io = io.BytesIO(resp.audio_bytes)
                voice_io.name = "yojana_saathi.ogg"
                await update.message.reply_voice(voice=voice_io)
        except Exception as exc:
            logger.exception("Error processing voice message for chat %s", chat_id)
            await update.message.reply_text(
                f"Sorry, I hit an error processing your voice note ({type(exc).__name__}). Please try again."
            )

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        chat_id = str(update.effective_chat.id)
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

        try:
            resp = await self.assistant.handle_text_message(
                chat_id=chat_id,
                user_text=update.message.text,
            )
            for chunk in _split_telegram_text(resp.display_text):
                await update.message.reply_text(chunk)
            if resp.audio_bytes:
                voice_io = io.BytesIO(resp.audio_bytes)
                voice_io.name = "yojana_saathi.ogg"
                await update.message.reply_voice(voice=voice_io)
        except Exception as exc:
            logger.exception("Error processing text message for chat %s", chat_id)
            await update.message.reply_text(
                f"Sorry, I hit an error answering your message ({type(exc).__name__}). Please try again."
            )


def build_application(
    settings: Settings,
    db: YojanaDatabase | None = None,
) -> tuple[Application, YojanaDatabase]:
    """Construct configured Telegram Application and initialized SQLite database."""
    if not settings.telegram_bot_token:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN is missing. Set it in your .env file or environment."
        )

    database = db or YojanaDatabase(settings.db_path)
    if not database.list_schemes() and settings.schemes_path.exists():
        database.seed_schemes_from_file(settings.schemes_path)

    backend = SarvamBackend(settings)
    assistant = YojanaAssistant(settings=settings, db=database, backend=backend)
    handlers = YojanaTelegramBot(assistant=assistant, db=database)

    app = Application.builder().token(settings.telegram_bot_token).build()
    app.add_handler(CommandHandler("start", handlers.start_cmd))
    app.add_handler(CommandHandler("help", handlers.help_cmd))
    app.add_handler(CommandHandler("reset", handlers.reset_cmd))
    app.add_handler(CommandHandler("profile", handlers.profile_cmd))
    app.add_handler(CommandHandler("language", handlers.language_cmd))
    app.add_handler(CallbackQueryHandler(handlers.language_callback, pattern=r"^lang:"))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handlers.handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handlers.handle_text))
    return app, database


async def update_bot_profile(
    settings: Settings,
    photo_path: Path | None = None,
) -> dict[str, Any]:
    """Sync Telegram bot name, description, short description, commands, and avatar photo."""
    if not settings.telegram_bot_token:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN is missing. Set it in your .env file or environment."
        )

    async with Bot(token=settings.telegram_bot_token) as bot:
        await bot.set_my_name(name=BOT_PROFILE_NAME)
        await bot.set_my_short_description(short_description=BOT_SHORT_DESCRIPTION)
        await bot.set_my_description(description=BOT_DESCRIPTION)
        await bot.set_my_commands(commands=BOT_COMMANDS)

        photo_updated = False
        if photo_path is not None and photo_path.exists():
            url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/setMyProfilePhoto"
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    url,
                    data={
                        "photo": json.dumps(
                            {"type": "static", "photo": "attach://avatar_file"}
                        )
                    },
                    files={
                        "avatar_file": (
                            photo_path.name,
                            photo_path.read_bytes(),
                            "image/jpeg",
                        )
                    },
                )
            if resp.status_code != 200 or not resp.json().get("ok"):
                raise RuntimeError(
                    f"setMyProfilePhoto failed ({resp.status_code}): {resp.text}"
                )
            photo_updated = True

        me = await bot.get_me()
        return {
            "name": me.first_name,
            "username": f"@{me.username}" if me.username else "",
            "url": f"https://t.me/{me.username}" if me.username else "",
            "short_description": BOT_SHORT_DESCRIPTION,
            "description": BOT_DESCRIPTION,
            "commands_count": len(BOT_COMMANDS),
            "photo_updated": photo_updated,
        }


def run_telegram_bot(settings: Settings) -> None:
    """Start long-polling Telegram bot."""
    app, db = build_application(settings)
    logger.info("Starting Yojana Saathi Telegram bot (schemes loaded: %d)", len(db.list_schemes()))
    try:
        app.run_polling(allowed_updates=Update.ALL_TYPES)
    finally:
        db.close()
