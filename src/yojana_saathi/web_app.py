"""FastAPI web frontend and REST/voice API server (with optional embedded Telegram bot)."""

from __future__ import annotations

import base64
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from telegram import Bot, Update

from .assistant import YojanaAssistant
from .bot import (
    BOT_COMMANDS,
    BOT_DESCRIPTION,
    BOT_PROFILE_NAME,
    BOT_SHORT_DESCRIPTION,
    build_application,
)
from .config import SUPPORTED_LANGUAGES, Settings
from .db import YojanaDatabase
from .models import AssistantResponse
from .rag import expand_query_tokens
from .sarvam_client import SarvamBackend


logger = logging.getLogger(__name__)


def _default_web_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "web"


def _infer_upload_codec(filename: str | None, content_type: str | None) -> tuple[str, str]:
    name = (filename or "voice.webm").lower()
    ctype = (content_type or "").lower()
    if name.endswith(".ogg") or name.endswith(".oga") or "ogg" in ctype:
        return ("voice.ogg", "ogg")
    if name.endswith(".wav") or "wav" in ctype:
        return ("voice.wav", "wav")
    if name.endswith(".mp3") or "mpeg" in ctype:
        return ("voice.mp3", "mp3")
    if name.endswith(".m4a") or "mp4" in ctype:
        return ("voice.m4a", "m4a")
    if name.endswith(".flac") or "flac" in ctype:
        return ("voice.flac", "flac")
    return ("voice.webm", "webm")


def _serialize_assistant_response(resp: AssistantResponse) -> dict[str, Any]:
    return {
        "transcript": resp.transcript,
        "language_code": resp.language_code,
        "language_name": SUPPORTED_LANGUAGES.get(resp.language_code, resp.language_code),
        "display_text": resp.display_text,
        "spoken_text": resp.spoken_text,
        "audio_base64": (
            base64.b64encode(resp.audio_bytes).decode("ascii")
            if resp.audio_bytes
            else None
        ),
        "audio_mime": "audio/ogg" if resp.audio_bytes else None,
        "profile": resp.profile.populated_summary(),
        "follow_up_questions": resp.follow_up_questions,
        "matched_schemes": [
            {
                "id": ev.scheme.id,
                "name": ev.scheme.name,
                "short_name": ev.scheme.short_name,
                "category": ev.scheme.category,
                "level": ev.scheme.level,
                "tier": ev.tier,
                "score": ev.score,
                "benefit_summary": ev.scheme.benefit_summary,
                "required_documents": ev.scheme.required_documents,
                "apply_steps": ev.scheme.apply_steps,
                "official_url": ev.scheme.official_url,
                "met_criteria": ev.met_criteria,
                "missing_fields": ev.missing_fields,
            }
            for ev in resp.matched_schemes
        ],
    }


class ChatRequest(BaseModel):
    session_id: str = Field(default="web-guest", min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=2000)
    language_code: str | None = None


class ResetRequest(BaseModel):
    session_id: str = Field(default="web-guest", min_length=1, max_length=128)


def create_web_app(
    settings: Settings,
    *,
    web_dir: Path | None = None,
    start_telegram_bot: bool = False,
) -> FastAPI:
    """Create configured FastAPI application serving the Yojana Saathi website & API."""
    resolved_web_dir = web_dir or _default_web_dir()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = YojanaDatabase(settings.db_path)
        if not db.list_schemes() and settings.schemes_path.exists():
            db.seed_schemes_from_file(settings.schemes_path)

        backend = SarvamBackend(settings) if settings.sarvam_api_key else None
        assistant = YojanaAssistant(settings=settings, db=db, backend=backend)

        bot_info: dict[str, Any] = {
            "name": BOT_PROFILE_NAME,
            "username": "@Yojana_Saathi_Helper_bot",
            "url": "https://t.me/Yojana_Saathi_Helper_bot",
            "short_description": BOT_SHORT_DESCRIPTION,
            "description": BOT_DESCRIPTION,
            "commands": [
                {"command": f"/{c.command}", "description": c.description}
                for c in BOT_COMMANDS
            ],
            "online": False,
        }

        tg_app = None
        if settings.telegram_bot_token:
            try:
                async with Bot(token=settings.telegram_bot_token) as bot:
                    me = await bot.get_me()
                    if me.username:
                        bot_info["username"] = f"@{me.username}"
                        bot_info["url"] = f"https://t.me/{me.username}"
                    if me.first_name:
                        bot_info["name"] = me.first_name
                    bot_info["online"] = True
            except Exception as exc:
                logger.warning("Could not fetch Telegram bot metadata on startup: %s", exc)

            if start_telegram_bot and backend is not None:
                try:
                    tg_app, _ = build_application(settings, db=db)
                    await tg_app.initialize()
                    await tg_app.start()
                    if tg_app.updater is not None:
                        await tg_app.updater.start_polling(allowed_updates=Update.ALL_TYPES)
                    logger.info("Embedded Telegram bot polling started inside web server")
                except Exception as exc:
                    logger.warning("Embedded Telegram bot failed to start: %s", exc)
                    tg_app = None

        app.state.db = db
        app.state.assistant = assistant
        app.state.backend = backend
        app.state.bot_info = bot_info
        app.state.tg_running = tg_app is not None

        try:
            yield
        finally:
            if tg_app is not None:
                try:
                    if tg_app.updater is not None and tg_app.updater.running:
                        await tg_app.updater.stop()
                    await tg_app.stop()
                    await tg_app.shutdown()
                except Exception as exc:
                    logger.warning("Error shutting down embedded Telegram bot: %s", exc)
            db.close()

    app = FastAPI(
        title="Yojana Saathi",
        description="Voice-first AI companion for Indian government welfare schemes",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        db: YojanaDatabase = app.state.db
        return {
            "status": "ok",
            "schemes_count": len(db.list_schemes()),
            "sarvam_enabled": app.state.backend is not None,
            "telegram_bot_running": app.state.tg_running,
        }

    @app.get("/api/bot-info")
    async def api_bot_info() -> dict[str, Any]:
        return app.state.bot_info

    @app.get("/api/schemes")
    async def api_schemes(category: str | None = None, q: str | None = None) -> dict[str, Any]:
        db: YojanaDatabase = app.state.db
        schemes = db.list_schemes()
        if category and category != "all":
            schemes = [s for s in schemes if s.category.lower() == category.lower()]
        if q and q.strip():
            tokens = expand_query_tokens(q.strip())
            fts_ids = [sid for sid, _ in db.search_schemes_fts(tokens, limit=25)]
            if fts_ids:
                by_id = {s.id: s for s in schemes}
                schemes = [by_id[sid] for sid in fts_ids if sid in by_id]
            else:
                needle = q.strip().lower()
                schemes = [
                    s
                    for s in schemes
                    if needle in s.name.lower()
                    or needle in s.benefit_summary.lower()
                    or any(needle in kw.lower() for kw in s.keywords)
                ]
        return {
            "count": len(schemes),
            "schemes": [s.model_dump() for s in schemes],
        }

    @app.post("/api/chat")
    async def api_chat(req: ChatRequest) -> dict[str, Any]:
        assistant: YojanaAssistant = app.state.assistant
        lang = req.language_code if req.language_code in SUPPORTED_LANGUAGES else None
        resp = await assistant.handle_text_message(
            chat_id=f"web:{req.session_id}",
            user_text=req.text,
            detected_language=lang,
            input_type="web_text",
        )
        return _serialize_assistant_response(resp)

    @app.post("/api/voice")
    async def api_voice(
        file: UploadFile = File(...),
        session_id: str = Form("web-guest"),
    ) -> dict[str, Any]:
        assistant: YojanaAssistant = app.state.assistant
        if assistant.backend is None:
            raise HTTPException(
                status_code=503,
                detail="Voice transcription requires SARVAM_API_KEY to be configured on the server.",
            )
        audio_bytes = await file.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        filename, codec = _infer_upload_codec(file.filename, file.content_type)
        resp = await assistant.handle_voice_message(
            chat_id=f"web:{session_id}",
            audio_bytes=audio_bytes,
            filename=filename,
            codec=codec,
        )
        return _serialize_assistant_response(resp)

    @app.post("/api/reset")
    async def api_reset(req: ResetRequest) -> dict[str, Any]:
        db: YojanaDatabase = app.state.db
        db.reset_session(f"web:{req.session_id}", keep_language=False)
        return {"status": "reset", "session_id": req.session_id}

    if resolved_web_dir.exists():
        assets_dir = resolved_web_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(resolved_web_dir / "index.html")

        @app.get("/styles.css")
        async def styles() -> FileResponse:
            return FileResponse(resolved_web_dir / "styles.css", media_type="text/css")

        @app.get("/app.js")
        async def script() -> FileResponse:
            return FileResponse(
                resolved_web_dir / "app.js", media_type="application/javascript"
            )

    if settings.schemes_path.exists():
        @app.get("/data/schemes.json")
        async def schemes_json() -> FileResponse:
            return FileResponse(settings.schemes_path, media_type="application/json")

    return app
