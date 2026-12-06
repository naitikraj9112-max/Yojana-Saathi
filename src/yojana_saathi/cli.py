"""Command-line interface for running the Telegram bot, seeding schemes, and local testing."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import uvicorn

from .assistant import YojanaAssistant
from .bot import run_telegram_bot, update_bot_profile
from .config import Settings
from .db import YojanaDatabase
from .sarvam_client import SarvamBackend
from .web_app import create_web_app


def _init_db(settings: Settings, reseed: bool = False) -> YojanaDatabase:
    db = YojanaDatabase(settings.db_path)
    if reseed or not db.list_schemes():
        count = db.seed_schemes_from_file(settings.schemes_path)
        print(f"Seeded {count} schemes into {settings.db_path}")
    return db


async def _interactive_chat(settings: Settings, offline: bool, tts_out: Path | None) -> None:
    db = _init_db(settings)
    backend = None if offline else SarvamBackend(settings)
    assistant = YojanaAssistant(settings=settings, db=db, backend=backend)
    chat_id = "local-cli"
    mode_label = "OFFLINE (rules + FTS5 RAG)" if offline else f"LIVE Sarvam AI ({settings.sarvam_chat_model})"
    print(f"Yojana Saathi CLI [{mode_label}]")
    print("Type your message (or 'reset', 'profile', 'quit'):\n")

    try:
        while True:
            try:
                user_text = input("Citizen > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not user_text:
                continue
            if user_text.lower() in {"quit", "exit", "/quit"}:
                break
            if user_text.lower() in {"reset", "/reset"}:
                db.reset_session(chat_id)
                print("Profile cleared.\n")
                continue
            if user_text.lower() in {"profile", "/profile"}:
                sess = db.get_or_create_session(chat_id)
                print(json.dumps(sess.profile.populated_summary(), indent=2, ensure_ascii=False))
                print()
                continue

            resp = await assistant.handle_text_message(chat_id=chat_id, user_text=user_text)
            print(f"\n[Lang: {resp.language_code} | Matched: {[m.scheme.short_name for m in resp.matched_schemes[:3]]}]")
            print(resp.display_text)
            if resp.audio_bytes and tts_out is not None:
                tts_out.write_bytes(resp.audio_bytes)
                print(f"\n[Saved voice reply ({len(resp.audio_bytes)} bytes) to {tts_out}]")
            print()
    finally:
        db.close()


async def _single_check(
    settings: Settings,
    audio_file: Path | None,
    text: str | None,
    tts_out: Path | None,
    offline: bool,
) -> None:
    db = _init_db(settings)
    backend = None if offline else SarvamBackend(settings)
    assistant = YojanaAssistant(settings=settings, db=db, backend=backend)
    try:
        if audio_file is not None:
            codec = audio_file.suffix.lstrip(".").lower() or "ogg"
            if codec == "oga":
                codec = "ogg"
            resp = await assistant.handle_voice_message(
                chat_id="cli-check",
                audio_bytes=audio_file.read_bytes(),
                filename=audio_file.name,
                codec=codec,
            )
            print(f"Transcript ({resp.language_code}): {resp.transcript}")
        elif text is not None:
            resp = await assistant.handle_text_message(chat_id="cli-check", user_text=text)
        else:
            raise ValueError("Provide either --file or --text for check command.")

        print("\n--- Profile ---")
        print(json.dumps(resp.profile.populated_summary(), indent=2, ensure_ascii=False))
        print("\n--- Display Reply ---")
        print(resp.display_text)
        print("\n--- Spoken Summary ---")
        print(resp.spoken_text)
        if resp.audio_bytes and tts_out is not None:
            tts_out.write_bytes(resp.audio_bytes)
            print(f"\nSaved TTS audio ({len(resp.audio_bytes)} bytes) -> {tts_out}")
    finally:
        db.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yojana-saathi",
        description="Yojana Saathi - Voice-first AI companion for Indian welfare schemes",
    )
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("bot", help="Run the Telegram voice/text bot")
    sub.add_parser("seed", help="Seed or refresh SQLite schemes database from JSON")

    upd_p = sub.add_parser(
        "update-bot-profile",
        help="Update Telegram bot name, description, commands, and profile logo",
    )
    upd_p.add_argument(
        "--photo",
        type=Path,
        default=Path("web/assets/logo.jpg"),
        help="Path to square PNG/JPG bot avatar",
    )

    for cmd_name, cmd_help, default_bot in (
        ("web", "Run web frontend & REST API", False),
        ("serve", "Run web frontend, REST API, and Telegram bot together", True),
    ):
        web_p = sub.add_parser(cmd_name, help=cmd_help)
        web_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
        web_p.add_argument(
            "--port",
            type=int,
            default=int(os.getenv("PORT", "8000")),
            help="Bind port (defaults to $PORT or 8000)",
        )
        web_p.add_argument(
            "--with-bot",
            action=argparse.BooleanOptionalAction,
            default=default_bot,
            help="Also run Telegram polling inside the web server",
        )

    chat_p = sub.add_parser("chat", help="Run interactive terminal chat")
    chat_p.add_argument(
        "--offline",
        action="store_true",
        help="Run using local rules + FTS5 RAG only (no Sarvam API calls)",
    )
    chat_p.add_argument(
        "--tts-out",
        type=Path,
        default=None,
        help="Optional path to save the latest synthesized voice reply (.ogg)",
    )

    chk_p = sub.add_parser("check", help="Run a single voice or text check")
    chk_p.add_argument("--file", type=Path, default=None, help="Input audio file (.ogg/.wav/.mp3)")
    chk_p.add_argument("--text", type=str, default=None, help="Input text query")
    chk_p.add_argument("--tts-out", type=Path, default=None, help="Save TTS reply (.ogg)")
    chk_p.add_argument("--offline", action="store_true", help="Skip Sarvam API calls for text check")
    return parser


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = Settings.from_env(args.env_file)

    if args.command == "seed":
        db = _init_db(settings, reseed=True)
        db.close()
        return

    if args.command == "bot":
        run_telegram_bot(settings)
        return

    if args.command == "update-bot-profile":
        result = asyncio.run(update_bot_profile(settings, photo_path=args.photo))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.command in {"web", "serve"}:
        app = create_web_app(settings, start_telegram_bot=args.with_bot)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return

    if args.command == "chat":
        asyncio.run(_interactive_chat(settings, offline=args.offline, tts_out=args.tts_out))
        return

    if args.command == "check":
        asyncio.run(
            _single_check(
                settings,
                audio_file=args.file,
                text=args.text,
                tts_out=args.tts_out,
                offline=args.offline,
            )
        )
