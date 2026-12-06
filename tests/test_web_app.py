"""Tests for FastAPI web frontend, scheme API, and interactive chat endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from yojana_saathi.config import Settings
from yojana_saathi.web_app import create_web_app


ROOT = Path(__file__).resolve().parents[1]
SCHEMES_FILE = ROOT / "data" / "schemes.json"
WEB_DIR = ROOT / "web"


def _make_web_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="",  # Force deterministic offline backend in unit tests
        telegram_bot_token="",
        sarvam_stt_model="saaras:v4",
        sarvam_stt_mode="codemix",
        sarvam_tts_model="bulbul:v4-flash",
        sarvam_extractor_model="sarvam-105b",
        sarvam_chat_model="sarvam-105b-conversations",
        db_path=tmp_path / "web_test.db",
        schemes_path=SCHEMES_FILE,
        enable_tts=False,
    )


def test_web_frontend_and_api_endpoints(tmp_path: Path) -> None:
    app = create_web_app(_make_web_settings(tmp_path), web_dir=WEB_DIR, start_telegram_bot=False)
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "Yojana Saathi" in home.text
        assert "https://t.me/Yojana_Saathi_Helper_bot" in home.text
        assert "Interactive Playground" not in home.text

        logo = client.get("/assets/logo.png")
        assert logo.status_code == 200

        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["schemes_count"] == 20

        bot_info = client.get("/api/bot-info").json()
        assert bot_info["username"] == "@Yojana_Saathi_Helper_bot"
        assert "token" not in bot_info

        all_schemes = client.get("/api/schemes").json()
        assert all_schemes["count"] == 20

        farmer_schemes = client.get("/api/schemes?category=farmer&q=kisan").json()
        assert farmer_schemes["count"] >= 1
        assert any(s["id"] == "pm_kisan" for s in farmer_schemes["schemes"])

        chat = client.post(
            "/api/chat",
            json={
                "session_id": "browser-1",
                "text": "Main kisan hoon, mere paas 2 acre zameen hai.",
            },
        )
        assert chat.status_code == 200
        payload = chat.json()
        assert payload["profile"]["occupation"] == "farmer"
        assert payload["profile"]["land_acres"] == 2.0
        assert any(m["id"] == "pm_kisan" for m in payload["matched_schemes"])

        reset = client.post("/api/reset", json={"session_id": "browser-1"})
        assert reset.status_code == 200
        assert reset.json()["status"] == "reset"
