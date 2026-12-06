# Yojana Saathi

A voice-first AI companion that tells every Indian citizen which government welfare schemes they qualify for, explains the documents required in plain language, and guides them step by step to apply.

- **Telegram Bot:** [@Yojana_Saathi_Helper_bot](https://t.me/Yojana_Saathi_Helper_bot)
- **Web Frontend + Live Demo:** FastAPI app in `web/` (`yojana-saathi serve`)

## Architecture

- **Interface:** Telegram Bot (`python-telegram-bot`) with native OGG/Opus voice-note input & output + Responsive Web UI (`web/index.html`) with scheme explorer & Telegram launcher
- **Speech-to-Text:** Sarvam AI **Saaras v4** (`saaras:v4`, `codemix` mode, auto language detection across 23 languages, scheme keyterm biasing, automatic Batch STT fallback for >30s voice notes)
- **Reasoning & Extraction:** Sarvam AI **Sarvam-105B** (`sarvam-105b` for structured profile extraction, `sarvam-105b-conversations` for plain-language responses)
- **Text-to-Speech:** Sarvam AI **Bulbul v4 Flash** (`bulbul:v4-flash`, OGG/Opus @ 24 kHz)
- **Eligibility & Knowledge:** Deterministic rule engine + SQLite FTS5 hybrid RAG over 20 curated central & state schemes (`data/schemes.json`)

## Local Setup & Run

1. Copy `.env.example` to `.env` and fill in your credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   - `SARVAM_API_KEY`: From `dashboard.sarvam.ai`
   - `TELEGRAM_BOT_TOKEN`: From `@BotFather` on Telegram

2. Sync the Telegram bot profile, description, commands, and logo (`web/assets/logo.jpg`):
   ```powershell
   uv run yojana-saathi update-bot-profile --photo web/assets/logo.jpg
   ```

3. Run the **Web Frontend + Live API + Telegram Bot** together on `http://localhost:8000`:
   ```powershell
   uv run yojana-saathi serve --port 8000
   ```
   *(Or run just the web frontend with `uv run yojana-saathi web`, or just the Telegram bot with `uv run yojana-saathi bot`.)*

## Getting a Public Deployed Link for Hackathon Submission

### Option 1: One-Click Cloud Deployment (Render / Railway / Fly.io) — Recommended
This repo includes `Dockerfile`, `render.yaml`, and `Procfile` so a single web service hosts the **Frontend + Live Sarvam Voice API + Live Telegram Bot**:
1. Push this repository to GitHub (`.env` is gitignored so your secrets stay safe).
2. On **Render** (`render.com`) → **New +** → **Blueprint** (or **Web Service** using `Dockerfile`) → connect your GitHub repo.
3. Add Environment Variables: `SARVAM_API_KEY` and `TELEGRAM_BOT_TOKEN`.
4. Deploy — Render gives you a public `https://<your-app>.onrender.com` URL ready to submit!

### Option 2: Instant Public HTTPS URL from Your Laptop (for Live Hackathon Demo)
While `yojana-saathi serve --port 8000` is running locally, expose it with Cloudflare Quick Tunnel (`winget install Cloudflare.cloudflared`):
```powershell
cloudflared tunnel --url http://localhost:8000
```

## Running Tests

```powershell
uv run --no-sync pytest -v
```
