"""Tests for SQLite persistence, FTS5 indexing, and hybrid multilingual RAG."""

from __future__ import annotations

from pathlib import Path

from yojana_saathi.db import YojanaDatabase
from yojana_saathi.models import CitizenProfile
from yojana_saathi.rag import format_rag_context, retrieve_relevant_schemes


SCHEMES_FILE = Path(__file__).resolve().parents[1] / "data" / "schemes.json"


def test_seed_20_schemes_and_fts_search(tmp_path: Path) -> None:
    db = YojanaDatabase(tmp_path / "test.db")
    try:
        count = db.seed_schemes_from_file(SCHEMES_FILE)
        assert count == 20
        assert len(db.list_schemes()) == 20

        hits = db.search_schemes_fts(["kisan", "farmer", "land"])
        hit_ids = [h[0] for h in hits]
        assert "pm_kisan" in hit_ids
    finally:
        db.close()


def test_multilingual_rag_retrieval(tmp_path: Path) -> None:
    db = YojanaDatabase(tmp_path / "rag.db")
    try:
        db.seed_schemes_from_file(SCHEMES_FILE)

        # Hinglish farmer utterance from Slide 4
        farmer_profile = CitizenProfile(occupation="farmer", owns_cultivable_land=True, land_acres=2.0)
        farmer_hits = retrieve_relevant_schemes(
            db,
            query="Main kisan hoon, mere paas 2 acre zameen hai. Mujhe kya milega?",
            profile=farmer_profile,
            top_k=5,
        )
        top_ids = [ev.scheme.id for ev in farmer_hits]
        assert "pm_kisan" in top_ids[:3]

        # Tamil / Bengali / Hindi keyword expansion
        widow_profile = CitizenProfile(gender="female", marital_status="widow", age=46, bpl_card=True)
        widow_hits = retrieve_relevant_schemes(
            db,
            query="विधवा पेंशन योजना",
            profile=widow_profile,
            top_k=3,
        )
        assert widow_hits[0].scheme.id == "ignwps"

        ctx = format_rag_context(widow_hits)
        assert "Death Certificate of husband" in ctx
        assert "https://nsap.nic.in" in ctx
    finally:
        db.close()


def test_session_persistence_and_reset(tmp_path: Path) -> None:
    db = YojanaDatabase(tmp_path / "sessions.db")
    try:
        sess = db.get_or_create_session("chat-42")
        assert sess.language_code == "unknown"
        assert sess.language_locked is False

        sess.language_code = "ta-IN"
        sess.language_locked = True
        sess.profile = CitizenProfile(age=33, state="Tamil Nadu", occupation="farmer")
        sess.last_matched_ids = ["pm_kisan", "pmfby"]
        db.save_session(sess)
        db.append_turn("chat-42", "user", "Vanakkam", detected_language="ta-IN")

        reloaded = db.get_or_create_session("chat-42")
        assert reloaded.language_code == "ta-IN"
        assert reloaded.language_locked is True
        assert reloaded.profile.state == "Tamil Nadu"
        assert len(db.get_recent_turns("chat-42")) == 1

        reset = db.reset_session("chat-42", keep_language=True)
        assert reset.language_code == "ta-IN"
        assert reset.profile.populated_summary() == {}
        assert db.get_recent_turns("chat-42") == []
    finally:
        db.close()
