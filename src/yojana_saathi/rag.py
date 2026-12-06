"""Hybrid RAG retriever combining multilingual query expansion, SQLite FTS5, and eligibility scores."""

from __future__ import annotations

import re

from .db import YojanaDatabase
from .eligibility import evaluate_all_schemes
from .models import CitizenProfile, EligibilityEvaluation, Scheme


# Expand common Hindi/Hinglish/Tamil/Bengali welfare words to English FTS keywords
MULTILINGUAL_SYNONYMS: dict[str, list[str]] = {
    "kisan": ["farmer", "kisan", "land", "crop", "kcc"],
    "किसान": ["farmer", "kisan", "land", "crop", "kcc"],
    "kheti": ["farmer", "crop", "fasal", "kisan"],
    "खेती": ["farmer", "crop", "fasal", "kisan"],
    "zameen": ["land", "kisan", "farmer"],
    "जमीन": ["land", "kisan", "farmer"],
    "fasal": ["fasal", "crop", "insurance", "pmfby"],
    "फसल": ["fasal", "crop", "insurance", "pmfby"],
    "karz": ["loan", "kcc", "mudra"],
    "कर्ज": ["loan", "kcc", "mudra"],
    "loan": ["loan", "mudra", "kcc", "svanidhi", "vishwakarma"],
    "vidhwa": ["widow", "ignwps", "pension"],
    "विधवा": ["widow", "ignwps", "pension"],
    "vriddh": ["old", "age", "ignoaps", "pension"],
    "वृद्ध": ["old", "age", "ignoaps", "pension"],
    "budhapa": ["old", "age", "ignoaps", "pension"],
    "बुढ़ापा": ["old", "age", "ignoaps", "pension"],
    "buzurg": ["old", "age", "senior", "ayushman", "ignoaps"],
    "बुजुर्ग": ["old", "age", "senior", "ayushman", "ignoaps"],
    "pension": ["pension", "ignoaps", "ignwps", "igndps", "pm-sym"],
    "पेंशन": ["pension", "ignoaps", "ignwps", "igndps", "pm-sym"],
    "chhatravritti": ["scholarship", "student", "nsp"],
    "छात्रवृत्ति": ["scholarship", "student", "nsp"],
    "student": ["student", "scholarship", "nsp", "pmkvy"],
    "padhai": ["student", "scholarship", "nsp", "sukanya"],
    "पढ़ाई": ["student", "scholarship", "nsp", "sukanya"],
    "beti": ["girl", "sukanya", "daughter", "pmmvy"],
    "बेटी": ["girl", "sukanya", "daughter", "pmmvy"],
    "mahila": ["women", "ujjwala", "ladli", "lakhpati", "pmmvy"],
    "महिला": ["women", "ujjwala", "ladli", "lakhpati", "pmmvy"],
    "garbhvati": ["pregnant", "maternity", "pmmvy"],
    "गर्भवती": ["pregnant", "maternity", "pmmvy"],
    "gas": ["lpg", "ujjwala", "pmuy"],
    "गैस": ["lpg", "ujjwala", "pmuy"],
    "ghar": ["house", "awas", "pmay"],
    "घर": ["house", "awas", "pmay"],
    "makan": ["house", "awas", "pmay"],
    "मकान": ["house", "awas", "pmay"],
    "ilaj": ["health", "ayushman", "hospital", "pm-jay"],
    "इलाज": ["health", "ayushman", "hospital", "pm-jay"],
    "bimari": ["health", "ayushman", "hospital", "pm-jay"],
    "बीमारी": ["health", "ayushman", "hospital", "pm-jay"],
    "mazdoor": ["worker", "shram", "eshram", "pm-sym"],
    "मजदूर": ["worker", "shram", "eshram", "pm-sym"],
    "shramik": ["worker", "shram", "eshram", "pm-sym"],
    "श्रमिक": ["worker", "shram", "eshram", "pm-sym"],
    "thela": ["vendor", "svanidhi", "street"],
    "ठेला": ["vendor", "svanidhi", "street"],
    "dukan": ["mudra", "business", "svanidhi"],
    "दुकान": ["mudra", "business", "svanidhi"],
    "darzi": ["artisan", "vishwakarma", "tailor"],
    "दर्जी": ["artisan", "vishwakarma", "tailor"],
    "divyang": ["disability", "igndps", "udid"],
    "दिव्यांग": ["disability", "igndps", "udid"],
    "viklang": ["disability", "igndps", "udid"],
    "விவசாயி": ["farmer", "kisan", "land"],
    "பெண்கள்": ["women", "mahila", "pmmvy", "ujjwala"],
    "மாணவர்": ["student", "scholarship", "nsp"],
    "কৃষক": ["farmer", "kisan", "land"],
    "মহিলা": ["women", "mahila", "pmmvy", "ujjwala"],
    "ছাত্র": ["student", "scholarship", "nsp"],
}


def expand_query_tokens(query: str) -> list[str]:
    """Tokenize multilingual user utterance and expand Indian welfare synonyms."""
    raw_tokens = re.findall(r"[\w\-]+", query.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        if len(tok) >= 2:
            expanded.append(tok)
        for syn in MULTILINGUAL_SYNONYMS.get(tok, []):
            expanded.append(syn)
    return list(dict.fromkeys(expanded))


def retrieve_relevant_schemes(
    db: YojanaDatabase,
    query: str,
    profile: CitizenProfile,
    target_scheme_query: str | None = None,
    top_k: int = 5,
) -> list[EligibilityEvaluation]:
    """Rank schemes by deterministic eligibility + SQLite FTS5 keyword relevance."""
    schemes: list[Scheme] = db.list_schemes()
    evaluations = evaluate_all_schemes(schemes, profile)

    combined_query = f"{query} {target_scheme_query or ''}".strip()
    tokens = expand_query_tokens(combined_query)
    fts_hits = dict(db.search_schemes_fts(tokens, limit=12)) if tokens else {}

    def _combined_rank(ev: EligibilityEvaluation) -> tuple[int, float]:
        # Keep strictly ineligible schemes at the bottom unless user asked directly by name
        fts_boost = fts_hits.get(ev.scheme.id, 0.0) * 8.0
        direct_match = 0.0
        if target_scheme_query:
            needle = target_scheme_query.lower()
            if (
                needle in ev.scheme.name.lower()
                or needle in ev.scheme.short_name.lower()
                or needle == ev.scheme.id.lower()
            ):
                direct_match = 60.0

        tier_rank = {"eligible": 0, "potentially_eligible": 1, "ineligible": 2}[ev.tier]
        if direct_match > 0 and tier_rank == 2:
            # Surface directly requested scheme so the bot can explain *why* user is ineligible
            tier_rank = 1
        return (tier_rank, -(ev.score + fts_boost + direct_match))

    ranked = sorted(evaluations, key=_combined_rank)
    non_excluded = [ev for ev in ranked if ev.tier != "ineligible" or (
        target_scheme_query
        and target_scheme_query.lower() in (ev.scheme.name + " " + ev.scheme.short_name).lower()
    )]
    return non_excluded[:top_k] if non_excluded else ranked[:top_k]


def format_rag_context(evaluations: list[EligibilityEvaluation]) -> str:
    """Format matched schemes into a concise grounded prompt context for the LLM."""
    if not evaluations:
        return "No matching schemes found yet."

    blocks: list[str] = []
    for idx, ev in enumerate(evaluations, start=1):
        s = ev.scheme
        docs = "; ".join(s.required_documents)
        steps = " | ".join(f"{i+1}. {step}" for i, step in enumerate(s.apply_steps))
        block = [
            f"[{idx}] {s.name} (ID: {s.id}, Status: {ev.tier.upper()})",
            f"Benefit: {s.benefit_summary}",
            f"Official Eligibility: {s.eligibility_summary}",
            f"Matched Criteria: {', '.join(ev.met_criteria) or 'None yet'}",
            f"Missing Info to Confirm: {', '.join(ev.missing_fields) or 'None'}",
            f"Conditions to Verify: {', '.join(ev.verification_notes) or 'None'}",
            f"Exclusions Hit: {', '.join(ev.exclusion_reasons) or 'None'}",
            f"Required Documents: {docs}",
            f"How to Apply: {steps}",
            f"Official URL: {s.official_url}",
        ]
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)
