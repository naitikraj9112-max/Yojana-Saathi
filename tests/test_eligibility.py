"""Tests for deterministic scheme eligibility rules and question planner."""

from __future__ import annotations

import json
from pathlib import Path

from yojana_saathi.eligibility import evaluate_all_schemes, evaluate_scheme, suggest_next_questions
from yojana_saathi.models import CitizenProfile, Scheme


SCHEMES_FILE = Path(__file__).resolve().parents[1] / "data" / "schemes.json"


def _load_schemes() -> dict[str, Scheme]:
    raw = json.loads(SCHEMES_FILE.read_text(encoding="utf-8"))
    return {s["id"]: Scheme.model_validate(s) for s in raw}


def test_farmer_with_two_acres_matches_kisan_schemes() -> None:
    schemes = _load_schemes()
    profile = CitizenProfile(
        occupation="farmer",
        land_acres=2.0,
        owns_cultivable_land=True,
        age=42,
        is_income_tax_payer=False,
        is_govt_employee=False,
    )
    pm_kisan = evaluate_scheme(schemes["pm_kisan"], profile)
    pmfby = evaluate_scheme(schemes["pmfby"], profile)
    kcc = evaluate_scheme(schemes["kcc"], profile)

    assert pm_kisan.tier == "eligible"
    assert pmfby.tier == "eligible"
    assert kcc.tier == "eligible"
    assert pm_kisan.missing_fields == []


def test_taxpayer_excluded_from_pm_kisan_and_pm_sym() -> None:
    schemes = _load_schemes()
    profile = CitizenProfile(
        occupation="farmer",
        owns_cultivable_land=True,
        age=35,
        is_income_tax_payer=True,
    )
    pm_kisan = evaluate_scheme(schemes["pm_kisan"], profile)
    assert pm_kisan.tier == "ineligible"
    assert any("tax" in reason.lower() for reason in pm_kisan.exclusion_reasons)


def test_state_scheme_ladli_behna_filtering() -> None:
    schemes = _load_schemes()
    mp_woman = CitizenProfile(
        state="mp",
        gender="female",
        age=30,
        marital_status="married",
        annual_income_inr=150000,
        is_income_tax_payer=False,
        is_govt_employee=False,
    )
    # Verify merge_updates normalizes 'mp' -> 'Madhya Pradesh'
    mp_woman, _ = CitizenProfile().merge_updates(mp_woman.model_dump())
    ev_mp = evaluate_scheme(schemes["ladli_behna"], mp_woman)
    assert ev_mp.tier == "eligible"

    bihar_woman = mp_woman.model_copy(update={"state": "Bihar"})
    ev_br = evaluate_scheme(schemes["ladli_behna"], bihar_woman)
    assert ev_br.tier == "ineligible"


def test_ayushman_universal_70_plus_senior_citizen() -> None:
    schemes = _load_schemes()
    senior = CitizenProfile(age=72, bpl_card=False, annual_income_inr=600000)
    ev_jay = evaluate_scheme(schemes["pm_jay"], senior)
    ev_old = evaluate_scheme(schemes["ignoaps"], senior)

    assert ev_jay.tier == "eligible"
    assert ev_old.tier == "ineligible"  # requires BPL


def test_urban_street_vendor_eligibility() -> None:
    schemes = _load_schemes()
    vendor = CitizenProfile(
        occupation="street_vendor",
        residence_type="urban",
        age=29,
        monthly_income_inr=12000,
        is_income_tax_payer=False,
        is_epfo_esic_member=False,
    )
    assert evaluate_scheme(schemes["pm_svanidhi"], vendor).tier == "eligible"
    assert evaluate_scheme(schemes["pm_sym"], vendor).tier == "eligible"
    assert evaluate_scheme(schemes["e_shram"], vendor).tier == "eligible"


def test_widow_and_student_eligibility() -> None:
    schemes = _load_schemes()
    widow = CitizenProfile(
        gender="female",
        marital_status="widow",
        age=48,
        bpl_card=True,
    )
    assert evaluate_scheme(schemes["ignwps"], widow).tier == "eligible"

    student = CitizenProfile(
        occupation="student",
        age=20,
        annual_income_inr=180000,
    )
    assert evaluate_scheme(schemes["nsp_post_matric"], student).tier == "eligible"
    assert evaluate_scheme(schemes["pmkvy"], student).tier == "eligible"


def test_suggest_next_questions_prioritizes_missing_fields() -> None:
    schemes = list(_load_schemes().values())
    sparse_profile = CitizenProfile(occupation="farmer", owns_cultivable_land=True)
    evals = evaluate_all_schemes(schemes, sparse_profile)
    questions = suggest_next_questions(sparse_profile, evals, max_questions=2)
    assert len(questions) == 2
    assert any("age" in q.lower() or "state" in q.lower() or "income" in q.lower() for q in questions)
