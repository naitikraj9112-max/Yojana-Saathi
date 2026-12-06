"""Deterministic rule-based eligibility matching engine and missing-question planner."""

from __future__ import annotations

from collections import Counter

from .models import (
    CitizenProfile,
    EligibilityEvaluation,
    EligibilityTier,
    Scheme,
    normalize_state_name,
)


QUESTION_PROMPTS: dict[str, str] = {
    "age": "What is your age?",
    "state": "Which state or union territory do you live in?",
    "occupation": "What work do you do (for example: farmer, student, artisan, street vendor, daily wage worker)?",
    "annual_income_inr": "Roughly what is your family's annual or monthly income?",
    "bpl_card": "Do you have a BPL or Antyodaya Ration Card?",
    "gender": "Are you asking for a male or female applicant?",
    "owns_cultivable_land": "Do you own cultivable agricultural land (or cultivate as a tenant/sharecropper)?",
    "residence_type": "Do you live in a rural village or an urban town/city?",
    "marital_status": "What is the applicant's marital status (married, single, widow)?",
    "owns_pucca_house": "Do you already own a permanent (pucca) house?",
}


def evaluate_scheme(scheme: Scheme, profile: CitizenProfile) -> EligibilityEvaluation:
    """Deterministically evaluate a single scheme against a citizen profile."""
    rule = scheme.rules
    met: list[str] = []
    missing: list[str] = []
    notes: list[str] = []
    excluded: list[str] = []

    # 1. Universal age override (e.g., Ayushman Bharat Vaya Vandana for 70+ seniors)
    universal_qualified = False
    if rule.universal_if_age_gte is not None and profile.age is not None:
        if profile.age >= rule.universal_if_age_gte:
            universal_qualified = True
            met.append(f"Age {profile.age} qualifies under universal {rule.universal_if_age_gte}+ coverage")

    # 2. State filter (for state-specific schemes)
    if rule.states:
        norm_allowed = {normalize_state_name(s) for s in rule.states}
        if profile.state is None:
            missing.append("state")
        elif normalize_state_name(profile.state) in norm_allowed:
            met.append(f"Resident of {profile.state}")
        else:
            excluded.append(f"Restricted to {', '.join(rule.states)} (user state: {profile.state})")

    # 3. Gender check
    if rule.gender is not None:
        if profile.gender is None:
            missing.append("gender")
        elif profile.gender == rule.gender:
            met.append(f"Gender matches ({rule.gender})")
        else:
            excluded.append(f"Scheme is exclusively for {rule.gender} applicants")

    # 4. Age bounds
    if rule.min_age is not None or rule.max_age is not None:
        if profile.age is None:
            missing.append("age")
        else:
            if rule.min_age is not None and profile.age < rule.min_age:
                excluded.append(f"Minimum age is {rule.min_age} (provided: {profile.age})")
            elif rule.max_age is not None and profile.age > rule.max_age:
                excluded.append(f"Maximum age is {rule.max_age} (provided: {profile.age})")
            else:
                met.append(f"Age {profile.age} is within eligible range")

    # 5. Occupation check
    if rule.occupations:
        if profile.occupation is None:
            missing.append("occupation")
        elif profile.occupation in rule.occupations:
            met.append(f"Occupation matches ({profile.occupation})")
        else:
            excluded.append(
                f"Targeted at {', '.join(rule.occupations)} (provided: {profile.occupation})"
            )

    # 6. Marital status check
    if rule.marital_statuses:
        if profile.marital_status is None:
            missing.append("marital_status")
        elif profile.marital_status in rule.marital_statuses:
            met.append(f"Marital status matches ({profile.marital_status})")
        else:
            excluded.append(
                f"Requires marital status in {', '.join(rule.marital_statuses)}"
            )

    # 7. Rural / Urban residence check
    if rule.rural_only:
        if profile.residence_type is None:
            missing.append("residence_type")
        elif profile.residence_type == "rural":
            met.append("Rural residence matches")
        else:
            excluded.append("Restricted to rural households")
    if rule.urban_only:
        if profile.residence_type is None:
            missing.append("residence_type")
        elif profile.residence_type == "urban":
            met.append("Urban residence matches")
        else:
            excluded.append("Restricted to urban areas")

    # 8. Land requirement
    if rule.requires_land:
        if profile.owns_cultivable_land is True:
            acre_note = f" ({profile.land_acres} acres)" if profile.land_acres else ""
            met.append(f"Owns cultivable land{acre_note}")
        elif profile.owns_cultivable_land is False:
            excluded.append("Requires cultivable land ownership")
        else:
            missing.append("owns_cultivable_land")

    # 9. Income limits
    annual_inc = profile.effective_annual_income
    monthly_inc = profile.effective_monthly_income
    if rule.max_annual_income is not None and not universal_qualified:
        if annual_inc is None:
            missing.append("annual_income_inr")
        elif annual_inc <= rule.max_annual_income:
            met.append(f"Annual income Rs. {annual_inc:,} is within limit (<= Rs. {rule.max_annual_income:,})")
        else:
            excluded.append(f"Annual income exceeds Rs. {rule.max_annual_income:,} limit")

    if rule.max_monthly_income is not None:
        if monthly_inc is None:
            missing.append("annual_income_inr")
        elif monthly_inc <= rule.max_monthly_income:
            met.append(f"Monthly income Rs. {monthly_inc:,} is within limit (<= Rs. {rule.max_monthly_income:,})")
        else:
            excluded.append(f"Monthly income exceeds Rs. {rule.max_monthly_income:,} limit")

    # 10. BPL / deprivation checks
    if rule.requires_bpl:
        if profile.bpl_card is True:
            met.append("BPL household status confirmed")
        elif profile.bpl_card is False:
            excluded.append("Requires Below Poverty Line (BPL) household status")
        else:
            missing.append("bpl_card")

    if rule.requires_bpl_or_deprived and not universal_qualified:
        if profile.bpl_card is True:
            met.append("BPL / deprived household criteria met")
        elif profile.social_category in ("sc", "st", "ews"):
            met.append(f"Priority category ({profile.social_category.upper()}) likely qualifies under SECC/deprivation")
        elif annual_inc is not None and annual_inc <= 250000:
            met.append("Low-income household likely eligible under state/SECC criteria")
        elif profile.bpl_card is False and (annual_inc is not None and annual_inc > 500000):
            excluded.append("Requires BPL/SECC deprivation criteria (unless 70+ for PM-JAY)")
        else:
            missing.append("bpl_card")

    # 11. Pucca house ownership check
    if rule.requires_no_pucca_house:
        if profile.owns_pucca_house is False:
            met.append("Does not own a pucca house")
        elif profile.owns_pucca_house is True:
            excluded.append("Ineligible if family already owns a pucca house")
        else:
            missing.append("owns_pucca_house")

    # 12. Life-event & special eligibility signals
    if "pregnant_or_lactating" in rule.life_events:
        if profile.pregnant_or_lactating is True:
            met.append("Pregnant or lactating mother")
        elif profile.pregnant_or_lactating is False:
            excluded.append("Requires pregnancy or lactating mother status")
        else:
            missing.append("pregnant_or_lactating")

    if rule.has_girl_child_under_10:
        if profile.has_girl_child_under_10 is True:
            met.append("Has a girl child under 10 years")
        elif profile.has_girl_child_under_10 is False:
            excluded.append("Requires a girl child below 10 years of age")
        else:
            missing.append("has_girl_child_under_10")

    if rule.requires_severe_disability:
        if profile.severe_disability_80_plus is True:
            met.append("Certified severe disability (>=80%)")
        elif profile.severe_disability_80_plus is False:
            excluded.append("Requires certified disability of 80% or more")
        else:
            missing.append("severe_disability_80_plus")

    # 13. Exclusions (tax payer, govt employee, EPFO/ESIC)
    if rule.exclude_tax_payer:
        if profile.is_income_tax_payer is True:
            excluded.append("Income tax payers are excluded")
        elif profile.is_income_tax_payer is None:
            notes.append("Confirm you do not pay income tax")
        else:
            met.append("Non-taxpayer status confirmed")

    if rule.exclude_govt_employee:
        if profile.is_govt_employee is True:
            excluded.append("Regular government employees are excluded")
        elif profile.is_govt_employee is None:
            notes.append("Confirm no regular Central/State government service")
        else:
            met.append("Not a government employee")

    if rule.exclude_epfo_esic:
        if profile.is_epfo_esic_member is True:
            excluded.append("EPFO/ESIC members are excluded")
        elif profile.is_epfo_esic_member is None:
            notes.append("Confirm you are not enrolled in EPFO/ESIC")
        else:
            met.append("Not an EPFO/ESIC member")

    # Deduplicate missing fields preserving order
    missing = list(dict.fromkeys(missing))

    # Tier classification and deterministic scoring
    special_missing = {
        "pregnant_or_lactating",
        "has_girl_child_under_10",
        "severe_disability_80_plus",
        "marital_status",
    }
    unasked_special = [m for m in missing if m in special_missing]

    if excluded:
        tier: EligibilityTier = "ineligible"
        score = 0.0
    elif not missing:
        tier = "eligible"
        score = 100.0 + len(met) * 5.0 - len(notes) * 0.5
    elif len(met) >= 1 and not unasked_special and (
        len(missing) <= 2 or universal_qualified or "occupation" in met_str_keys(met)
    ):
        # Strong positive signal (e.g. occupation=farmer + land=2 acres, only state/age left)
        tier = "eligible"
        score = 80.0 + len(met) * 5.0 - len(missing) * 4.0
    else:
        tier = "potentially_eligible"
        # Down-rank specialized life-event schemes when no special trigger was mentioned
        penalty = 25.0 if unasked_special else 0.0
        score = max(1.0, 45.0 + len(met) * 8.0 - len(missing) * 4.0 - penalty)

    return EligibilityEvaluation(
        scheme=scheme,
        tier=tier,
        score=round(score, 2),
        met_criteria=met,
        missing_fields=missing,
        verification_notes=notes,
        exclusion_reasons=excluded,
    )


def met_str_keys(met: list[str]) -> set[str]:
    """Identify high-signal criteria classes present in met descriptions."""
    joined = " ".join(met).lower()
    keys: set[str] = set()
    if "occupation" in joined:
        keys.add("occupation")
    if "land" in joined:
        keys.add("land")
    if "age" in joined:
        keys.add("age")
    return keys


def evaluate_all_schemes(
    schemes: list[Scheme],
    profile: CitizenProfile,
) -> list[EligibilityEvaluation]:
    """Evaluate and rank all schemes for the citizen profile."""
    evals = [evaluate_scheme(scheme, profile) for scheme in schemes]
    tier_order = {"eligible": 0, "potentially_eligible": 1, "ineligible": 2}
    evals.sort(key=lambda e: (tier_order[e.tier], -e.score, e.scheme.short_name))
    return evals


def suggest_next_questions(
    profile: CitizenProfile,
    evaluations: list[EligibilityEvaluation],
    max_questions: int = 2,
) -> list[str]:
    """Pick the 1-2 highest-impact follow-up questions to resolve eligibility."""
    core_priority = [
        "occupation",
        "age",
        "state",
        "annual_income_inr",
        "bpl_card",
        "gender",
        "owns_cultivable_land",
        "residence_type",
        "owns_pucca_house",
    ]
    counts: Counter[str] = Counter()
    for ev in evaluations:
        if ev.tier == "ineligible":
            continue
        weight = 2 if ev.tier == "eligible" else 1
        for field in ev.missing_fields:
            if field in QUESTION_PROMPTS and field in core_priority:
                counts[field] += weight

    # Ensure we ask core discovery fields first when profile is mostly empty
    populated = profile.populated_summary()
    if not populated:
        return [
            QUESTION_PROMPTS["occupation"],
            QUESTION_PROMPTS["age"],
        ][:max_questions]

    ranked_fields = sorted(
        counts.keys(),
        key=lambda f: (-counts[f], core_priority.index(f)),
    )
    return [QUESTION_PROMPTS[f] for f in ranked_fields[:max_questions]]
