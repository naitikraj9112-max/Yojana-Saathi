"""Domain models for citizen profiles, schemes, eligibility rules, and conversation state."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


GenderType = Literal["male", "female", "other"]
ResidenceType = Literal["rural", "urban"]
OccupationType = Literal[
    "farmer",
    "student",
    "unorganized_worker",
    "artisan",
    "street_vendor",
    "daily_wage",
    "domestic_worker",
    "driver",
    "construction_worker",
    "small_business",
    "salaried",
    "unemployed",
    "homemaker",
    "retired",
]
CategoryType = Literal["general", "obc", "sc", "st", "minority", "ews"]
MaritalStatusType = Literal["single", "married", "widow", "divorced"]
EligibilityTier = Literal["eligible", "potentially_eligible", "ineligible"]
UserIntent = Literal[
    "discover_schemes",
    "ask_scheme_details",
    "ask_documents",
    "ask_apply_steps",
    "reset_profile",
    "greeting",
]


STATE_ALIASES: dict[str, str] = {
    "mp": "Madhya Pradesh",
    "madhya pradesh": "Madhya Pradesh",
    "up": "Uttar Pradesh",
    "uttar pradesh": "Uttar Pradesh",
    "ap": "Andhra Pradesh",
    "andhra pradesh": "Andhra Pradesh",
    "arunachal pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chhattisgarh": "Chhattisgarh",
    "cg": "Chhattisgarh",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "hp": "Himachal Pradesh",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "orissa": "Odisha",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil nadu": "Tamil Nadu",
    "tamilnadu": "Tamil Nadu",
    "tn": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttarakhand": "Uttarakhand",
    "west bengal": "West Bengal",
    "wb": "West Bengal",
    "bengal": "West Bengal",
    "jammu and kashmir": "Jammu and Kashmir",
    "ladakh": "Ladakh",
    "chandigarh": "Chandigarh",
    "puducherry": "Puducherry",
}


def normalize_state_name(state: str | None) -> str | None:
    """Normalize common Indian state names and abbreviations."""
    if not state:
        return None
    cleaned = " ".join(state.strip().split())
    if not cleaned:
        return None
    return STATE_ALIASES.get(cleaned.lower(), cleaned.title())


class CitizenProfile(BaseModel):
    """Structured profile built over 4-5 conversational turns."""

    age: int | None = Field(default=None, ge=0, le=120)
    gender: GenderType | None = None
    state: str | None = None
    residence_type: ResidenceType | None = None
    occupation: OccupationType | None = None
    social_category: CategoryType | None = None
    annual_income_inr: int | None = Field(default=None, ge=0)
    monthly_income_inr: int | None = Field(default=None, ge=0)
    bpl_card: bool | None = None
    owns_cultivable_land: bool | None = None
    land_acres: float | None = Field(default=None, ge=0.0)
    owns_pucca_house: bool | None = None
    is_income_tax_payer: bool | None = None
    is_govt_employee: bool | None = None
    is_epfo_esic_member: bool | None = None
    marital_status: MaritalStatusType | None = None
    pregnant_or_lactating: bool | None = None
    has_girl_child_under_10: bool | None = None
    severe_disability_80_plus: bool | None = None

    @property
    def effective_annual_income(self) -> int | None:
        if self.annual_income_inr is not None:
            return self.annual_income_inr
        if self.monthly_income_inr is not None:
            return self.monthly_income_inr * 12
        return None

    @property
    def effective_monthly_income(self) -> int | None:
        if self.monthly_income_inr is not None:
            return self.monthly_income_inr
        if self.annual_income_inr is not None:
            return self.annual_income_inr // 12
        return None

    def merge_updates(self, updates: dict[str, Any]) -> tuple["CitizenProfile", list[str]]:
        """Return a new profile merging non-null updates plus list of updated fields."""
        data = self.model_dump()
        changed: list[str] = []

        for key, value in updates.items():
            if key not in data or value is None:
                continue
            if key == "state":
                value = normalize_state_name(str(value))
                if value is None:
                    continue
            if data[key] != value:
                data[key] = value
                changed.append(key)

        # Infer cultivable land ownership if acreage is supplied
        if data.get("land_acres") is not None and data["land_acres"] > 0:
            if data.get("owns_cultivable_land") is not True:
                data["owns_cultivable_land"] = True
                if "owns_cultivable_land" not in changed:
                    changed.append("owns_cultivable_land")

        # Keep monthly and annual income synchronized when one is supplied
        if "annual_income_inr" in changed and updates.get("monthly_income_inr") is None:
            data["monthly_income_inr"] = data["annual_income_inr"] // 12
        elif "monthly_income_inr" in changed and updates.get("annual_income_inr") is None:
            data["annual_income_inr"] = data["monthly_income_inr"] * 12

        # Infer gender from maternity or widow status if missing
        if data.get("gender") is None and (
            data.get("pregnant_or_lactating") is True
            or data.get("marital_status") == "widow"
        ):
            data["gender"] = "female"
            changed.append("gender")

        return CitizenProfile.model_validate(data), changed

    def populated_summary(self) -> dict[str, Any]:
        """Return only non-null profile attributes."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class ProfileExtractionResult(BaseModel):
    """Structured extraction output returned by the LLM extractor."""

    intent: UserIntent = "discover_schemes"
    language_code: str | None = None
    target_scheme_query: str | None = None
    profile_updates: CitizenProfile = Field(default_factory=CitizenProfile)


class SchemeRule(BaseModel):
    """Deterministic eligibility constraints for a government scheme."""

    states: list[str] = Field(default_factory=list)
    gender: GenderType | None = None
    min_age: int | None = None
    max_age: int | None = None
    occupations: list[OccupationType] = Field(default_factory=list)
    marital_statuses: list[MaritalStatusType] = Field(default_factory=list)
    rural_only: bool = False
    urban_only: bool = False
    requires_land: bool = False
    max_annual_income: int | None = None
    max_monthly_income: int | None = None
    requires_bpl: bool = False
    requires_bpl_or_deprived: bool = False
    requires_no_pucca_house: bool = False
    life_events: list[str] = Field(default_factory=list)
    has_girl_child_under_10: bool = False
    requires_severe_disability: bool = False
    universal_if_age_gte: int | None = None
    exclude_tax_payer: bool = False
    exclude_govt_employee: bool = False
    exclude_epfo_esic: bool = False


class Scheme(BaseModel):
    """Curated government welfare scheme record."""

    id: str
    name: str
    short_name: str
    ministry: str
    category: str
    level: Literal["central", "state"] = "central"
    states: list[str] = Field(default_factory=list)
    benefit_summary: str
    eligibility_summary: str
    rules: SchemeRule = Field(default_factory=SchemeRule)
    required_documents: list[str] = Field(default_factory=list)
    apply_steps: list[str] = Field(default_factory=list)
    official_url: str
    keywords: list[str] = Field(default_factory=list)


class EligibilityEvaluation(BaseModel):
    """Outcome of evaluating one scheme against a CitizenProfile."""

    scheme: Scheme
    tier: EligibilityTier
    score: float
    met_criteria: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    verification_notes: list[str] = Field(default_factory=list)
    exclusion_reasons: list[str] = Field(default_factory=list)


class UserSession(BaseModel):
    """Persisted user conversation state in SQLite."""

    chat_id: str
    language_code: str = "unknown"
    language_locked: bool = False
    profile: CitizenProfile = Field(default_factory=CitizenProfile)
    last_matched_ids: list[str] = Field(default_factory=list)
    updated_at: str = ""


class AssistantResponse(BaseModel):
    """Final multimodal output from the Yojana Saathi pipeline."""

    transcript: str | None = None
    language_code: str
    display_text: str
    spoken_text: str
    audio_bytes: bytes | None = None
    audio_format: str = "ogg"
    profile: CitizenProfile
    matched_schemes: list[EligibilityEvaluation] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
