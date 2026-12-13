"""Pydantic data models for requests, job postings, analysis, and final brief."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
SalaryPeriod = Literal["annual", "hourly", "monthly", "unknown"]
DataMode = Literal["live_api", "mock_demo", "mixed"]


class HiringRequest(BaseModel):
    """Normalized hiring request from the user."""

    role: str = Field(..., min_length=1, description="Target job title or role")
    location: str = Field(..., min_length=1, description="Target city, state, or country")
    seniority: str = Field(default="Any", description="Optional seniority level")
    work_mode: str = Field(default="Any", description="Optional work mode: Remote, Hybrid, On-site, Any")
    preferred_currency: str = Field(default="USD", description="Preferred currency code (e.g., USD, INR, GBP)")


class ClarificationQA(BaseModel):
    """A single clarification question and the user's answer."""

    question: str
    answer: str


class IntakeEvaluation(BaseModel):
    """Structured evaluation of whether a hiring request is clear enough to search."""

    is_clear: bool
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list, max_length=3)


class SearchQueryStep(BaseModel):
    """Audit record of a single search attempt."""

    attempt: int
    query: str
    location: str
    country: str
    reason: str
    results_count: int = 0


class SearchPlan(BaseModel):
    """Planned search strategy including broadening fallbacks."""

    primary_query: str
    alternative_titles: list[str] = Field(default_factory=list)
    location: str
    country_code: str = "us"
    expanded_locations: list[str] = Field(default_factory=list)
    max_results: int = 50
    rationale: str = ""


class JobPosting(BaseModel):
    """Normalized job posting from Adzuna or test fixtures."""

    posting_id: str
    source: str = "public"
    title: str
    employer: str = "Undisclosed Employer"
    location: str = ""
    description: str = ""
    posted_date: str | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: SalaryPeriod = "unknown"
    normalized_annual_min: float | None = None
    normalized_annual_max: float | None = None
    normalized_currency: str | None = None
    dedup_key: str | None = None


class DemandAnalysis(BaseModel):
    """Demand and volume metrics across unique relevant postings."""

    total_unique_postings: int
    recency_summary: str
    recent_7d_count: int = 0
    recent_30d_count: int = 0
    top_employers: list[dict[str, Any]] = Field(default_factory=list)
    location_distribution: list[dict[str, Any]] = Field(default_factory=list)
    hiring_concentration: str


class CompensationAnalysis(BaseModel):
    """Normalized compensation statistics with explicit assumptions."""

    currency: str
    period: str = "annual"
    disclosed_count: int = 0
    disclosed_percentage: float = 0.0
    min_salary: float | None = None
    max_salary: float | None = None
    median_salary: float | None = None
    p25_salary: float | None = None
    p75_salary: float | None = None
    hourly_converted_count: int = 0
    assumptions: list[str] = Field(default_factory=list)


class SkillStat(BaseModel):
    """Frequency and evidence for a single normalized skill."""

    skill: str
    count: int
    percentage: float
    evidence_count: int


class SkillsAnalysis(BaseModel):
    """Aggregated skill demand across postings."""

    total_postings_analyzed: int
    top_skills: list[SkillStat] = Field(default_factory=list)
    normalization_merges_applied: list[str] = Field(default_factory=list)


class MarketInsight(BaseModel):
    """An evidence-backed market finding with explicit confidence."""

    title: str
    confidence: ConfidenceLevel
    evidence_count: int = Field(..., ge=0)
    explanation: str


class Recommendation(BaseModel):
    """Actionable hiring recommendation for a Customer Success Manager."""

    suggested_title: str
    salary_band: str
    top_skills_for_jd: list[str] = Field(default_factory=list)
    rationale: str


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment."""

    rating: HiringOutlookLabel
    reason: str
    supply_limitation_note: str = (
        "Job postings reflect active employer demand only; they do not directly measure "
        "total available candidate supply or passive talent pool size."
    )


class RunNotes(BaseModel):
    """Full audit trail of the agent execution."""

    run_date: str
    thread_id: str
    original_request: HiringRequest
    analyzed_request: HiringRequest | None = None
    clarification_qa: list[ClarificationQA] = Field(default_factory=list)
    searches_performed: list[SearchQueryStep] = Field(default_factory=list)
    broadening_retries: int = 0
    raw_postings_fetched: int = 0
    unique_postings_analyzed: int = 0
    batches_processed: int = 1
    assumptions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data_mode: DataMode = "live_api"


class TalentMarketBrief(BaseModel):
    """Complete structured output presented to a Joveo CSM / client."""

    summary: str
    hiring_outlook: HiringOutlook
    demand: DemandAnalysis
    compensation: CompensationAnalysis
    skills: SkillsAnalysis
    insights: list[MarketInsight] = Field(default_factory=list)
    recommendations: Recommendation
    run_notes: RunNotes


class LLMNarrativeOutput(BaseModel):
    """Structured narrative fields generated by the LLM from grounded metrics."""

    summary: str = Field(..., description="2-3 sentence executive summary of the market.")
    hiring_outlook_rating: HiringOutlookLabel
    hiring_outlook_reason: str = Field(..., description="One-line reason matching the assessment definition.")
    insights: list[MarketInsight] = Field(default_factory=list, min_length=2, max_length=6)
    suggested_title: str
    salary_band_recommendation: str
    top_skills_for_jd: list[str] = Field(default_factory=list)
    recommendation_rationale: str

