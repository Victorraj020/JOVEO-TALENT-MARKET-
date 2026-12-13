"""Typed LangGraph state schema for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    """Typed state passed through all LangGraph nodes."""

    # Execution & thread metadata
    thread_id: str
    user_id: str
    require_plan_approval: bool
    status: str
    data_mode: str  # "live_api" | "mock_demo" | "mixed"

    # Original & normalized hiring request
    original_request: dict[str, Any]
    role: str
    location: str
    seniority: str
    work_mode: str
    preferred_currency: str

    # Intake & HITL clarification
    needs_clarification: bool
    ambiguity_reasons: list[str]
    clarification_questions: list[str]
    clarification_answers: list[dict[str, str]]

    # Search planning & execution
    search_plan: dict[str, Any]
    search_attempts: list[dict[str, Any]]
    retry_count: int
    is_search_sufficient: bool

    # Postings & batching
    raw_postings: list[dict[str, Any]]
    deduplicated_postings: list[dict[str, Any]]
    analysis_batches: list[list[dict[str, Any]]]
    batch_results: Annotated[list[dict[str, Any]], operator.add]
    batches_processed: int

    # Grounded quantitative analysis
    demand_analysis: dict[str, Any]
    compensation_analysis: dict[str, Any]
    skills_analysis: dict[str, Any]

    # Final structured brief & rendered outputs
    market_brief: dict[str, Any]
    markdown_output: str
    json_output: str

    # Audit trail & diagnostics
    assumptions: list[str]
    missing_information: list[str]
    errors: list[str]
    warnings: list[str]

