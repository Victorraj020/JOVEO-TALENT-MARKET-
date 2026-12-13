"""LangGraph StateGraph for the Joveo Talent Market Scout Agent."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send, interrupt

from scout.analysis import (
    analyze_batch,
    compute_confidence,
    deduplicate_postings,
    filter_relevant_postings,
    format_currency,
    merge_batch_results,
    split_into_batches,
)
from scout.config import Settings, get_settings
from scout.jobs_api import AdzunaClient, infer_country_code
from scout.llm import LLMConfigError, get_llm, invoke_structured_with_retry
from scout.logging_utils import get_logger
from scout.models import (
    ClarificationQA,
    CompensationAnalysis,
    DemandAnalysis,
    HiringOutlook,
    HiringRequest,
    IntakeEvaluation,
    JobPosting,
    LLMNarrativeOutput,
    MarketInsight,
    Recommendation,
    RunNotes,
    SearchPlan,
    SearchQueryStep,
    SkillsAnalysis,
    TalentMarketBrief,
)
from scout.prompts import (
    BRIEF_SYNTHESIS_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    JOB_FETCH_TOOL_SYSTEM_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
)
from scout.renderer import render_brief_json, render_brief_markdown
from scout.state import ScoutState
from scout.tools import bind_jobs_tool, search_job_postings, set_jobs_client_override

logger = get_logger(__name__)

GENERIC_ROLES = {
    "engineer",
    "developer",
    "manager",
    "analyst",
    "consultant",
    "specialist",
    "associate",
    "lead",
    "director",
    "intern",
    "architect",
}

VAGUE_LOCATIONS = {"anywhere", "global", "world", "earth", "any", "remote", "tbd", "unknown", ""}

BROAD_REGIONS = {"texas", "california", "usa", "united states", "india", "uk", "united kingdom", "europe", "canada"}


def _deterministic_intake_check(role: str, location: str) -> IntakeEvaluation:
    """Fast, deterministic intake check for clear vs ambiguous hiring requests."""
    role_clean = role.strip()
    loc_clean = location.strip()
    reasons: list[str] = []
    questions: list[str] = []

    role_tokens = [t.lower() for t in role_clean.split() if t.strip()]
    if not role_clean or len(role_tokens) == 0:
        reasons.append("Job role is missing.")
        questions.append("What specific job role or title are you hiring for (e.g., Data Analyst, Backend Engineer)?")
    elif len(role_tokens) == 1 and role_tokens[0] in GENERIC_ROLES:
        reasons.append(f"Role '{role_clean}' is too generic without a specialization or discipline.")
        questions.append(
            f"What specialization or discipline of {role_clean} do you need (e.g., Software, Data, ML, Mechanical, Cloud)?"
        )

    loc_lower = loc_clean.lower()
    if loc_lower in VAGUE_LOCATIONS:
        reasons.append(f"Location '{location}' is too vague to target a specific hiring market.")
        questions.append("Which target city, metro area, or country should the search focus on?")
    elif loc_lower in BROAD_REGIONS and len(role_tokens) == 1 and role_tokens[0] in GENERIC_ROLES:
        reasons.append(f"Location '{location}' is a large region paired with a generic role.")
        questions.append(f"Which specific city or metro area in {loc_clean} (or state-wide remote) are you targeting?")

    if reasons and len(questions) < 3:
        questions.append("What seniority level and work mode (Remote, Hybrid, On-site) do you prefer?")

    return IntakeEvaluation(
        is_clear=len(reasons) == 0,
        ambiguity_reasons=reasons,
        clarification_questions=questions[:3],
    )


def _build_default_search_plan(
    role: str,
    location: str,
    seniority: str,
    work_mode: str,
    default_country: str,
    max_results: int,
) -> SearchPlan:
    """Build a deterministic search plan with broadening fallbacks."""
    country = infer_country_code(location, default_country=default_country)
    query_parts = [role.strip()]
    if seniority and seniority.lower() not in {"any", "unspecified", ""}:
        if seniority.lower() not in role.lower():
            query_parts.insert(0, seniority.strip())

    primary_query = " ".join(query_parts).strip()
    role_lower = role.lower()

    alt_titles: list[str] = []
    if "data analyst" in role_lower:
        alt_titles = ["Business Intelligence Analyst", "Analytics Specialist"]
    elif "machine learning" in role_lower or "ml engineer" in role_lower:
        alt_titles = ["AI Engineer", "Data Scientist"]
    elif "software engineer" in role_lower or "backend" in role_lower:
        alt_titles = ["Software Developer", "Application Engineer"]
    else:
        alt_titles = [f"{role.strip()} Specialist", f"Senior {role.strip()}"]

    expanded_locs: list[str] = []
    if "," in location:
        expanded_locs.append(location.split(",")[-1].strip())
    country_names = {"in": "India", "us": "United States", "gb": "United Kingdom", "ca": "Canada", "au": "Australia"}
    if country in country_names and country_names[country].lower() not in location.lower():
        expanded_locs.append(country_names[country])
    if not expanded_locs:
        expanded_locs.append("")  # Country-wide Adzuna search without 'where' filter

    return SearchPlan(
        primary_query=primary_query,
        alternative_titles=alt_titles,
        location=location.strip(),
        country_code=country,
        expanded_locations=expanded_locs,
        max_results=max_results,
        rationale="Primary search targets exact role and location; Retry 1 adds related titles; Retry 2 expands geography.",
    )


def _deterministic_narrative(
    req: HiringRequest,
    demand: DemandAnalysis,
    comp: CompensationAnalysis,
    skills: SkillsAnalysis,
    warnings: list[str],
) -> LLMNarrativeOutput:
    """Grounded deterministic fallback narrative when LLM is unavailable or fails."""
    n = demand.total_unique_postings
    top_emp = demand.top_employers[0]["employer"] if demand.top_employers else "undisclosed employers"
    top_skills_names = [s.skill for s in skills.top_skills[:5]]

    if comp.disclosed_count > 0 and comp.median_salary is not None:
        med_str = format_currency(comp.median_salary, comp.currency)
        p25_str = format_currency(comp.p25_salary, comp.currency)
        p75_str = format_currency(comp.p75_salary, comp.currency)
        comp_sentence = (
            f"Disclosed annual compensation ({comp.disclosed_count} postings) centers around a median of {med_str} "
            f"(middle 50%: {p25_str}–{p75_str})."
        )
        salary_band = f"{p25_str} – {p75_str} {comp.currency}/year (median {med_str})"
    else:
        comp_sentence = "Salary disclosure was absent across fetched postings, limiting compensation benchmarking."
        salary_band = "Insufficient disclosed salary data; benchmark against internal bands."

    summary = (
        f"Analysis of {n} unique {req.role} postings in {req.location} shows active hiring led by {top_emp}. "
        f"{comp_sentence} "
        f"Top requested capabilities include {', '.join(top_skills_names[:3]) if top_skills_names else 'domain-specific technical skills'}."
    )

    employer_n = len(demand.top_employers)
    if n >= 40:
        rating: Literal["Favourable", "Competitive", "Hard to fill"] = "Hard to fill"
        reason = (
            f"High active employer demand ({n} unique postings) means many teams are chasing the same "
            f"{req.role} profile; expect longer time-to-hire or premium pay."
        )
    elif n >= 12:
        rating = "Competitive"
        reason = (
            f"Multiple employers are posting for this profile ({n} unique postings"
            f"{f' across {employer_n} named employers' if employer_n else ''}); pay and ad quality matter."
        )
    else:
        rating = "Favourable"
        reason = (
            f"Active posting volume is limited ({n} unique postings) in this search slice, so competing "
            "employer demand appears lighter. This is demand-side evidence only, not candidate-supply data."
        )

    insights = [
        MarketInsight(
            title="Active Posting Volume & Recency",
            confidence=compute_confidence(n),
            evidence_count=n,
            explanation=demand.recency_summary,
        ),
        MarketInsight(
            title="Employer Hiring Concentration",
            confidence=compute_confidence(n),
            evidence_count=n,
            explanation=demand.hiring_concentration,
        ),
        MarketInsight(
            title="Compensation Transparency",
            confidence=compute_confidence(comp.disclosed_count, is_compensation=True),
            evidence_count=comp.disclosed_count,
            explanation=(
                f"{comp.disclosed_count} of {n} postings ({comp.disclosed_percentage}%) disclosed salary details."
            ),
        ),
    ]
    if skills.top_skills:
        top_s = skills.top_skills[0]
        insights.append(
            MarketInsight(
                title=f"Core Skill Demand: {top_s.skill}",
                confidence=compute_confidence(top_s.evidence_count),
                evidence_count=top_s.evidence_count,
                explanation=f"{top_s.skill} appeared in {top_s.count} of {n} postings ({top_s.percentage}%).",
            )
        )

    if warnings:
        insights.append(
            MarketInsight(
                title="Data Coverage & Search Scope Caveat",
                confidence="Low",
                evidence_count=n,
                explanation=warnings[0],
            )
        )

    return LLMNarrativeOutput(
        summary=summary,
        hiring_outlook_rating=rating,
        hiring_outlook_reason=reason,
        insights=insights[:5],
        suggested_title=req.role if req.seniority.lower() in {"any", ""} else f"{req.seniority} {req.role}",
        salary_band_recommendation=salary_band,
        top_skills_for_jd=top_skills_names,
        recommendation_rationale=(
            f"Aligning the job title and highlighting {', '.join(top_skills_names[:3]) or 'core skills'} "
            "matches the highest-frequency employer requirements observed."
        ),
    )


def build_scout_graph(
    checkpointer: MemorySaver | None = None,
    llm: BaseChatModel | None = None,
    jobs_client: AdzunaClient | None = None,
    settings: Settings | None = None,
    store: BaseStore | None = None,
):
    """Build and compile the LangGraph StateGraph for the Talent Market Scout Agent."""
    cfg = settings or get_settings()
    saver = checkpointer or MemorySaver()
    mem_store = store or InMemoryStore()
    if jobs_client is not None:
        set_jobs_client_override(jobs_client)

    def _resolve_llm() -> BaseChatModel | None:
        if llm is not None:
            return llm
        try:
            return get_llm(cfg)
        except LLMConfigError:
            return None

    # 1. Node: Intake and Validation (with Long-Term Store for user preferences)
    def intake_and_validate(state: ScoutState, store: BaseStore) -> dict[str, Any]:
        req_dict = state.get("original_request") or {}
        user_id = str(state.get("user_id") or "default-user").strip()
        role = str(state.get("role") or req_dict.get("role") or "").strip()
        location = str(state.get("location") or req_dict.get("location") or "").strip()
        seniority = str(state.get("seniority") or req_dict.get("seniority") or "Any").strip()
        work_mode = str(state.get("work_mode") or req_dict.get("work_mode") or "Any").strip()

        raw_currency = str(
            state.get("preferred_currency") or req_dict.get("preferred_currency") or ""
        ).strip().upper()
        # Long-term memory: recall saved preferred_currency if not explicitly provided
        saved_item = store.get(("user_prefs", user_id), "defaults")
        if not raw_currency or raw_currency == "AUTO":
            preferred_currency = (
                str(saved_item.value.get("preferred_currency", "USD")).upper()
                if saved_item and isinstance(saved_item.value, dict)
                else "USD"
            )
        else:
            preferred_currency = raw_currency

        # Persist user preferences across runs
        store.put(
            ("user_prefs", user_id),
            "defaults",
            {
                "preferred_currency": preferred_currency,
                "seniority": seniority,
                "work_mode": work_mode,
            },
        )

        det_eval = _deterministic_intake_check(role, location)
        eval_result = det_eval

        active_llm = _resolve_llm()
        if det_eval.is_clear and active_llm is not None:
            try:
                llm_eval = invoke_structured_with_retry(
                    active_llm,
                    IntakeEvaluation,
                    [
                        SystemMessage(content=INTAKE_SYSTEM_PROMPT),
                        HumanMessage(
                            content=(
                                f"Role: {role}\nLocation: {location}\n"
                                f"Seniority: {seniority}\nWork Mode: {work_mode}\n"
                                f"Preferred Currency: {preferred_currency}"
                            )
                        ),
                    ],
                )
                eval_result = llm_eval
            except Exception as exc:
                logger.warning("LLM intake check failed; using deterministic check", extra={"extra_fields": {"error": str(exc)}})

        logger.info(
            "Intake validation complete",
            extra={"extra_fields": {"is_clear": eval_result.is_clear, "role": role, "location": location}},
        )
        return {
            "role": role,
            "location": location,
            "seniority": seniority,
            "work_mode": work_mode,
            "preferred_currency": preferred_currency,
            "original_request": {
                "role": role,
                "location": location,
                "seniority": seniority,
                "work_mode": work_mode,
                "preferred_currency": preferred_currency,
            },
            "needs_clarification": not eval_result.is_clear,
            "ambiguity_reasons": eval_result.ambiguity_reasons,
            "clarification_questions": eval_result.clarification_questions[:3],
            "retry_count": 0,
            "search_attempts": [],
            "raw_postings": [],
            "errors": list(state.get("errors") or []),
            "warnings": list(state.get("warnings") or []),
            "assumptions": list(state.get("assumptions") or []),
            "missing_information": list(state.get("missing_information") or []),
            "status": "clarification_needed" if not eval_result.is_clear else "planning_search",
        }

    # Conditional Edge A
    def route_after_intake(state: ScoutState) -> Literal["clarify_request", "plan_search"]:
        if state.get("needs_clarification"):
            return "clarify_request"
        return "plan_search"

    # 2. Node: Clarification (Human-in-the-Loop interrupt)
    def clarify_request(state: ScoutState) -> dict[str, Any]:
        questions = state.get("clarification_questions") or [
            "Could you clarify the specific job role and target city?"
        ]
        reasons = state.get("ambiguity_reasons") or []

        # Pause LangGraph execution and wait for Command(resume=...)
        resume_payload = interrupt(
            {
                "type": "clarification_request",
                "questions": questions,
                "ambiguity_reasons": reasons,
                "original_request": state.get("original_request", {}),
            }
        )

        # Parse resume payload (supports dict of answers, list of strings, or single string)
        qa_pairs: list[dict[str, str]] = []
        role = state.get("role", "")
        location = state.get("location", "")
        seniority = state.get("seniority", "Any")
        work_mode = state.get("work_mode", "Any")
        warnings = list(state.get("warnings") or [])
        missing_info = list(state.get("missing_information") or [])

        answers_list: list[str] = []
        if isinstance(resume_payload, dict):
            if "answers" in resume_payload and isinstance(resume_payload["answers"], list):
                answers_list = [str(a).strip() for a in resume_payload["answers"]]
            else:
                for q in questions:
                    answers_list.append(str(resume_payload.get(q, "")).strip())
            if resume_payload.get("role"):
                role = str(resume_payload["role"]).strip()
            if resume_payload.get("location"):
                location = str(resume_payload["location"]).strip()
            if resume_payload.get("seniority"):
                seniority = str(resume_payload["seniority"]).strip()
            if resume_payload.get("work_mode"):
                work_mode = str(resume_payload["work_mode"]).strip()
        elif isinstance(resume_payload, list):
            answers_list = [str(a).strip() for a in resume_payload]
        else:
            answers_list = [str(resume_payload).strip()]

        vague_tokens = {"", "any", "anything", "not sure", "idk", "whatever", "n/a", "none"}
        for idx, q in enumerate(questions):
            ans = answers_list[idx] if idx < len(answers_list) else ""
            qa_pairs.append({"question": q, "answer": ans or "(no answer provided)"})
            if ans.lower() in vague_tokens:
                missing_info.append(f"Vague or empty clarification answer for: '{q}'")
                continue

            q_low = q.lower()
            if any(k in q_low for k in ("specialization", "discipline", "role", "title")):
                if role.lower() in ans.lower():
                    role = ans
                else:
                    role = f"{ans} {role}".strip()
            elif any(k in q_low for k in ("city", "metro", "location", "where")):
                location = ans
            elif "seniority" in q_low or "work mode" in q_low:
                for wm in ("remote", "hybrid", "on-site", "onsite"):
                    if wm in ans.lower():
                        work_mode = "On-site" if wm == "onsite" else wm.title()
                for sen in ("intern", "junior", "mid", "senior", "lead", "principal"):
                    if sen in ans.lower():
                        seniority = sen.title()

        if missing_info:
            warnings.append(
                "Some clarification answers were vague; search proceeded with available parameters."
            )

        return {
            "role": role,
            "location": location,
            "seniority": seniority,
            "work_mode": work_mode,
            "needs_clarification": False,
            "clarification_answers": qa_pairs,
            "warnings": warnings,
            "missing_information": missing_info,
            "status": "planning_search",
        }

    # 3. Node: Search Planning
    def plan_search(state: ScoutState) -> dict[str, Any]:
        role = state.get("role", "")
        location = state.get("location", "")
        seniority = state.get("seniority", "Any")
        work_mode = state.get("work_mode", "Any")

        plan = _build_default_search_plan(
            role=role,
            location=location,
            seniority=seniority,
            work_mode=work_mode,
            default_country=cfg.adzuna_default_country,
            max_results=cfg.max_results_per_search,
        )

        active_llm = _resolve_llm()
        if active_llm is not None:
            try:
                llm_plan = invoke_structured_with_retry(
                    active_llm,
                    SearchPlan,
                    [
                        SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT),
                        HumanMessage(
                            content=(
                                f"Role: {role}\nLocation: {location}\n"
                                f"Seniority: {seniority}\nWork Mode: {work_mode}\n"
                                f"Max Results: {cfg.max_results_per_search}"
                            )
                        ),
                    ],
                )
                if llm_plan.primary_query:
                    llm_plan.max_results = cfg.max_results_per_search
                    plan = llm_plan
            except Exception as exc:
                logger.warning("LLM search planning failed; using default plan", extra={"extra_fields": {"error": str(exc)}})

        return {
            "search_plan": plan.model_dump(),
            "status": "fetching_jobs",
        }

    # 3b. Node: Optional Second HITL Pause — Search Plan Approval / Edit
    def route_after_plan(state: ScoutState) -> Literal["approve_search_plan", "fetch_jobs"]:
        if state.get("require_plan_approval"):
            return "approve_search_plan"
        return "fetch_jobs"

    def approve_search_plan(state: ScoutState) -> dict[str, Any]:
        plan_dict = dict(state.get("search_plan") or {})
        resume_payload = interrupt(
            {
                "type": "plan_approval",
                "search_plan": plan_dict,
            }
        )
        if isinstance(resume_payload, dict):
            if resume_payload.get("primary_query"):
                plan_dict["primary_query"] = str(resume_payload["primary_query"]).strip()
            if "location" in resume_payload and resume_payload["location"] is not None:
                plan_dict["location"] = str(resume_payload["location"]).strip()
            if isinstance(resume_payload.get("alternative_titles"), list):
                plan_dict["alternative_titles"] = [
                    str(t).strip() for t in resume_payload["alternative_titles"] if str(t).strip()
                ]
        return {
            "search_plan": plan_dict,
            "status": "fetching_jobs",
        }

    # 4. Node: Job Fetching (uses LangChain @tool bound to LLM)
    def fetch_jobs(state: ScoutState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state["search_plan"])
        retry_count = int(state.get("retry_count") or 0)
        attempts = list(state.get("search_attempts") or [])
        raw_postings = list(state.get("raw_postings") or [])
        errors = list(state.get("errors") or [])
        warnings = list(state.get("warnings") or [])

        # Determine query/location for current attempt
        if retry_count == 0:
            query = plan.primary_query
            location = plan.location
            reason = "Initial targeted search"
        elif retry_count == 1:
            query = plan.alternative_titles[0] if plan.alternative_titles else plan.primary_query
            location = plan.location
            reason = "Retry 1: Added alternative job title to broaden relevant supply"
        else:
            query = plan.primary_query
            location = plan.expanded_locations[0] if plan.expanded_locations else ""
            reason = "Retry 2: Expanded geographical scope"

        tool_args = {
            "query": query,
            "location": location,
            "country_code": plan.country_code,
            "max_results": plan.max_results,
        }

        tool_output_json: str | None = None
        active_llm = _resolve_llm()
        if active_llm is not None:
            try:
                llm_with_tools = bind_jobs_tool(active_llm)
                ai_msg = llm_with_tools.invoke(
                    [
                        SystemMessage(content=JOB_FETCH_TOOL_SYSTEM_PROMPT),
                        HumanMessage(content=f"Fetch jobs using search_adzuna_jobs with args: {json.dumps(tool_args)}"),
                    ]
                )
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                for tc in tool_calls:
                    if tc.get("name") in {"search_job_postings", "search_adzuna_jobs"}:
                        called_args = dict(tc.get("args") or {})
                        called_args.setdefault("query", query)
                        called_args.setdefault("location", location)
                        called_args.setdefault("country_code", plan.country_code)
                        called_args.setdefault("max_results", plan.max_results)
                        tool_output_json = search_job_postings.invoke(called_args)
                        _ = ToolMessage(content=tool_output_json, tool_call_id=tc.get("id", "call_1"))
                        break
            except Exception as exc:
                logger.warning("Tool-bound LLM invocation failed; invoking @tool directly", extra={"extra_fields": {"error": str(exc)}})

        if tool_output_json is None:
            tool_output_json = search_job_postings.invoke(tool_args)

        parsed = json.loads(tool_output_json)
        if not parsed.get("ok") and parsed.get("error"):
            errors.append(f"Search attempt {retry_count + 1} error: {parsed['error']}")

        new_models = [JobPosting.model_validate(d) for d in (parsed.get("postings") or [])]
        relevant = filter_relevant_postings(
            new_models,
            query=query,
            location=location,
            relax_location=retry_count >= 2,
        )
        if new_models and len(relevant) < len(new_models):
            warnings.append(
                f"Search attempt {retry_count + 1}: kept {len(relevant)}/{len(new_models)} "
                "postings after relevance filtering."
            )
        fetched_count = len(relevant)
        if fetched_count == 0 and parsed.get("ok"):
            warnings.append(f"Search attempt {retry_count + 1} ('{query}' in '{location}') returned 0 relevant postings.")
        raw_postings.extend([p.model_dump() for p in relevant])

        attempts.append(
            SearchQueryStep(
                attempt=retry_count + 1,
                query=query,
                location=location or f"{plan.country_code.upper()} (country-wide)",
                country=plan.country_code,
                reason=reason,
                results_count=fetched_count,
            ).model_dump()
        )

        return {
            "raw_postings": raw_postings,
            "search_attempts": attempts,
            "errors": errors,
            "warnings": warnings,
            "status": "deduplicating",
        }

    # 5. Node: Deduplication
    def deduplicate_node(state: ScoutState) -> dict[str, Any]:
        raw_dicts = state.get("raw_postings") or []
        postings = [JobPosting.model_validate(d) for d in raw_dicts]
        unique, removed = deduplicate_postings(postings)
        assumptions = list(state.get("assumptions") or [])
        warnings = list(state.get("warnings") or [])
        if removed > 0:
            assumptions.append(f"Removed {removed} duplicate posting(s) across search results.")
        public_sources = {"remotive", "jobicy", "remoteok", "himalayas", "arbeitnow"}
        if unique and any(p.source in public_sources for p in unique):
            note = (
                "Live results come from no-login public boards (Remotive, Jobicy, RemoteOK, "
                "Himalayas, Arbeitnow). Coverage is predominantly remote/global, not a single local classifieds market."
            )
            if note not in warnings:
                warnings.append(note)

        return {
            "deduplicated_postings": [p.model_dump() for p in unique],
            "assumptions": assumptions,
            "warnings": warnings,
            "status": "evaluating_sufficiency",
        }

    # 6. Node: Search Sufficiency Evaluation
    def evaluate_sufficiency(state: ScoutState) -> dict[str, Any]:
        unique_count = len(state.get("deduplicated_postings") or [])
        retry_count = int(state.get("retry_count") or 0)
        sufficient = unique_count >= cfg.min_relevant_postings
        warnings = list(state.get("warnings") or [])

        if not sufficient and retry_count >= cfg.max_broadening_retries:
            warnings.append(
                f"Search retries exhausted ({cfg.max_broadening_retries}/{cfg.max_broadening_retries}); "
                f"proceeding with {unique_count} available unique posting(s)."
            )

        return {
            "is_search_sufficient": sufficient,
            "warnings": warnings,
        }

    # Conditional Edge B
    def route_after_sufficiency(state: ScoutState) -> Literal["broaden_search", "dispatch_batches"]:
        if state.get("is_search_sufficient"):
            return "dispatch_batches"
        retry_count = int(state.get("retry_count") or 0)
        if retry_count < cfg.max_broadening_retries:
            return "broaden_search"
        return "dispatch_batches"

    # 7. Node: Search Broadening
    def broaden_search(state: ScoutState) -> dict[str, Any]:
        next_retry = int(state.get("retry_count") or 0) + 1
        return {
            "retry_count": next_retry,
            "status": f"broadening_search_retry_{next_retry}",
        }

    # 8a. Node: Dispatch Batches (splits >200 postings for parallel Send)
    def dispatch_batches(state: ScoutState) -> dict[str, Any]:
        unique_dicts = state.get("deduplicated_postings") or []
        postings = [JobPosting.model_validate(d) for d in unique_dicts]
        batches = split_into_batches(
            postings,
            batch_size=cfg.batch_size,
            split_threshold=cfg.batch_split_threshold,
        )
        return {
            "analysis_batches": [[p.model_dump() for p in b] for b in batches],
            "batches_processed": max(1, len(batches)),
            "status": "analyzing_batches",
        }

    def fan_out_batches(state: ScoutState) -> list[Send] | str:
        batches = state.get("analysis_batches") or []
        target_currency = state.get("preferred_currency") or "USD"
        if not batches:
            return "merge_batches"
        return [
            Send("analyze_batch_worker", {"batch": b, "preferred_currency": target_currency})
            for b in batches
        ]

    # 8b. Worker Node: Parallel Batch Analysis via Send
    def analyze_batch_worker(worker_state: dict[str, Any]) -> dict[str, Any]:
        batch_dicts = worker_state.get("batch") or []
        target_currency = worker_state.get("preferred_currency") or "USD"
        postings = [JobPosting.model_validate(d) for d in batch_dicts]
        batch_out = analyze_batch(postings, target_currency=target_currency)
        return {"batch_results": [batch_out]}

    # 8c. Node: Merge Parallel Batch Results
    def merge_batches(state: ScoutState) -> dict[str, Any]:
        target_currency = state.get("preferred_currency") or "USD"
        batch_outputs = state.get("batch_results") or []
        demand, comp, skills = merge_batch_results(batch_outputs, target_currency=target_currency)

        total_postings = demand.total_unique_postings
        batches_processed = int(state.get("batches_processed") or 1)
        assumptions = list(state.get("assumptions") or [])
        for a in comp.assumptions:
            if a not in assumptions:
                assumptions.append(a)
        if batches_processed > 1:
            assumptions.append(
                f"Dataset exceeded {cfg.batch_split_threshold} postings ({total_postings} total); "
                f"processed in {batches_processed} parallel batches via LangGraph Send."
            )

        return {
            "demand_analysis": demand.model_dump(),
            "compensation_analysis": comp.model_dump(),
            "skills_analysis": skills.model_dump(),
            "assumptions": assumptions,
            "status": "generating_brief",
        }

    # 9. Node: Structured Brief Generation
    def generate_brief(state: ScoutState) -> dict[str, Any]:
        original = HiringRequest.model_validate(state["original_request"])
        req = HiringRequest(
            role=str(state.get("role") or original.role),
            location=str(state.get("location") or original.location),
            seniority=str(state.get("seniority") or original.seniority),
            work_mode=str(state.get("work_mode") or original.work_mode),
            preferred_currency=str(state.get("preferred_currency") or original.preferred_currency),
        )
        demand = DemandAnalysis.model_validate(state["demand_analysis"])
        comp = CompensationAnalysis.model_validate(state["compensation_analysis"])
        skills = SkillsAnalysis.model_validate(state["skills_analysis"])
        warnings = list(state.get("warnings") or [])

        narrative = _deterministic_narrative(req, demand, comp, skills, warnings)
        active_llm = _resolve_llm()
        if active_llm is not None:
            try:
                grounded_context = {
                    "request": req.model_dump(),
                    "demand": demand.model_dump(),
                    "compensation": comp.model_dump(),
                    "skills": skills.model_dump(),
                    "warnings": warnings,
                }
                llm_narrative = invoke_structured_with_retry(
                    active_llm,
                    LLMNarrativeOutput,
                    [
                        SystemMessage(content=BRIEF_SYNTHESIS_SYSTEM_PROMPT),
                        HumanMessage(content=f"Grounded metrics JSON:\n{json.dumps(grounded_context, indent=2)}"),
                    ],
                )
                # Enforce deterministic confidence thresholds on insights
                for ins in llm_narrative.insights:
                    is_comp = "salary" in ins.title.lower() or "comp" in ins.title.lower()
                    ins.confidence = compute_confidence(ins.evidence_count, is_compensation=is_comp)
                narrative = llm_narrative
            except Exception as exc:
                logger.warning("LLM brief generation failed; using deterministic brief", extra={"extra_fields": {"error": str(exc)}})
                warnings.append(f"LLM synthesis fallback used due to error: {exc}")

        qa_models = [ClarificationQA.model_validate(q) for q in (state.get("clarification_answers") or [])]
        search_models = [SearchQueryStep.model_validate(s) for s in (state.get("search_attempts") or [])]

        run_notes = RunNotes(
            run_date=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            thread_id=str(state.get("thread_id") or "default-thread"),
            original_request=original,
            analyzed_request=req,
            clarification_qa=qa_models,
            searches_performed=search_models,
            broadening_retries=int(state.get("retry_count") or 0),
            raw_postings_fetched=len(state.get("raw_postings") or []),
            unique_postings_analyzed=demand.total_unique_postings,
            batches_processed=int(state.get("batches_processed") or 1),
            assumptions=list(state.get("assumptions") or []),
            missing_information=list(state.get("missing_information") or []),
            errors=list(state.get("errors") or []),
            warnings=warnings,
            data_mode=state.get("data_mode") or "live_api",  # type: ignore[arg-type]
        )

        brief = TalentMarketBrief(
            summary=narrative.summary,
            hiring_outlook=HiringOutlook(
                rating=narrative.hiring_outlook_rating,
                reason=narrative.hiring_outlook_reason,
            ),
            demand=demand,
            compensation=comp,
            skills=skills,
            insights=narrative.insights,
            recommendations=Recommendation(
                suggested_title=narrative.suggested_title,
                salary_band=narrative.salary_band_recommendation,
                top_skills_for_jd=narrative.top_skills_for_jd,
                rationale=narrative.recommendation_rationale,
            ),
            run_notes=run_notes,
        )

        return {
            "market_brief": brief.model_dump(),
            "warnings": warnings,
            "status": "finalizing",
        }

    # 10. Node: Finalization
    def finalize_output(state: ScoutState) -> dict[str, Any]:
        brief = TalentMarketBrief.model_validate(state["market_brief"])
        md_out = render_brief_markdown(brief)
        json_out = render_brief_json(brief)
        return {
            "markdown_output": md_out,
            "json_output": json_out,
            "status": "completed",
        }

    # Assemble StateGraph
    builder = StateGraph(ScoutState)
    builder.add_node("intake_and_validate", intake_and_validate)
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_search_plan", approve_search_plan)
    builder.add_node("fetch_jobs", fetch_jobs)
    builder.add_node("deduplicate_postings", deduplicate_node)
    builder.add_node("evaluate_sufficiency", evaluate_sufficiency)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("dispatch_batches", dispatch_batches)
    builder.add_node("analyze_batch_worker", analyze_batch_worker)
    builder.add_node("merge_batches", merge_batches)
    builder.add_node("generate_brief", generate_brief)
    builder.add_node("finalize_output", finalize_output)

    builder.add_edge(START, "intake_and_validate")
    builder.add_conditional_edges(
        "intake_and_validate",
        route_after_intake,
        {
            "clarify_request": "clarify_request",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_request", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {
            "approve_search_plan": "approve_search_plan",
            "fetch_jobs": "fetch_jobs",
        },
    )
    builder.add_edge("approve_search_plan", "fetch_jobs")
    builder.add_edge("fetch_jobs", "deduplicate_postings")
    builder.add_edge("deduplicate_postings", "evaluate_sufficiency")
    builder.add_conditional_edges(
        "evaluate_sufficiency",
        route_after_sufficiency,
        {
            "broaden_search": "broaden_search",
            "dispatch_batches": "dispatch_batches",
        },
    )
    builder.add_edge("broaden_search", "fetch_jobs")
    builder.add_conditional_edges("dispatch_batches", fan_out_batches, ["analyze_batch_worker", "merge_batches"])
    builder.add_edge("analyze_batch_worker", "merge_batches")
    builder.add_edge("merge_batches", "generate_brief")
    builder.add_edge("generate_brief", "finalize_output")
    builder.add_edge("finalize_output", END)

    return builder.compile(checkpointer=saver, store=mem_store)

