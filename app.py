"""Streamlit UI for the Joveo Talent Market Scout Agent."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

# Ensure src/ is importable when running `streamlit run app.py`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scout.analysis import format_currency
from scout.config import get_settings
from scout.graph import build_scout_graph
from scout.models import TalentMarketBrief

st.set_page_config(
    page_title="Joveo Talent Market Scout",
    page_icon="🧭",
    layout="wide",
)


@st.cache_resource
def get_shared_checkpointer() -> MemorySaver:
    """Persist MemorySaver across Streamlit reruns so thread checkpoints survive pause/resume."""
    return MemorySaver()


def get_graph():
    """Return compiled LangGraph StateGraph backed by the shared MemorySaver."""
    return build_scout_graph(checkpointer=get_shared_checkpointer())


def init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"scout-{uuid.uuid4().hex[:8]}"
    if "run_status" not in st.session_state:
        st.session_state.run_status = "idle"  # idle | clarification | completed | error
    if "interrupt_payload" not in st.session_state:
        st.session_state.interrupt_payload = None
    if "final_state" not in st.session_state:
        st.session_state.final_state = None
    if "error_message" not in st.session_state:
        st.session_state.error_message = None


def reset_run() -> None:
    st.session_state.thread_id = f"scout-{uuid.uuid4().hex[:8]}"
    st.session_state.run_status = "idle"
    st.session_state.interrupt_payload = None
    st.session_state.final_state = None
    st.session_state.error_message = None


def _handle_graph_result(graph, config: dict, result: dict) -> None:
    """Inspect graph state after invoke/resume to detect interrupt vs completion."""
    if "__interrupt__" in result and result["__interrupt__"]:
        intr = result["__interrupt__"][0]
        payload = getattr(intr, "value", intr)
        st.session_state.interrupt_payload = payload
        st.session_state.run_status = "clarification"
        return

    snapshot = graph.get_state(config)
    if snapshot and snapshot.next:
        # Graph is still paused at a node
        st.session_state.run_status = "clarification"
        return

    st.session_state.final_state = result
    st.session_state.interrupt_payload = None
    st.session_state.run_status = "completed"


def main() -> None:
    init_session_state()
    settings = get_settings()

    st.title("Joveo Talent Market Scout Agent")
    st.caption(
        "Evidence-backed talent market intelligence powered by LangGraph, LangChain Tool Calling, and Adzuna Jobs API"
    )

    with st.sidebar:
        st.header("Configuration Status")
        if settings.has_adzuna_credentials and settings.jobs_provider != "free_public":
            st.success("Jobs API: Adzuna (Configured)")
        elif settings.jobs_provider in ("auto", "free_public"):
            st.info("Jobs API: Free Public (Remotive + Arbeitnow — no key or card needed)")
        else:
            st.error("Adzuna API: Missing `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` in `.env`")

        if settings.has_llm_credentials:
            st.success(f"LLM Provider: `{settings.llm_provider}` configured")
        else:
            st.warning(
                f"LLM Provider (`{settings.llm_provider}`): No API key found. "
                "Deterministic fallback will be used for planning/narrative."
            )

        st.divider()
        st.write(f"**Active Thread ID:** `{st.session_state.thread_id}`")
        st.write(f"**Agent Status:** `{st.session_state.run_status}`")
        if st.button("New Search / Reset Thread", use_container_width=True):
            reset_run()
            st.rerun()

    # Input Form
    with st.form("hiring_request_form"):
        col1, col2 = st.columns(2)
        with col1:
            role = st.text_input("Job Role *", placeholder="e.g., Data Analyst, Machine Learning Engineer")
            seniority = st.selectbox(
                "Seniority",
                ["Any", "Intern", "Junior", "Mid", "Senior", "Lead", "Principal"],
            )
            currency = st.selectbox("Preferred Currency", ["USD", "INR", "GBP", "EUR", "CAD", "AUD", "SGD"])
        with col2:
            location = st.text_input("Location *", placeholder="e.g., Bangalore, Austin, TX, London")
            work_mode = st.selectbox("Work Mode", ["Any", "Remote", "Hybrid", "On-site"])

        submitted = st.form_submit_button("Analyse Market", type="primary", use_container_width=True)

    if submitted:
        if not role.strip() or not location.strip():
            st.error("Please enter both a Job Role and a Location.")
        elif settings.jobs_provider == "adzuna" and not settings.has_adzuna_credentials:
            st.error(
                "Adzuna API credentials are missing. Please configure `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` "
                "or set `JOBS_PROVIDER=auto`."
            )
        else:
            # Start a fresh thread for a brand-new Analyse Market submission
            st.session_state.thread_id = f"scout-{uuid.uuid4().hex[:8]}"
            st.session_state.final_state = None
            st.session_state.error_message = None
            st.session_state.interrupt_payload = None

            graph = get_graph()
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            initial_state = {
                "thread_id": st.session_state.thread_id,
                "role": role.strip(),
                "location": location.strip(),
                "seniority": seniority,
                "work_mode": work_mode,
                "preferred_currency": currency,
                "data_mode": "live_api",
            }

            with st.status("Running Talent Market Scout...", expanded=True) as status_box:
                try:
                    st.write("Validating hiring request...")
                    result = graph.invoke(initial_state, config=config)
                    _handle_graph_result(graph, config, result)
                    if st.session_state.run_status == "clarification":
                        status_box.update(label="Paused for clarification (HITL)", state="complete")
                    else:
                        status_box.update(label="Analysis complete", state="complete")
                except Exception as exc:
                    st.session_state.run_status = "error"
                    st.session_state.error_message = str(exc)
                    status_box.update(label="Execution failed", state="error")

    # Error State
    if st.session_state.run_status == "error" and st.session_state.error_message:
        st.error(f"Agent execution failed: {st.session_state.error_message}")

    # Clarification State (HITL Pause / Resume)
    if st.session_state.run_status == "clarification" and st.session_state.interrupt_payload:
        payload = st.session_state.interrupt_payload
        questions = payload.get("questions", [])
        reasons = payload.get("ambiguity_reasons", [])

        st.warning("Clarification Required — Agent execution is paused on thread "
                   f"`{st.session_state.thread_id}`.")
        if reasons:
            with st.expander("Why clarification was requested", expanded=True):
                for r in reasons:
                    st.write(f"- {r}")

        with st.form("clarification_form"):
            answers: list[str] = []
            for idx, q in enumerate(questions):
                ans = st.text_input(f"Q{idx + 1}: {q}", key=f"clarify_q_{idx}")
                answers.append(ans)
            resume_clicked = st.form_submit_button("Resume Agent", type="primary", use_container_width=True)

        if resume_clicked:
            graph = get_graph()
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            with st.status("Resuming same thread and fetching market data...", expanded=True) as status_box:
                try:
                    result = graph.invoke(Command(resume={"answers": answers}), config=config)
                    _handle_graph_result(graph, config, result)
                    status_box.update(label="Analysis complete", state="complete")
                    st.rerun()
                except Exception as exc:
                    st.session_state.run_status = "error"
                    st.session_state.error_message = str(exc)
                    status_box.update(label="Resume failed", state="error")

    # Completed State
    if st.session_state.run_status == "completed" and st.session_state.final_state:
        final_state = st.session_state.final_state
        brief = TalentMarketBrief.model_validate(final_state["market_brief"])
        md_out = final_state.get("markdown_output", "")
        json_out = final_state.get("json_output", "")

        st.divider()
        st.subheader("Executive Market Summary")
        st.info(brief.summary)

        # KPI Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Unique Postings", brief.demand.total_unique_postings)
        m2.metric("Hiring Outlook", brief.hiring_outlook.rating)
        m3.metric(
            "Median Salary",
            format_currency(brief.compensation.median_salary, brief.compensation.currency),
        )
        m4.metric("Salary Disclosed", f"{brief.compensation.disclosed_percentage}%")

        st.write(f"**Outlook Reason:** {brief.hiring_outlook.reason}")
        st.caption(brief.hiring_outlook.supply_limitation_note)

        # Downloads
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download JSON Report",
                data=json_out,
                file_name=f"market_brief_{st.session_state.thread_id}.json",
                mime="application/json",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download Markdown Report",
                data=md_out,
                file_name=f"market_brief_{st.session_state.thread_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        # Details Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Insights & Recommendations", "Compensation", "Top Employers & Locations", "Top Skills", "Run Notes"]
        )

        with tab1:
            st.markdown("### Key Insights")
            for ins in brief.insights:
                st.markdown(
                    f"- **{ins.title}** (`Confidence: {ins.confidence}` | `Evidence: {ins.evidence_count}`): "
                    f"{ins.explanation}"
                )
            st.markdown("### Recommendations")
            rec = brief.recommendations
            st.write(f"**Suggested Job Title:** {rec.suggested_title}")
            st.write(f"**Recommended Salary Band:** {rec.salary_band}")
            st.write(f"**Top Skills for JD:** {', '.join(rec.top_skills_for_jd) or 'N/A'}")
            st.write(f"**Rationale:** {rec.rationale}")

        with tab2:
            comp = brief.compensation
            cur = comp.currency
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Minimum", format_currency(comp.min_salary, cur))
            c2.metric("25th Percentile", format_currency(comp.p25_salary, cur))
            c3.metric("75th Percentile", format_currency(comp.p75_salary, cur))
            c4.metric("Maximum", format_currency(comp.max_salary, cur))
            st.write("**Assumptions:**")
            for a in comp.assumptions:
                st.write(f"- {a}")

        with tab3:
            col_emp, col_loc = st.columns(2)
            with col_emp:
                st.markdown("#### Top Hiring Employers")
                if brief.demand.top_employers:
                    st.dataframe(brief.demand.top_employers, use_container_width=True)
                else:
                    st.write("No named employers disclosed.")
            with col_loc:
                st.markdown("#### Location Distribution")
                if brief.demand.location_distribution:
                    st.dataframe(brief.demand.location_distribution, use_container_width=True)
                else:
                    st.write("No location breakdown available.")
            st.write(f"**Recency:** {brief.demand.recency_summary}")
            st.write(f"**Concentration:** {brief.demand.hiring_concentration}")

        with tab4:
            if brief.skills.top_skills:
                st.dataframe([s.model_dump() for s in brief.skills.top_skills], use_container_width=True)
            else:
                st.write("No recognized skills found in job descriptions.")
            if brief.skills.normalization_merges_applied:
                st.caption(
                    "Skill alias merges applied: " + ", ".join(brief.skills.normalization_merges_applied)
                )

        with tab5:
            rn = brief.run_notes
            st.write(f"**Run Date:** {rn.run_date} | **Thread ID:** `{rn.thread_id}`")
            st.write(
                f"**Broadening Retries:** {rn.broadening_retries} | "
                f"**Raw Fetched:** {rn.raw_postings_fetched} | "
                f"**Unique Analyzed:** {rn.unique_postings_analyzed} | "
                f"**Batches Processed:** {rn.batches_processed}"
            )
            if rn.clarification_qa:
                st.markdown("**Clarification Q&A:**")
                for qa in rn.clarification_qa:
                    st.write(f"- Q: {qa.question} → A: {qa.answer}")
            if rn.searches_performed:
                st.markdown("**Searches Performed:**")
                st.dataframe([s.model_dump() for s in rn.searches_performed], use_container_width=True)
            if rn.assumptions:
                st.markdown("**Assumptions:**")
                for a in rn.assumptions:
                    st.write(f"- {a}")
            if rn.warnings:
                st.warning("Warnings:\n" + "\n".join(f"- {w}" for w in rn.warnings))
            if rn.errors:
                st.error("Errors:\n" + "\n".join(f"- {e}" for e in rn.errors))


if __name__ == "__main__":
    main()

