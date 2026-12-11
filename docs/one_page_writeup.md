# Joveo Talent Market Scout Agent — Engineering Write-Up

## 1. Architecture
The Talent Market Scout Agent is built as a 10-node LangGraph `StateGraph` (`src/scout/graph.py`) operating over a typed `ScoutState` dictionary (`src/scout/state.py`). Separating intake, clarification, search planning, tool-based fetching, deduplication, sufficiency evaluation, broadening, batch analysis, narrative synthesis, and rendering into discrete nodes keeps each responsibility testable and observable.

Two conditional edges govern control flow:
- **Decision A (`route_after_intake`)**: Routes ambiguous requests (e.g., generic role `"Engineer"` in a broad region `"Texas"`) to `clarify_request`, while clear requests (`"Data Analyst"` in `"Bangalore"`) proceed directly to `plan_search`.
- **Decision B (`route_after_sufficiency`)**: Checks whether unique deduplicated postings meet the minimum threshold (default 10). If insufficient and `retry_count < 2`, execution loops through `broaden_search` (Retry 1 adds alternative titles; Retry 2 expands geography) back to `fetch_jobs`. Once sufficient or after 2 retries, execution proceeds to `analyze_market`.

External job retrieval is encapsulated in `AdzunaClient` (`src/scout/jobs_api.py`) and exposed as a LangChain `@tool` (`search_adzuna_jobs` in `src/scout/tools.py`) bound to the LLM via `bind_tools`. Quantitative metrics—deduplication, hourly-to-annual and currency normalization, regex-based skill extraction with alias merging, and batch splitting (>200 postings)—are computed deterministically in `src/scout/analysis.py` before LLM narrative generation.

## 2. Human-in-the-Loop (HITL)
Clarification uses native LangGraph checkpointing (`MemorySaver`) and `langgraph.types.interrupt()`. When `clarify_request` executes, it calls `interrupt()` with 1–3 targeted questions and ambiguity reasons, suspending graph execution and persisting the checkpoint under `thread_id`. In `app.py`, `MemorySaver` is held via `@st.cache_resource` and `thread_id` is stored in `st.session_state` so Streamlit reruns do not lose graph state. Submitting answers invokes `graph.invoke(Command(resume={"answers": answers}), config={"configurable": {"thread_id": thread_id}})`, resuming the exact paused execution into `plan_search`.

## 3. Failure Modes & Mitigations
- **API Coverage & Rate Limits:** Adzuna returns HTTP 429, timeouts, or 0 results on niche queries. `AdzunaClient` implements bounded retries, explicit error capture, and never fabricates listings.
- **Missing or Inconsistent Salaries:** Many postings omit salary or mix hourly and annual rates. Hourly rates are annualized at 2,080 hours/year with explicit disclosure; missing salaries are excluded from percentiles rather than estimated.
- **Duplicate Postings:** Cross-retry and multi-page fetches can repeat listings. Deduplication keys on both `posting_id` and normalized `(title, employer, location)`.
- **Talent-Supply Limitation:** Job postings measure active demand, not total candidate supply. Every brief includes an explicit limitation note and deterministic confidence tags (`High`/`Medium`/`Low`) tied to evidence counts.
- **LLM Output Errors:** `invoke_structured_with_retry` validates Pydantic schemas with up to 2 correction retries and falls back to a grounded deterministic brief if the LLM is unavailable or malformed.

## 4. What's Next
With additional development time, the highest-impact upgrades would be: (1) replacing `MemorySaver` with `PostgresSaver` for durable multi-user sessions, (2) integrating live FX rates for cross-currency normalization, and (3) adding a secondary jobs provider alongside Adzuna to reduce single-board coverage bias.

