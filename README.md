# Joveo Talent Market Scout Agent

An evidence-backed Talent Market Scout Agent built with **LangGraph**, **LangChain**, **Pydantic**, **public no-login job APIs**, and **Streamlit**. Given a hiring request (role, location, optional seniority, work mode, and preferred currency), the agent validates clarity, pauses via LangGraph `interrupt()` when clarification is needed, resumes on the same `thread_id` with `Command(resume=...)`, fetches real job postings through a bound `@tool`, filters for relevance, deduplicates and broadens up to two times if needed, analyzes demand/compensation/skills (with batch splitting above 200 postings), and produces a structured JSON & Markdown brief for a Joveo Customer Success Manager.

**Jobs data (no signup required):** the default provider is a public-board aggregator — Remotive, Jobicy, RemoteOK, Himalayas, and Arbeitnow. Adzuna remains optional if you later add `ADZUNA_APP_ID` / `ADZUNA_APP_KEY`.

---

## Architecture & LangGraph Workflow

The agent is implemented as a genuine LangGraph `StateGraph` (`src/scout/graph.py`) backed by `MemorySaver`:

```mermaid
flowchart TD
    START([START]) --> intake[intake_and_validate]
    intake -->|Decision A: Ambiguous| clarify[clarify_request<br/>HITL interrupt]
    intake -->|Decision A: Clear| plan[plan_search]
    clarify -->|Command resume| plan
    plan --> fetch[fetch_jobs<br/>LangChain @tool]
    fetch --> dedup[deduplicate_postings]
    dedup --> eval[evaluate_sufficiency]
    eval -->|Decision B: Insufficient & retries < 2| broaden[broaden_search]
    broaden --> fetch
    eval -->|Decision B: Sufficient OR retries == 2| analyze[analyze_market<br/>Batch >200]
    analyze --> brief[generate_brief<br/>Pydantic Output]
    brief --> finalize[finalize_output<br/>JSON & Markdown]
    finalize --> END([END])
```

### Graph Nodes (10)
1. `intake_and_validate`: Normalizes inputs and evaluates clarity using deterministic rules + LLM structured output (`IntakeEvaluation`).
2. `clarify_request`: Calls `langgraph.types.interrupt()` with 1–3 targeted questions and resumes cleanly via `Command(resume=...)`.
3. `plan_search`: Builds a primary query, alternative titles (Retry 1), and expanded locations (Retry 2).
4. `fetch_jobs`: Binds `search_job_postings` (`@tool`) to the LLM (`bind_tools`) and fetches live listings from public job boards.
5. `deduplicate_postings`: Deduplicates by `posting_id` and normalized `(title, employer, location)`.
6. `evaluate_sufficiency`: Checks whether unique postings meet `SCOUT_MIN_RELEVANT_POSTINGS` (default 10).
7. `broaden_search`: Increments `retry_count` (maximum 2 retries) for title or geographic broadening.
8. `analyze_market`: Splits postings into batches of `SCOUT_BATCH_SIZE` (default 50) when count > 200, analyzes each batch independently, and merges results without duplicate counting.
9. `generate_brief`: Synthesizes `TalentMarketBrief` using `LLMNarrativeOutput` (with Pydantic validation & retry) or deterministic grounded fallback, enforcing numeric confidence thresholds.
10. `finalize_output`: Renders formatted JSON and client-ready Markdown.

### Typed State (`ScoutState`)
Defined in `src/scout/state.py` as a `TypedDict`, tracking `thread_id`, `original_request`, normalized request fields, `needs_clarification`, `clarification_questions`, `clarification_answers`, `search_plan`, `search_attempts`, `retry_count`, `raw_postings`, `deduplicated_postings`, `analysis_batches`, `demand_analysis`, `compensation_analysis`, `skills_analysis`, `market_brief`, `markdown_output`, `json_output`, `assumptions`, `missing_information`, `errors`, `warnings`, and `data_mode`.

---

## Human-in-the-Loop (HITL)

- When `needs_clarification` is `True`, `clarify_request` invokes `interrupt({...})` with the ambiguity reasons and 1–3 questions.
- `MemorySaver` checkpoints the graph state under `config={"configurable": {"thread_id": thread_id}}`.
- The Streamlit UI (`app.py`) preserves `thread_id` in `st.session_state` and shares a cached `MemorySaver` via `@st.cache_resource`.
- When the user clicks **Resume Agent**, the UI calls `graph.invoke(Command(resume={"answers": answers}), config=config)` on the **exact same `thread_id`**, resuming from `clarify_request` into `plan_search`.

---

## Analysis Methodology

### Confidence Thresholds
Confidence is computed deterministically in `src/scout/analysis.py` (`compute_confidence`) from evidence counts rather than LLM certainty:
- **General / Demand / Skills Insights:**
  - `High`: `evidence_count >= 25`
  - `Medium`: `8 <= evidence_count < 25`
  - `Low`: `evidence_count < 8`
- **Compensation Insights (disclosed salaries):**
  - `High`: `disclosed_count >= 12`
  - `Medium`: `5 <= disclosed_count < 12`
  - `Low`: `disclosed_count < 5`

### Salary Normalization
- Hourly salaries are annualized using `2,080 hours/year` (40 hrs/week × 52 weeks).
- Monthly salaries are annualized using `12 months/year`.
- Cross-currency salaries are converted to `preferred_currency` using documented static reference FX rates (`FX_TO_USD` in `src/scout/config.py`).
- Missing salaries are never fabricated; disclosure rate is reported explicitly.

### Skill Normalization
- Canonical regex patterns in `src/scout/analysis.py` merge common variants (e.g., `Postgres` → `PostgreSQL`, `JS` → `JavaScript`, `TS` → `TypeScript`, `ML` → `Machine Learning`, `k8s` → `Kubernetes`, `GCP` → `Google Cloud (GCP)`).
- Each skill is counted **at most once per posting** and validated against the posting title and description.

---

## Setup & Installation

### Prerequisites
- Python 3.11+
- Adzuna Developer API credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`)
- Gemini API key (`GOOGLE_API_KEY`, preferred) or OpenAI API key (`OPENAI_API_KEY`)

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your ADZUNA_APP_ID, ADZUNA_APP_KEY, and GOOGLE_API_KEY
```

### Running the Streamlit Application
```bash
streamlit run app.py
```

### Running Automated Tests
```bash
pytest
```
All 18 unit and integration tests run offline using mocked HTTP responses and mocked LLM outputs.

---

## Sample Runs

Two complete sample runs are included under `samples/`:
1. `samples/clear_data_analyst_bangalore/` — Clear request (`Data Analyst`, `Bangalore`) that skips clarification.
2. `samples/ambiguous_engineer_texas/` — Ambiguous request (`Engineer`, `Texas`) demonstrating `interrupt()` and `Command(resume=...)` on the same thread.

*(Note: The committed samples were generated in `mock_demo` mode via `python scripts/run_samples.py --mode offline` because live API keys are not stored in the repository. Run `python scripts/run_samples.py --mode live` with `.env` configured to capture live Adzuna data.)*

---

## Deployment — Render (Web Service)

This repository (`https://github.com/Victorraj020/JOVEO-TALENT-MARKET-`) includes a [`render.yaml`](render.yaml) Blueprint and [`.streamlit/config.toml`](.streamlit/config.toml) ready for Render Web Services.

### Option A: Deploy via Render Blueprint (`render.yaml`)
1. In the [Render Dashboard](https://dashboard.render.com/), click **New + → Blueprint** and select `Victorraj020/JOVEO-TALENT-MARKET-` (or use the direct [Render Blueprint deploy link](https://dashboard.render.com/blueprint/new?repo=https://github.com/Victorraj020/JOVEO-TALENT-MARKET-)).
2. Render automatically reads `render.yaml`:
   - **Runtime:** Python (`PYTHON_VERSION=3.12.10`)
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true`
   - **Health Check Path:** `/_stcore/health`
3. Configure environment variables in Render (never commit secrets):
   - `GOOGLE_API_KEY` (or `OPENAI_API_KEY` with `LLM_PROVIDER=openai`)
   - `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` (optional — with `JOBS_PROVIDER=auto`, the app automatically falls back to the free Remotive & Arbeitnow public APIs when Adzuna keys are omitted)
4. Click **Deploy Blueprint** and wait for the build and health check to pass.

### Option B: Manual Render Web Service
1. In Render, click **New + → Web Service** and select `Victorraj020/JOVEO-TALENT-MARKET-`.
2. Configure:
   - **Environment:** `Python 3`
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true`
3. Under **Environment → Environment Variables**, add:
   - `PYTHON_VERSION=3.12.10`
   - `JOBS_PROVIDER=auto`
   - `LLM_PROVIDER=gemini`
   - `GOOGLE_API_KEY=<your_google_api_key>`
   - *(Optional)* `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`

### Post-Deployment Verification Checklist
Once Render shows **Live** and gives you your `https://<service>.onrender.com` URL:
1. Open `https://<service>.onrender.com/_stcore/health` and confirm it returns `ok`.
2. Open the app UI and verify the sidebar shows your active Jobs API (`Adzuna` or `Free Public (Remotive + Arbeitnow)`) and LLM provider status.
3. Test a **clear request** (`Data Analyst`, `Bangalore`, `INR`) → verify it skips clarification and generates downloadable JSON/Markdown reports.
4. Test an **ambiguous request** (`Engineer`, `Texas`, `USD`) → verify it pauses for clarification, preserves the **Active Thread ID**, and resumes on the same thread when you submit answers and click **Resume Agent**.

---

## Known Limitations & Future Improvements
- **Supply Visibility:** Job postings measure active employer demand, not total candidate supply or passive talent pools.
- **Static FX Rates:** Cross-currency normalization uses static reference rates rather than live FX feeds.
- **In-Memory Checkpointer:** `MemorySaver` is ideal for demonstration; production deployments should swap in `SqliteSaver` or `PostgresSaver`.
- **Future Improvements:** Add live FX rate lookup, multi-board aggregation beyond Adzuna, and parallel `Send()` map-reduce batch nodes for >500 posting datasets.

