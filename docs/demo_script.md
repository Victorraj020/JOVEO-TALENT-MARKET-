# Demo Walkthrough Script (2–3 Minutes)

**Recording Link:** `[PLACEHOLDER — Insert actual screen recording URL here]`

---

### 1. Problem & Application Overview (0:00 – 0:25)
- **Visual:** Show `app.py` running in the browser (`streamlit run app.py`) and the sidebar configuration status.
- **Narration:** "Hiring teams and Joveo Customer Success Managers often need fast, evidence-backed market intelligence before launching a campaign—without manually scraping job boards or guessing salary bands. This is the Joveo Talent Market Scout Agent, built with LangGraph, LangChain, Pydantic, the Adzuna Jobs API, and Streamlit."

### 2. Graph Architecture & Typed State (0:25 – 0:55)
- **Visual:** Briefly show `README.md` Mermaid diagram and `src/scout/state.py` / `src/scout/graph.py`.
- **Narration:** "Under the hood, it's a 10-node LangGraph `StateGraph` backed by a typed `ScoutState` and `MemorySaver` checkpointer. It has two conditional routing decisions: first, whether the hiring request is clear enough to search or needs human clarification; second, whether fetched postings are sufficient or require up to two broadening retries."

### 3. Clear Hiring Request & Real API Fetching (0:55 – 1:30)
- **Visual:** Enter `Role: Data Analyst`, `Location: Bangalore`, `Currency: INR`, click **Analyse Market**.
- **Narration:** "First, let's run a clear request: Data Analyst in Bangalore. Because the role and market are specific, Decision A skips clarification, plans the search, and invokes our `search_adzuna_jobs` LangChain `@tool` bound to the LLM. It deduplicates postings, normalizes compensation and skills, and produces the structured brief."

### 4. Ambiguous Request, Clarification Pause & Same-Thread Resume (1:30 – 2:15)
- **Visual:** Click **New Search**, enter `Role: Engineer`, `Location: Texas`, click **Analyse Market**. Point out the **Active Thread ID** in the sidebar and the clarification form. Answer the questions (e.g., `Software`, `Austin, TX`, `Senior Hybrid`) and click **Resume Agent**.
- **Narration:** "Now let's test an ambiguous request: 'Engineer' in 'Texas'. The intake node flags this as too broad and `clarify_request` calls LangGraph's `interrupt()`, pausing execution on this exact `thread_id`. When I enter 'Software' and 'Austin, TX' and click **Resume Agent**, Streamlit calls `Command(resume=...)` with the same `thread_id`, continuing from the checkpointed node."

### 5. Final Brief, Downloads & Engineering Reflection (2:15 – 2:50)
- **Visual:** Scroll through the Executive Summary, Hiring Outlook, Compensation percentiles, Top Skills, Confidence-tagged Insights, Run Notes, and click **Download JSON Report** / **Download Markdown Report**.
- **Narration:** "The final brief gives a CSM an executive summary, a grounded Hiring Outlook, salary percentiles, and skill frequencies where variants like Postgres and PostgreSQL are merged and counted once per posting. One key limitation is that job postings only reflect active demand, not total candidate supply—which we disclose explicitly. A key engineering decision was keeping all math, deduplication, and confidence thresholds deterministic in Python rather than letting the LLM estimate numbers."

