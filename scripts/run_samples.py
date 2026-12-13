"""Generate the two required sample runs through the full LangGraph workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scout.config import get_settings
from scout.graph import build_scout_graph
from scout.jobs_api import AdzunaClient
from scout.models import JobPosting


class OfflineSampleAdzunaClient(AdzunaClient):
    """Deterministic offline demonstration dataset clearly labeled as mock_demo."""

    def __init__(self, postings: list[JobPosting]) -> None:
        super().__init__(app_id="offline_demo", app_key="offline_demo")
        self._postings = postings

    def search_jobs(self, query: str, location: str = "", country: str | None = None, max_results: int = 50):
        return self._postings[:max_results]


def _bangalore_demo_postings() -> list[JobPosting]:
    employers = ["Flipkart", "Swiggy", "Razorpay", "Target India", "PhonePe", "Walmart Global Tech"]
    skills_sets = [
        "SQL, Python, Tableau, Microsoft Excel, Statistics",
        "SQL, Power BI, Python, ETL, Looker",
        "SQL, Postgres, Python, A/B Testing, Tableau",
        "SQL, Python, Snowflake, dbt, Data Visualization",
    ]
    postings: list[JobPosting] = []
    for i in range(18):
        has_sal = i < 12
        postings.append(
            JobPosting(
                posting_id=f"demo-blr-{i+1}",
                source="mock_demo",
                title="Data Analyst" if i % 3 else "Senior Data Analyst",
                employer=employers[i % len(employers)],
                location="Bangalore, Karnataka" if i % 2 == 0 else "Bengaluru, India",
                description=f"Seeking Data Analyst with {skills_sets[i % len(skills_sets)]}.",
                posted_date=f"2026-12-{(i % 9) + 1:02d}T09:00:00Z",
                url=f"https://example.org/demo/blr/{i+1}",
                salary_min=900000.0 + (i * 50000) if has_sal else None,
                salary_max=1500000.0 + (i * 50000) if has_sal else None,
                salary_currency="INR" if has_sal else None,
                salary_period="annual" if has_sal else "unknown",
            )
        )
    return postings


def _texas_demo_postings() -> list[JobPosting]:
    employers = ["Dell Technologies", "Oracle", "Indeed", "Atlassian", "H-E-B Digital"]
    skills_sets = [
        "Python, AWS, Kubernetes, Docker, PostgreSQL, CI/CD",
        "Python, Go, AWS, Terraform, Microservices, Git",
        "Python, TypeScript, React, Node.js, Postgres, Docker",
    ]
    postings: list[JobPosting] = []
    for i in range(14):
        is_hourly = i in (2, 5)
        has_sal = i < 10
        postings.append(
            JobPosting(
                posting_id=f"demo-tx-{i+1}",
                source="mock_demo",
                title="Senior Software Engineer" if i % 2 == 0 else "Backend Software Engineer",
                employer=employers[i % len(employers)],
                location="Austin, TX" if i % 3 != 0 else "Dallas, TX",
                description=f"Building distributed cloud services using {skills_sets[i % len(skills_sets)]}.",
                posted_date=f"2026-12-{(i % 10) + 1:02d}T11:00:00Z",
                url=f"https://example.org/demo/tx/{i+1}",
                salary_min=(65.0 if is_hourly else 135000.0 + i * 3000) if has_sal else None,
                salary_max=(80.0 if is_hourly else 170000.0 + i * 3000) if has_sal else None,
                salary_currency="USD" if has_sal else None,
                salary_period=("hourly" if is_hourly else "annual") if has_sal else "unknown",
            )
        )
    return postings


def _save_run_outputs(out_dir: Path, input_data: dict, result: dict, clarification: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "input.json").write_text(json.dumps(input_data, indent=2), encoding="utf-8")
    if clarification is not None:
        (out_dir / "clarification.json").write_text(json.dumps(clarification, indent=2), encoding="utf-8")
    (out_dir / "brief.json").write_text(result["json_output"], encoding="utf-8")
    (out_dir / "brief.md").write_text(result["markdown_output"], encoding="utf-8")

    rn = result["market_brief"]["run_notes"]
    notes_lines = [
        f"# Run Notes — {input_data['role']} ({input_data['location']})",
        "",
        f"- **Run Date:** {rn['run_date']}",
        f"- **Data Mode:** `{rn['data_mode']}`",
        f"- **Thread ID:** `{rn['thread_id']}`",
        f"- **Unique Postings Analyzed:** {rn['unique_postings_analyzed']}",
        f"- **Raw Postings Fetched:** {rn['raw_postings_fetched']}",
        f"- **Broadening Retries:** {rn['broadening_retries']}",
        f"- **Batches Processed:** {rn['batches_processed']}",
        "",
    ]
    if rn["data_mode"] == "mock_demo":
        notes_lines.append(
            "> **Note:** Generated in `mock_demo` mode using offline fixtures. "
            "Run `python scripts/run_samples.py --mode live` to capture live public-board data (no API keys required)."
        )
        notes_lines.append("")
    else:
        notes_lines.append(
            "> **Note:** Generated from live no-login public job APIs (Remotive, Jobicy, RemoteOK, Himalayas, Arbeitnow). "
            "These boards are predominantly remote/global; they are not a substitute for a local classifieds feed."
        )
        notes_lines.append("")
    if rn["clarification_qa"]:
        notes_lines.append("## Clarification Q&A")
        for qa in rn["clarification_qa"]:
            notes_lines.append(f"- **Q:** {qa['question']}  \n  **A:** {qa['answer']}")
        notes_lines.append("")
    if rn["assumptions"]:
        notes_lines.append("## Assumptions")
        for a in rn["assumptions"]:
            notes_lines.append(f"- {a}")
        notes_lines.append("")
    if rn["warnings"]:
        notes_lines.append("## Warnings")
        for w in rn["warnings"]:
            notes_lines.append(f"- {w}")
        notes_lines.append("")

    (out_dir / "run_notes.md").write_text("\n".join(notes_lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "live", "offline"], default="auto")
    args = parser.parse_args()

    get_settings()
    # Public boards need no keys. `--mode offline` keeps the labeled mock fixtures.
    use_live = args.mode != "offline"
    data_mode = "live_api" if use_live else "mock_demo"

    samples_dir = ROOT / "samples"

    # 1. Clear Request: Data Analyst, Bangalore
    clear_input = {
        "thread_id": "sample-clear-bangalore",
        "role": "Data Analyst",
        "location": "Bangalore",
        "seniority": "Mid",
        "work_mode": "Hybrid",
        "preferred_currency": "INR",
        "data_mode": data_mode,
    }
    clear_client = None if use_live else OfflineSampleAdzunaClient(_bangalore_demo_postings())
    clear_graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=clear_client)
    clear_res = clear_graph.invoke(clear_input, config={"configurable": {"thread_id": clear_input["thread_id"]}})
    _save_run_outputs(samples_dir / "clear_data_analyst_bangalore", clear_input, clear_res)

    # 2. Ambiguous Request: Engineer, Texas
    ambig_input = {
        "thread_id": "sample-ambig-texas",
        "role": "Engineer",
        "location": "Texas",
        "seniority": "Any",
        "work_mode": "Any",
        "preferred_currency": "USD",
        "data_mode": data_mode,
    }
    ambig_client = None if use_live else OfflineSampleAdzunaClient(_texas_demo_postings())
    ambig_graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=ambig_client)
    ambig_cfg = {"configurable": {"thread_id": ambig_input["thread_id"]}}

    paused = ambig_graph.invoke(ambig_input, config=ambig_cfg)
    intr = paused["__interrupt__"][0].value
    answers = ["Software", "Austin, TX", "Senior Hybrid"]
    resumed = ambig_graph.invoke(Command(resume={"answers": answers}), config=ambig_cfg)
    clarification_record = {
        "thread_id": ambig_input["thread_id"],
        "questions": intr["questions"],
        "ambiguity_reasons": intr["ambiguity_reasons"],
        "answers": answers,
    }
    _save_run_outputs(samples_dir / "ambiguous_engineer_texas", ambig_input, resumed, clarification=clarification_record)
    print(f"Generated both sample runs in {samples_dir} (mode={data_mode}).")


if __name__ == "__main__":
    main()

