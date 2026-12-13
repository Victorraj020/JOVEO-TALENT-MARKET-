"""Render TalentMarketBrief to JSON and client-ready Markdown."""

from __future__ import annotations

from scout.analysis import format_currency
from scout.models import TalentMarketBrief


def render_brief_json(brief: TalentMarketBrief) -> str:
    """Serialize TalentMarketBrief to formatted JSON."""
    return brief.model_dump_json(indent=2)


def render_brief_markdown(brief: TalentMarketBrief) -> str:
    """Render TalentMarketBrief into a structured, client-ready Markdown report."""
    req = brief.run_notes.analyzed_request or brief.run_notes.original_request
    original = brief.run_notes.original_request
    comp = brief.compensation
    cur = comp.currency

    lines: list[str] = [
        f"# Talent Market Brief: {req.role} — {req.location}",
        "",
        f"**Run Date:** {brief.run_notes.run_date} | "
        f"**Unique Postings Analyzed:** {brief.demand.total_unique_postings} | "
        f"**Data Mode:** `{brief.run_notes.data_mode}`",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Hiring Outlook",
        f"- **Rating:** **{brief.hiring_outlook.rating}**",
        f"- **Reason:** {brief.hiring_outlook.reason}",
        f"- **Supply Limitation:** {brief.hiring_outlook.supply_limitation_note}",
        "",
        "## Demand & Volume",
        f"- **Total Unique Relevant Postings:** {brief.demand.total_unique_postings}",
        f"- **Posting Recency:** {brief.demand.recency_summary}",
        f"- **Hiring Concentration:** {brief.demand.hiring_concentration}",
        "",
    ]

    if brief.demand.top_employers:
        lines.append("### Top Hiring Employers")
        lines.append("| Employer | Postings |")
        lines.append("|---|---|")
        for row in brief.demand.top_employers[:10]:
            lines.append(f"| {row['employer']} | {row['count']} |")
        lines.append("")

    if brief.demand.location_distribution:
        lines.append("### Location Distribution")
        lines.append("| Location | Postings | Share |")
        lines.append("|---|---|---|")
        for row in brief.demand.location_distribution[:10]:
            lines.append(f"| {row['location']} | {row['count']} | {row['percentage']}% |")
        lines.append("")

    lines.extend([
        "## Compensation Analysis",
        f"- **Normalized Currency & Period:** {comp.currency} ({comp.period})",
        f"- **Salary Disclosure Rate:** {comp.disclosed_count}/{brief.demand.total_unique_postings} ({comp.disclosed_percentage}%)",
    ])
    if comp.disclosed_count > 0:
        lines.extend([
            f"- **Minimum:** {format_currency(comp.min_salary, cur)}",
            f"- **25th–75th Percentile (Middle 50%):** {format_currency(comp.p25_salary, cur)} – {format_currency(comp.p75_salary, cur)}",
            f"- **Median:** {format_currency(comp.median_salary, cur)}",
            f"- **Maximum:** {format_currency(comp.max_salary, cur)}",
        ])
    else:
        lines.append("- **Salary Range:** Not enough disclosed salary data in fetched postings.")

    if comp.assumptions:
        lines.append("- **Compensation Assumptions:**")
        for a in comp.assumptions:
            lines.append(f"  - {a}")
    lines.append("")

    lines.append("## Top Requested Skills")
    if brief.skills.top_skills:
        lines.append("| Skill | Postings | % of Postings | Evidence Count |")
        lines.append("|---|---|---|---|")
        for s in brief.skills.top_skills:
            lines.append(f"| {s.skill} | {s.count} | {s.percentage}% | {s.evidence_count} |")
    else:
        lines.append("No recognized technical skills extracted from available descriptions.")
    if brief.skills.normalization_merges_applied:
        lines.append(
            f"\n*Skill alias merges applied:* {', '.join(brief.skills.normalization_merges_applied)}"
        )
    lines.append("")

    lines.append("## Key Market Insights")
    for ins in brief.insights:
        lines.append(
            f"- **{ins.title}** *(Confidence: {ins.confidence} | Evidence: {ins.evidence_count} postings)* — {ins.explanation}"
        )
    lines.append("")

    rec = brief.recommendations
    lines.extend([
        "## Recommendations for Job Description & Sourcing",
        f"- **Suggested Job Title:** {rec.suggested_title}",
        f"- **Recommended Salary Band:** {rec.salary_band}",
        f"- **Top Skills to Highlight:** {', '.join(rec.top_skills_for_jd) if rec.top_skills_for_jd else 'N/A'}",
        f"- **Rationale:** {rec.rationale}",
        "",
        "## Run Notes & Audit Trail",
        f"- **Thread ID:** `{brief.run_notes.thread_id}`",
        f"- **Original Request:** Role=`{original.role}`, Location=`{original.location}`, Seniority=`{original.seniority}`, Work Mode=`{original.work_mode}`, Currency=`{original.preferred_currency}`",
        f"- **Analyzed Request:** Role=`{req.role}`, Location=`{req.location}`, Seniority=`{req.seniority}`, Work Mode=`{req.work_mode}`, Currency=`{req.preferred_currency}`",
        f"- **Broadening Retries:** {brief.run_notes.broadening_retries}",
        f"- **Raw Postings Fetched:** {brief.run_notes.raw_postings_fetched}",
        f"- **Unique Postings Analyzed:** {brief.run_notes.unique_postings_analyzed}",
        f"- **Batches Processed:** {brief.run_notes.batches_processed}",
    ])

    if brief.run_notes.clarification_qa:
        lines.append("- **Clarification Q&A:**")
        for qa in brief.run_notes.clarification_qa:
            lines.append(f"  - Q: {qa.question} → A: {qa.answer}")

    if brief.run_notes.searches_performed:
        lines.append("- **Searches Performed:**")
        for step in brief.run_notes.searches_performed:
            lines.append(
                f"  - Attempt {step.attempt}: `{step.query}` in `{step.location}` ({step.country}) "
                f"→ {step.results_count} results ({step.reason})"
            )

    if brief.run_notes.warnings:
        lines.append("- **Warnings:**")
        for w in brief.run_notes.warnings:
            lines.append(f"  - {w}")

    if brief.run_notes.errors:
        lines.append("- **Errors:**")
        for e in brief.run_notes.errors:
            lines.append(f"  - {e}")

    lines.append("")
    return "\n".join(lines)

