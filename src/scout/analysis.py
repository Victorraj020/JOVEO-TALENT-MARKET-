"""Deterministic market analysis: deduplication, salary & skill normalization, and batching."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from scout.config import (
    CONFIDENCE_THRESHOLDS,
    CURRENCY_SYMBOLS,
    FX_TO_USD,
    HOURS_PER_YEAR,
    MONTHS_PER_YEAR,
)
from scout.models import (
    CompensationAnalysis,
    ConfidenceLevel,
    DemandAnalysis,
    JobPosting,
    SkillsAnalysis,
    SkillStat,
)

# Canonical skill -> list of regex patterns (word-boundary matched)
SKILL_PATTERNS: dict[str, list[str]] = {
    "Python": [r"\bpython\b"],
    "SQL": [r"\bsql\b", r"\bt-sql\b", r"\bpl/sql\b"],
    "PostgreSQL": [r"\bpostgres(?:ql)?\b"],
    "MySQL": [r"\bmysql\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "Machine Learning": [r"\bmachine learning\b", r"\bml\b"],
    "Deep Learning": [r"\bdeep learning\b"],
    "NLP": [r"\bnlp\b", r"\bnatural language processing\b"],
    "LLMs": [r"\bllms?\b", r"\blarge language models?\b"],
    "Generative AI": [r"\bgen\s?ai\b", r"\bgenerative ai\b"],
    "PyTorch": [r"\bpytorch\b"],
    "TensorFlow": [r"\btensorflow\b"],
    "Scikit-learn": [r"\bscikit-learn\b", r"\bsklearn\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "Tableau": [r"\btableau\b"],
    "Power BI": [r"\bpower\s?bi\b"],
    "Microsoft Excel": [r"\bexcel\b", r"\bms excel\b"],
    "R": [r"\b(?:r programming|r studio|rstudio)\b"],
    "Spark": [r"\b(?:apache )?spark\b", r"\bpyspark\b"],
    "Snowflake": [r"\bsnowflake\b"],
    "Databricks": [r"\bdatabricks\b"],
    "dbt": [r"\bdbt\b"],
    "Airflow": [r"\bairflow\b"],
    "ETL": [r"\betl\b", r"\belt\b"],
    "AWS": [r"\baws\b", r"\bamazon web services\b"],
    "Azure": [r"\bazure\b"],
    "Google Cloud (GCP)": [r"\bgcp\b", r"\bgoogle cloud\b"],
    "Docker": [r"\bdocker\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "Git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    "CI/CD": [r"\bci/cd\b", r"\bci-cd\b"],
    "React": [r"\breact(?:\.js|js)?\b"],
    "Node.js": [r"\bnode(?:\.js|js)\b"],
    "Java": [r"\bjava\b"],
    "Go": [r"\bgolang\b", r"\bgo lang\b"],
    "C++": [r"\bc\+\+\b"],
    "Looker": [r"\blooker\b"],
    "Statistics": [r"\bstatistics\b", r"\bstatistical\b", r"\ba/b testing\b"],
    "Data Visualization": [r"\bdata visualization\b", r"\bdata visualisation\b"],
    "Agile": [r"\bagile\b", r"\bscrum\b"],
    "LangChain": [r"\blangchain\b"],
    "LangGraph": [r"\blanggraph\b"],
}

_COMPILED_SKILLS: dict[str, list[re.Pattern[str]]] = {
    canonical: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for canonical, patterns in SKILL_PATTERNS.items()
}


def compute_confidence(evidence_count: int, is_compensation: bool = False) -> ConfidenceLevel:
    """Assign deterministic confidence level from explicit numeric thresholds."""
    if is_compensation:
        if evidence_count >= CONFIDENCE_THRESHOLDS["high_min_salary_disclosed"]:
            return "High"
        if evidence_count >= CONFIDENCE_THRESHOLDS["medium_min_salary_disclosed"]:
            return "Medium"
        return "Low"

    if evidence_count >= CONFIDENCE_THRESHOLDS["high_min_evidence"]:
        return "High"
    if evidence_count >= CONFIDENCE_THRESHOLDS["medium_min_evidence"]:
        return "Medium"
    return "Low"


STOPWORDS = {
    "a", "an", "the", "of", "for", "in", "and", "or", "to", "with", "at", "on",
    "job", "role", "any", "remote", "hybrid", "site",
}
GENERIC_ROLE_TOKENS = {
    "engineer", "developer", "manager", "analyst", "consultant", "specialist",
    "associate", "lead", "director", "intern", "architect", "senior", "junior",
    "mid", "principal", "staff",
}
LOCATION_ALIASES: dict[str, list[str]] = {
    "bangalore": ["bangalore", "bengaluru", "karnataka", "india"],
    "bengaluru": ["bangalore", "bengaluru", "karnataka", "india"],
    "texas": ["texas", "tx", "austin", "dallas", "houston", "united states", "usa", "us"],
    "austin": ["austin", "texas", "tx", "united states", "usa"],
    "dallas": ["dallas", "texas", "tx", "united states", "usa"],
    "india": ["india", "bangalore", "bengaluru", "hyderabad", "mumbai", "delhi", "pune", "chennai"],
    "usa": ["usa", "us", "united states", "america"],
    "united states": ["usa", "us", "united states"],
    "london": ["london", "united kingdom", "uk", "england"],
    "uk": ["uk", "united kingdom", "london", "england"],
}


def significant_query_tokens(query: str) -> tuple[list[str], list[str]]:
    """Split a search query into all tokens and distinctive (non-generic) tokens."""
    tokens = [t for t in re.findall(r"[a-z0-9+#]+", query.lower()) if t not in STOPWORDS and len(t) > 1]
    distinctive = [t for t in tokens if t not in GENERIC_ROLE_TOKENS]
    return tokens, distinctive


def is_posting_relevant(posting: JobPosting, query: str, location: str = "", relax_location: bool = False) -> bool:
    """Return True when a posting reasonably matches the hiring query.

    Public remote boards mix many occupations; this keeps analysis from treating
    unrelated titles as evidence for the requested role.
    """
    tokens, distinctive = significant_query_tokens(query)
    if not tokens:
        return True
    title = posting.title.lower()
    blob = f"{posting.title}\n{posting.description}".lower()
    if distinctive:
        title_hits = sum(1 for t in distinctive if t in title)
        blob_hits = sum(1 for t in distinctive if t in blob)
        if title_hits < 1 and blob_hits < max(1, (len(distinctive) + 1) // 2):
            return False
    elif not any(t in title for t in tokens):
        return False

    loc = (location or "").strip().lower()
    if not loc or loc in {"any", "anywhere", "global", "remote", "worldwide"}:
        return True
    if relax_location:
        return True
    posting_loc = (posting.location or "").lower()
    if any(tag in posting_loc for tag in ("remote", "worldwide", "anywhere", "global")):
        return True
    aliases = [loc]
    for key, vals in LOCATION_ALIASES.items():
        if key in loc or loc in vals:
            aliases.extend(vals)
            break
    hay = f"{posting_loc} {blob}"
    return any(alias in hay for alias in aliases)


def filter_relevant_postings(
    postings: list[JobPosting],
    query: str,
    location: str = "",
    relax_location: bool = False,
) -> list[JobPosting]:
    """Keep postings that match the current search query and location policy."""
    return [p for p in postings if is_posting_relevant(p, query, location, relax_location=relax_location)]


def make_dedup_key(posting: JobPosting) -> str:
    """Build a normalized deduplication key from title, employer, and location."""
    title_norm = re.sub(r"\s+", " ", posting.title.lower().strip())
    emp_norm = re.sub(r"\s+", " ", posting.employer.lower().strip())
    loc_norm = re.sub(r"\s+", " ", posting.location.lower().strip())
    return f"{title_norm}|{emp_norm}|{loc_norm}"


def deduplicate_postings(postings: list[JobPosting]) -> tuple[list[JobPosting], int]:
    """Remove duplicate postings by posting_id and normalized (title, employer, location).

    Returns:
        Tuple of (unique_postings, duplicates_removed_count).
    """
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    unique: list[JobPosting] = []
    removed = 0

    for p in postings:
        key = make_dedup_key(p)
        pid = p.posting_id.strip()
        is_generated_id = pid.startswith("adzuna--") or pid.startswith("adzuna-") and pid[7:].isdigit()
        if (pid and not is_generated_id and pid in seen_ids) or key in seen_keys:
            removed += 1
            continue
        if pid and not is_generated_id:
            seen_ids.add(pid)
        seen_keys.add(key)
        p.dedup_key = key
        unique.append(p)

    return unique, removed


def split_into_batches(
    postings: list[JobPosting],
    batch_size: int = 50,
    split_threshold: int = 200,
) -> list[list[JobPosting]]:
    """Split postings into batches when count exceeds split_threshold (default >200)."""
    if not postings:
        return []
    if len(postings) <= split_threshold:
        return [postings]
    return [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]


def _convert_currency(amount: float, from_currency: str, to_currency: str) -> float | None:
    """Convert amount between currencies using documented reference FX rates."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount
    if src not in FX_TO_USD or dst not in FX_TO_USD:
        return None
    usd_val = amount * FX_TO_USD[src]
    return usd_val / FX_TO_USD[dst]


def normalize_posting_salary(
    posting: JobPosting,
    target_currency: str,
) -> tuple[float | None, float | None, bool, bool]:
    """Normalize a posting's salary to annual target_currency.

    Returns:
        (annual_min, annual_max, was_hourly_converted, was_fx_converted)
    """
    if posting.salary_min is None and posting.salary_max is None:
        return None, None, False, False

    src_currency = (posting.salary_currency or target_currency).upper()
    target = target_currency.upper()
    hourly_converted = False
    fx_converted = False

    def _annualize(val: float | None) -> float | None:
        nonlocal hourly_converted
        if val is None:
            return None
        if posting.salary_period == "hourly":
            hourly_converted = True
            return val * HOURS_PER_YEAR
        if posting.salary_period == "monthly":
            return val * MONTHS_PER_YEAR
        return val

    ann_min = _annualize(posting.salary_min)
    ann_max = _annualize(posting.salary_max)

    if src_currency != target:
        if ann_min is not None:
            conv_min = _convert_currency(ann_min, src_currency, target)
            if conv_min is not None:
                ann_min = conv_min
                fx_converted = True
            else:
                return None, None, hourly_converted, False
        if ann_max is not None:
            conv_max = _convert_currency(ann_max, src_currency, target)
            if conv_max is not None:
                ann_max = conv_max
                fx_converted = True
            else:
                return None, None, hourly_converted, False

    posting.normalized_annual_min = round(ann_min, 2) if ann_min is not None else None
    posting.normalized_annual_max = round(ann_max, 2) if ann_max is not None else None
    posting.normalized_currency = target
    return posting.normalized_annual_min, posting.normalized_annual_max, hourly_converted, fx_converted


def extract_skills_for_posting(posting: JobPosting) -> tuple[set[str], list[str]]:
    """Extract canonical skills from posting title + description, counting each at most once.

    Returns:
        (set of canonical skills, list of alias merges observed)
    """
    text = f"{posting.title}\n{posting.description}"
    found: set[str] = set()
    merges: list[str] = []

    for canonical, patterns in _COMPILED_SKILLS.items():
        for idx, pat in enumerate(patterns):
            match = pat.search(text)
            if match:
                found.add(canonical)
                matched_text = match.group(0)
                if matched_text.lower() != canonical.lower():
                    merges.append(f"{matched_text} -> {canonical}")
                break

    return found, merges


def _parse_date(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    try:
        cleaned = date_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def analyze_batch(
    batch: list[JobPosting],
    target_currency: str,
    reference_now: datetime | None = None,
) -> dict[str, Any]:
    """Analyze a single batch independently without cross-batch state."""
    now = reference_now or datetime.now(timezone.utc)
    employers: Counter[str] = Counter()
    locations: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    merges_seen: set[str] = set()
    salary_midpoints: list[float] = []
    salary_mins: list[float] = []
    salary_maxs: list[float] = []
    hourly_converted_count = 0
    fx_converted_count = 0
    recent_7d = 0
    recent_30d = 0
    undisclosed_employer_count = 0

    for p in batch:
        emp = p.employer.strip() or "Undisclosed Employer"
        if emp == "Undisclosed Employer":
            undisclosed_employer_count += 1
        else:
            employers[emp] += 1

        loc = p.location.strip() or "Unspecified"
        locations[loc] += 1

        dt = _parse_date(p.posted_date)
        if dt is not None:
            age = now - dt
            if age <= timedelta(days=7):
                recent_7d += 1
            if age <= timedelta(days=30):
                recent_30d += 1

        ann_min, ann_max, was_hourly, was_fx = normalize_posting_salary(p, target_currency)
        if was_hourly:
            hourly_converted_count += 1
        if was_fx:
            fx_converted_count += 1

        if ann_min is not None and ann_max is not None:
            salary_mins.append(ann_min)
            salary_maxs.append(ann_max)
            salary_midpoints.append((ann_min + ann_max) / 2.0)
        elif ann_min is not None:
            salary_mins.append(ann_min)
            salary_maxs.append(ann_min)
            salary_midpoints.append(ann_min)
        elif ann_max is not None:
            salary_mins.append(ann_max)
            salary_maxs.append(ann_max)
            salary_midpoints.append(ann_max)

        skills, merges = extract_skills_for_posting(p)
        for s in skills:
            skill_counts[s] += 1
        merges_seen.update(merges)

    return {
        "count": len(batch),
        "employers": employers,
        "undisclosed_employer_count": undisclosed_employer_count,
        "locations": locations,
        "skill_counts": skill_counts,
        "merges_seen": merges_seen,
        "salary_midpoints": salary_midpoints,
        "salary_mins": salary_mins,
        "salary_maxs": salary_maxs,
        "hourly_converted_count": hourly_converted_count,
        "fx_converted_count": fx_converted_count,
        "recent_7d": recent_7d,
        "recent_30d": recent_30d,
    }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def merge_batch_results(
    batch_outputs: list[dict[str, Any]],
    target_currency: str,
) -> tuple[DemandAnalysis, CompensationAnalysis, SkillsAnalysis]:
    """Merge independent batch outputs into unified Demand, Compensation, and Skills analyses."""
    total_postings = sum(b["count"] for b in batch_outputs)
    all_employers: Counter[str] = Counter()
    all_locations: Counter[str] = Counter()
    all_skills: Counter[str] = Counter()
    all_merges: set[str] = set()
    all_midpoints: list[float] = []
    all_mins: list[float] = []
    all_maxs: list[float] = []
    hourly_converted = 0
    fx_converted = 0
    recent_7d = 0
    recent_30d = 0
    undisclosed_emp = 0

    for b in batch_outputs:
        all_employers.update(b["employers"])
        all_locations.update(b["locations"])
        all_skills.update(b["skill_counts"])
        all_merges.update(b["merges_seen"])
        all_midpoints.extend(b["salary_midpoints"])
        all_mins.extend(b["salary_mins"])
        all_maxs.extend(b["salary_maxs"])
        hourly_converted += b["hourly_converted_count"]
        fx_converted += b["fx_converted_count"]
        recent_7d += b["recent_7d"]
        recent_30d += b["recent_30d"]
        undisclosed_emp += b["undisclosed_employer_count"]

    top_employers = [
        {"employer": emp, "count": cnt}
        for emp, cnt in all_employers.most_common(10)
    ]
    location_dist = [
        {
            "location": loc,
            "count": cnt,
            "percentage": round((cnt / total_postings) * 100, 1) if total_postings else 0.0,
        }
        for loc, cnt in all_locations.most_common(10)
    ]

    top3_count = sum(item["count"] for item in top_employers[:3])
    if total_postings == 0:
        concentration = "No postings available to assess hiring concentration."
    elif len(top_employers) == 0:
        concentration = f"All {total_postings} postings had undisclosed employer names."
    else:
        share = round((top3_count / total_postings) * 100, 1)
        concentration = (
            f"Top 3 named employers account for {top3_count}/{total_postings} postings ({share}%)."
        )
        if undisclosed_emp:
            concentration += f" ({undisclosed_emp} postings had undisclosed employer names.)"

    recency_summary = (
        f"{recent_7d} posted in last 7 days; {recent_30d} posted in last 30 days "
        f"out of {total_postings} unique postings."
    )

    demand = DemandAnalysis(
        total_unique_postings=total_postings,
        recency_summary=recency_summary,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        top_employers=top_employers,
        location_distribution=location_dist,
        hiring_concentration=concentration,
    )

    # Compensation
    disclosed_count = len(all_midpoints)
    disclosed_pct = round((disclosed_count / total_postings) * 100, 1) if total_postings else 0.0
    assumptions: list[str] = [
        f"All disclosed salaries normalized to annual {target_currency.upper()}."
    ]
    if hourly_converted > 0:
        assumptions.append(
            f"{hourly_converted} hourly posting(s) annualized assuming {HOURS_PER_YEAR:,} hours/year (40 hrs/week × 52 weeks)."
        )
    if fx_converted > 0:
        assumptions.append(
            f"{fx_converted} posting(s) converted across currencies using static reference FX rates relative to USD."
        )
    if disclosed_count == 0:
        assumptions.append("No salary figures were disclosed in the fetched postings; no estimates were fabricated.")

    if disclosed_count > 0:
        sorted_mids = sorted(all_midpoints)
        comp = CompensationAnalysis(
            currency=target_currency.upper(),
            period="annual",
            disclosed_count=disclosed_count,
            disclosed_percentage=disclosed_pct,
            min_salary=round(min(all_mins), 2),
            max_salary=round(max(all_maxs), 2),
            median_salary=round(_percentile(sorted_mids, 50), 2),
            p25_salary=round(_percentile(sorted_mids, 25), 2),
            p75_salary=round(_percentile(sorted_mids, 75), 2),
            hourly_converted_count=hourly_converted,
            assumptions=assumptions,
        )
    else:
        comp = CompensationAnalysis(
            currency=target_currency.upper(),
            period="annual",
            disclosed_count=0,
            disclosed_percentage=0.0,
            assumptions=assumptions,
        )

    # Skills
    top_skills = [
        SkillStat(
            skill=skill,
            count=cnt,
            percentage=round((cnt / total_postings) * 100, 1) if total_postings else 0.0,
            evidence_count=cnt,
        )
        for skill, cnt in all_skills.most_common(15)
    ]
    skills_analysis = SkillsAnalysis(
        total_postings_analyzed=total_postings,
        top_skills=top_skills,
        normalization_merges_applied=sorted(all_merges),
    )

    return demand, comp, skills_analysis


def format_currency(amount: float | None, currency: str) -> str:
    """Format a numeric salary cleanly with currency symbol."""
    if amount is None:
        return "N/A"
    sym = CURRENCY_SYMBOLS.get(currency.upper(), f"{currency.upper()} ")
    return f"{sym}{amount:,.0f}"
