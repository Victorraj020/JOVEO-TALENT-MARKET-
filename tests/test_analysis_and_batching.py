"""Tests for deduplication, salary normalization, skill extraction, and >200 batching."""

from __future__ import annotations

from scout.analysis import (
    analyze_batch,
    deduplicate_postings,
    extract_skills_for_posting,
    is_posting_relevant,
    merge_batch_results,
    normalize_posting_salary,
    split_into_batches,
)
from scout.jobs_api import extract_salary_from_text
from scout.models import JobPosting


def test_relevance_filter_drops_unrelated_titles():
    match = JobPosting(posting_id="1", title="Data Analyst", location="Remote", description="SQL")
    miss = JobPosting(posting_id="2", title="Registered Nurse", location="Remote", description="Patient care")
    assert is_posting_relevant(match, "Data Analyst", "Bangalore") is True
    assert is_posting_relevant(miss, "Data Analyst", "Bangalore") is False


def test_deduplication_by_id_and_normalized_key():
    p1 = JobPosting(posting_id="101", title="Data Analyst", employer="Acme", location="Bangalore")
    p2 = JobPosting(posting_id="101", title="Data Analyst", employer="Acme", location="Bangalore")
    p3 = JobPosting(posting_id="999", title=" data  analyst ", employer="ACME", location="bangalore ")
    p4 = JobPosting(posting_id="102", title="Senior Data Analyst", employer="Acme", location="Bangalore")

    unique, removed = deduplicate_postings([p1, p2, p3, p4])
    assert len(unique) == 2
    assert removed == 2


def test_salary_normalization_hourly_and_currency():
    hourly_us = JobPosting(
        posting_id="h1",
        title="Contract Analyst",
        salary_min=50.0,
        salary_max=60.0,
        salary_currency="USD",
        salary_period="hourly",
    )
    ann_min, ann_max, was_hourly, was_fx = normalize_posting_salary(hourly_us, "USD")
    assert was_hourly is True
    assert was_fx is False
    assert ann_min == 50.0 * 2080
    assert ann_max == 60.0 * 2080


def test_missing_salary_handling():
    no_sal = JobPosting(posting_id="n1", title="Analyst", description="SQL and Python")
    batch_out = analyze_batch([no_sal], target_currency="USD")
    demand, comp, _ = merge_batch_results([batch_out], target_currency="USD")
    assert comp.disclosed_count == 0
    assert comp.median_salary is None
    assert comp.disclosed_percentage == 0.0


def test_skill_normalization_and_single_count_per_posting():
    p = JobPosting(
        posting_id="s1",
        title="ML Engineer (Postgres / JS / TS)",
        description=(
            "We need ML, Machine Learning, Postgres, PostgreSQL, JS, JavaScript, TS, TypeScript. "
            "ML and Postgres are critical."
        ),
    )
    skills, merges = extract_skills_for_posting(p)
    assert {"Machine Learning", "PostgreSQL", "JavaScript", "TypeScript"}.issubset(skills)
    assert len(merges) >= 1

    batch_out = analyze_batch([p], target_currency="USD")
    _, _, skills_analysis = merge_batch_results([batch_out], target_currency="USD")
    for stat in skills_analysis.top_skills:
        assert stat.count == 1
        assert stat.percentage == 100.0


def test_batch_splitting_above_200_and_exact_aggregation():
    postings = [
        JobPosting(
            posting_id=f"b-{i}",
            title="Data Analyst",
            employer=f"Employer {i % 5}",
            location="Bangalore",
            description="Python, SQL, and Tableau",
            salary_min=1000000.0,
            salary_max=1400000.0,
            salary_currency="INR",
            salary_period="annual",
        )
        for i in range(215)
    ]

    batches = split_into_batches(postings, batch_size=50, split_threshold=200)
    assert len(batches) == 5
    assert [len(b) for b in batches] == [50, 50, 50, 50, 15]

    batch_outputs = [analyze_batch(b, target_currency="INR") for b in batches]
    demand, comp, skills = merge_batch_results(batch_outputs, target_currency="INR")

    assert demand.total_unique_postings == 215
    assert comp.disclosed_count == 215
    assert comp.median_salary == 1200000.0
    python_stat = next(s for s in skills.top_skills if s.skill == "Python")
    assert python_stat.count == 215
    assert python_stat.percentage == 100.0


def test_extract_salary_from_text_annual_and_hourly():
    s_min, s_max, cur, period = extract_salary_from_text("Compensation: $110,000 - $145,000 per year plus bonus.")
    assert (s_min, s_max, cur, period) == (110000.0, 145000.0, "USD", "annual")

    h_min, h_max, h_cur, h_period = extract_salary_from_text("Pay rate: $45 - $60/hr")
    assert (h_min, h_max, h_cur, h_period) == (45.0, 60.0, "USD", "hourly")

