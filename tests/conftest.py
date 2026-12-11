"""Shared pytest fixtures for mocked Adzuna API and LLM calls."""

from __future__ import annotations

from typing import Any
import pytest

from scout.jobs_api import AdzunaClient
from scout.models import JobPosting
from scout.tools import set_jobs_client_override


class FakeAdzunaClient(AdzunaClient):
    """In-memory mock AdzunaClient returning deterministic postings by query/attempt."""

    def __init__(self, pages_by_call: list[list[JobPosting]] | None = None) -> None:
        super().__init__(app_id="test_id", app_key="test_key")
        self.pages_by_call = pages_by_call or []
        self.calls: list[dict[str, Any]] = []

    def search_jobs(
        self,
        query: str,
        location: str = "",
        country: str | None = None,
        max_results: int = 50,
    ) -> list[JobPosting]:
        idx = len(self.calls)
        self.calls.append(
            {
                "query": query,
                "location": location,
                "country": country,
                "max_results": max_results,
            }
        )
        if idx < len(self.pages_by_call):
            return self.pages_by_call[idx][:max_results]
        if self.pages_by_call:
            return self.pages_by_call[-1][:max_results]
        return []


def make_sample_postings(count: int, prefix: str = "Data Analyst") -> list[JobPosting]:
    """Generate deterministic JobPosting fixtures for tests."""
    postings: list[JobPosting] = []
    for i in range(count):
        has_salary = i % 2 == 0
        postings.append(
            JobPosting(
                posting_id=f"job-{i}",
                source="adzuna",
                title=f"{prefix} {i % 3}",
                employer=f"Company {i % 4}" if i % 5 != 0 else "Undisclosed Employer",
                location="Bangalore, India" if i % 2 == 0 else "Bengaluru, India",
                description=(
                    "Looking for Python, SQL, Postgres, and ML skills. "
                    "Experience with Tableau and JS is a plus. Python is required."
                ),
                posted_date="2026-12-05T10:00:00Z",
                url=f"https://example.com/jobs/{i}",
                salary_min=1200000.0 if has_salary else None,
                salary_max=1800000.0 if has_salary else None,
                salary_currency="INR" if has_salary else None,
                salary_period="annual" if has_salary else "unknown",
            )
        )
    return postings


@pytest.fixture(autouse=True)
def reset_tool_override():
    """Ensure global tool client override is cleared after every test."""
    yield
    set_jobs_client_override(None)

