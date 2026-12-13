"""Tests for AdzunaClient error handling, timeouts, rate limits, and @tool binding."""

from __future__ import annotations

import json
import httpx
import pytest

from scout.jobs_api import AdzunaAPIError, AdzunaClient, AdzunaConfigError, PublicJobsClient
from scout.tools import search_job_postings, set_jobs_client_override


def test_missing_adzuna_credentials_raises_config_error(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    client = AdzunaClient(app_id="", app_key="")
    with pytest.raises(AdzunaConfigError):
        client.search_jobs("Data Analyst", "Bangalore")


def test_adzuna_rate_limit_429_raises_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limit exceeded")

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(app_id="id", app_key="key", max_retries=0, http_client=mock_http)
    with pytest.raises(AdzunaAPIError, match="429"):
        client.search_jobs("Data Analyst", "London", country="gb")


def test_adzuna_timeout_raises_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(app_id="id", app_key="key", max_retries=0, http_client=mock_http)
    with pytest.raises(AdzunaAPIError, match="timed out"):
        client.search_jobs("Data Analyst", "London", country="gb")


def test_adzuna_invalid_response_schema_raises_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "structure"})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(app_id="id", app_key="key", max_retries=0, http_client=mock_http)
    with pytest.raises(AdzunaAPIError, match="missing 'results'"):
        client.search_jobs("Data Analyst", "London", country="gb")


def test_langchain_tool_wraps_client_cleanly():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "123",
                        "title": "Data Analyst",
                        "company": {"display_name": "Acme"},
                        "location": {"display_name": "Bangalore"},
                        "description": "Python and SQL",
                        "salary_min": 1000000,
                        "salary_max": 1500000,
                        "redirect_url": "https://adzuna.example/123",
                    }
                ]
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(app_id="id", app_key="key", http_client=mock_http)
    set_jobs_client_override(client)

    raw_json = search_job_postings.invoke(
        {"query": "Data Analyst", "location": "Bangalore", "country_code": "in", "max_results": 10}
    )
    parsed = json.loads(raw_json)
    assert parsed["ok"] is True
    assert parsed["count"] == 1
    assert parsed["postings"][0]["employer"] == "Acme"


def test_public_jobs_client_normalizes_remotive_and_jobicy_salary():
    def handler(request: httpx.Request) -> httpx.Response:
        host = str(request.url)
        if "remotive.com" in host:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 42,
                            "title": "Data Analyst",
                            "company_name": "RemoteCo",
                            "candidate_required_location": "Worldwide",
                            "description": "<p>Python and SQL</p>",
                            "publication_date": "2026-12-10T00:00:00",
                            "url": "https://remotive.com/job/42",
                        }
                    ]
                },
            )
        if "jobicy.com" in host:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 99,
                            "jobTitle": "Senior Data Analyst",
                            "companyName": "JobicyCo",
                            "jobGeo": "USA",
                            "jobDescription": "<p>SQL and Tableau</p>",
                            "pubDate": "2026-12-10T00:00:00",
                            "url": "https://jobicy.com/jobs/99",
                            "salaryMin": 90000,
                            "salaryMax": 120000,
                            "salaryCurrency": "USD",
                            "salaryPeriod": "yearly",
                        }
                    ]
                },
            )
        if "remoteok.com" in host:
            return httpx.Response(200, json=[{"legal": "meta"}])
        if "himalayas.app" in host:
            return httpx.Response(200, json={"jobs": [], "nextCursor": None})
        return httpx.Response(200, json={"data": []})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = PublicJobsClient(http_client=mock_http)
    postings = client.search_jobs("Data Analyst", "Remote", max_results=10)
    sources = {p.source for p in postings}
    assert "remotive" in sources
    assert "jobicy" in sources
    remotive = next(p for p in postings if p.source == "remotive")
    assert remotive.employer == "RemoteCo"
    assert remotive.description == "Python and SQL"
    jobicy = next(p for p in postings if p.source == "jobicy")
    assert jobicy.salary_min == 90000
    assert jobicy.salary_currency == "USD"

