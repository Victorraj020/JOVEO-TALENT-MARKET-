"""Tests for AdzunaClient error handling, timeouts, rate limits, and @tool binding."""

from __future__ import annotations

import json
import httpx
import pytest

from scout.jobs_api import AdzunaAPIError, AdzunaClient, AdzunaConfigError, FreePublicJobsClient
from scout.tools import search_adzuna_jobs, set_jobs_client_override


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

    raw_json = search_adzuna_jobs.invoke(
        {"query": "Data Analyst", "location": "Bangalore", "country_code": "in", "max_results": 10}
    )
    parsed = json.loads(raw_json)
    assert parsed["ok"] is True
    assert parsed["count"] == 1
    assert parsed["postings"][0]["employer"] == "Acme"


def test_free_public_jobs_client_normalizes_remotive_and_arbeitnow():
    def handler(request: httpx.Request) -> httpx.Response:
        if "remotive.com" in str(request.url):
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
        return httpx.Response(200, json={"data": []})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = FreePublicJobsClient(http_client=mock_http)
    postings = client.search_jobs("Data Analyst", "Remote", max_results=10)
    assert len(postings) == 1
    assert postings[0].source == "remotive"
    assert postings[0].employer == "RemoteCo"
    assert postings[0].description == "Python and SQL"

