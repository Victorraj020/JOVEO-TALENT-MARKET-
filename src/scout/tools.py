"""LangChain @tool definitions and tool-binding helpers for job search."""

from __future__ import annotations

import json
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool

from scout.config import get_settings
from scout.jobs_api import AdzunaAPIError, AdzunaClient, AdzunaConfigError, FreePublicJobsClient

# Optional injectable client for unit tests without live HTTP
_OVERRIDE_CLIENT: AdzunaClient | None = None


def set_jobs_client_override(client: AdzunaClient | None) -> None:
    """Allow tests to inject a mock-backed AdzunaClient."""
    global _OVERRIDE_CLIENT
    _OVERRIDE_CLIENT = client


@tool("search_adzuna_jobs")
def search_adzuna_jobs(
    query: str,
    location: str = "",
    country_code: str = "us",
    max_results: int = 50,
) -> str:
    """Search real job postings from the Adzuna Jobs API.

    Args:
        query: Job role or title keywords (e.g., "Data Analyst").
        location: City, state, or region (e.g., "Bangalore", "Austin, TX").
        country_code: 2-letter Adzuna country code (e.g., "in", "us", "gb").
        max_results: Maximum number of postings to retrieve (1-100).

    Returns:
        JSON string containing normalized job postings and any error/warning metadata.
    """
    if _OVERRIDE_CLIENT is not None:
        client: Any = _OVERRIDE_CLIENT
    else:
        settings = get_settings()
        if settings.jobs_provider == "free_public" or (
            settings.jobs_provider == "auto" and not settings.has_adzuna_credentials
        ):
            client = FreePublicJobsClient()
        else:
            client = AdzunaClient()
    try:
        postings = client.search_jobs(
            query=query,
            location=location,
            country=country_code,
            max_results=max_results,
        )
        payload: dict[str, Any] = {
            "ok": True,
            "count": len(postings),
            "postings": [p.model_dump() for p in postings],
            "error": None,
        }
        return json.dumps(payload)
    except (AdzunaConfigError, AdzunaAPIError) as exc:
        return json.dumps(
            {
                "ok": False,
                "count": 0,
                "postings": [],
                "error": str(exc),
            }
        )


def bind_jobs_tool(llm: BaseChatModel) -> Any:
    """Bind the Adzuna jobs search tool to a LangChain chat model."""
    return llm.bind_tools([search_adzuna_jobs])

