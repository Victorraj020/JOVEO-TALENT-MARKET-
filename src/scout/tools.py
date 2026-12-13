"""LangChain @tool definitions and tool-binding helpers for job search."""

from __future__ import annotations

import json
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool

from scout.config import get_settings
from scout.jobs_api import (
    AdzunaAPIError,
    AdzunaClient,
    AdzunaConfigError,
    OpenWebNinjaJSearchClient,
    PublicJobsClient,
)

# Optional injectable client for unit tests without live HTTP
_OVERRIDE_CLIENT: Any = None


def set_jobs_client_override(client: Any | None) -> None:
    """Allow tests to inject a mock-backed jobs client."""
    global _OVERRIDE_CLIENT
    _OVERRIDE_CLIENT = client


def _resolve_jobs_client() -> Any:
    if _OVERRIDE_CLIENT is not None:
        return _OVERRIDE_CLIENT
    settings = get_settings()
    provider = settings.jobs_provider
    if provider == "adzuna":
        return AdzunaClient()
    if provider == "jsearch" or (provider == "auto" and settings.has_openwebninja_credentials):
        return OpenWebNinjaJSearchClient()
    if provider == "auto" and settings.has_adzuna_credentials:
        return AdzunaClient()
    return PublicJobsClient()


@tool("search_job_postings")
def search_job_postings(
    query: str,
    location: str = "",
    country_code: str = "us",
    max_results: int = 50,
) -> str:
    """Search real job postings from public no-login job boards (and Adzuna if configured).

    Args:
        query: Job role or title keywords (e.g., "Data Analyst").
        location: City, state, or region (e.g., "Bangalore", "Austin, TX").
        country_code: 2-letter country hint (e.g., "in", "us", "gb").
        max_results: Maximum number of postings to retrieve (1-100).

    Returns:
        JSON string containing normalized job postings and any error/warning metadata.
    """
    client = _resolve_jobs_client()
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
            "provider": getattr(postings[0], "source", None) if postings else type(client).__name__,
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


# Assessment/tool-calling alias kept so older tests and prompts still resolve.
search_adzuna_jobs = search_job_postings


def bind_jobs_tool(llm: BaseChatModel) -> Any:
    """Bind the jobs search tool to a LangChain chat model."""
    return llm.bind_tools([search_job_postings])
