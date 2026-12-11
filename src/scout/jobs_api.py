"""Adzuna Jobs API client with error handling, pagination, and normalization."""

from __future__ import annotations

import html
import math
import re
import time
from typing import Any
import httpx

from scout.config import COUNTRY_CURRENCY_MAP, Settings, get_settings
from scout.logging_utils import get_logger
from scout.models import JobPosting, SalaryPeriod

logger = get_logger(__name__)


class AdzunaConfigError(RuntimeError):
    """Raised when Adzuna API credentials are missing or invalid."""


class AdzunaAPIError(RuntimeError):
    """Raised when Adzuna API fails after retries."""


LOCATION_COUNTRY_HINTS: dict[str, str] = {
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "gurgaon": "in",
    "noida": "in",
    "usa": "us",
    "united states": "us",
    "texas": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "california": "us",
    "san francisco": "us",
    "new york": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
    "uk": "gb",
    "united kingdom": "gb",
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "canada": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    "australia": "au",
    "sydney": "au",
    "melbourne": "au",
    "singapore": "sg",
    "germany": "de",
    "berlin": "de",
    "munich": "de",
    "france": "fr",
    "paris": "fr",
    "netherlands": "nl",
    "amsterdam": "nl",
}


def infer_country_code(location: str, default_country: str = "us") -> str:
    """Infer Adzuna 2-letter country code from a location string."""
    loc_lower = location.strip().lower()
    for hint, code in LOCATION_COUNTRY_HINTS.items():
        if hint in loc_lower:
            return code
    return default_country if default_country in COUNTRY_CURRENCY_MAP else "us"


def _infer_salary_period(salary_min: float | None, salary_max: float | None, title: str, desc: str) -> SalaryPeriod:
    """Distinguish hourly vs monthly vs annual compensation conservatively."""
    val = salary_min if salary_min is not None else salary_max
    if val is None or val <= 0:
        return "unknown"
    text = f"{title} {desc}".lower()
    if val < 300:
        return "hourly"
    if ("per hour" in text or "/hr" in text or "hourly" in text) and val < 500:
        return "hourly"
    if ("per month" in text or "/month" in text or "monthly" in text) and val < 25000:
        return "monthly"
    return "annual"


def normalize_adzuna_job(raw: dict[str, Any], country_code: str) -> JobPosting:
    """Convert a raw Adzuna job JSON object into a normalized JobPosting."""
    posting_id = str(raw.get("id") or "").strip()
    title = str(raw.get("title") or "Untitled Role").strip()

    company_obj = raw.get("company")
    employer = "Undisclosed Employer"
    if isinstance(company_obj, dict):
        name = str(company_obj.get("display_name") or "").strip()
        if name:
            employer = name
    elif isinstance(company_obj, str) and company_obj.strip():
        employer = company_obj.strip()

    location_obj = raw.get("location")
    location = ""
    if isinstance(location_obj, dict):
        location = str(location_obj.get("display_name") or "").strip()
    elif isinstance(location_obj, str):
        location = location_obj.strip()

    description = str(raw.get("description") or "").strip()
    posted_date = str(raw.get("created") or "").strip() or None
    url = str(raw.get("redirect_url") or "").strip() or None

    def _to_float(v: Any) -> float | None:
        if v is None:
            return None
        try:
            f = float(v)
            return f if math.isfinite(f) and f > 0 else None
        except (TypeError, ValueError):
            return None

    salary_min = _to_float(raw.get("salary_min"))
    salary_max = _to_float(raw.get("salary_max"))
    currency = COUNTRY_CURRENCY_MAP.get(country_code.lower(), "USD")
    period = _infer_salary_period(salary_min, salary_max, title, description)

    return JobPosting(
        posting_id=posting_id or f"adzuna-{abs(hash((title, employer, location)))}",
        source="adzuna",
        title=title,
        employer=employer,
        location=location,
        description=description,
        posted_date=posted_date,
        url=url,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=currency if (salary_min or salary_max) else None,
        salary_period=period,
    )


class AdzunaClient:
    """HTTP client for the Adzuna Jobs Search API."""

    BASE_URL = "https://api.adzuna.com/v1/api/jobs"

    def __init__(
        self,
        app_id: str | None = None,
        app_key: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings: Settings = get_settings()
        self.app_id = (app_id if app_id is not None else settings.adzuna_app_id).strip()
        self.app_key = (app_key if app_key is not None else settings.adzuna_app_key).strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client

    def _validate_credentials(self) -> None:
        if (
            not self.app_id
            or not self.app_key
            or "your_adzuna" in self.app_id.lower()
            or "your_adzuna" in self.app_key.lower()
        ):
            raise AdzunaConfigError(
                "Adzuna API credentials are missing. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
            )

    def _fetch_page(
        self,
        client: httpx.Client,
        country: str,
        page: int,
        query: str,
        location: str,
        results_per_page: int,
    ) -> dict[str, Any]:
        url = f"{self.BASE_URL}/{country.lower()}/search/{page}"
        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": results_per_page,
            "what": query,
            "content-type": "application/json",
        }
        if location and location.lower() not in {"any", "remote", "anywhere"}:
            params["where"] = location

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.get(url, params=params, timeout=self.timeout_seconds)
                if resp.status_code == 429:
                    wait_s = min(4.0, 1.0 * (attempt + 1))
                    logger.warning("Adzuna rate limit (429)", extra={"extra_fields": {"attempt": attempt + 1}})
                    if attempt < self.max_retries:
                        time.sleep(wait_s)
                        continue
                    raise AdzunaAPIError("Adzuna API rate limit exceeded (HTTP 429).")
                if resp.status_code in (401, 403):
                    raise AdzunaConfigError(f"Adzuna authentication failed (HTTP {resp.status_code}).")
                if resp.status_code >= 500:
                    if attempt < self.max_retries:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    raise AdzunaAPIError(f"Adzuna server error (HTTP {resp.status_code}).")
                if resp.status_code >= 400:
                    raise AdzunaAPIError(f"Adzuna client error (HTTP {resp.status_code}): {resp.text[:200]}")

                data = resp.json()
                if not isinstance(data, dict) or "results" not in data or not isinstance(data["results"], list):
                    raise AdzunaAPIError("Invalid Adzuna API response format: missing 'results' list.")
                return data
            except httpx.TimeoutException as exc:
                last_err = exc
                logger.warning("Adzuna request timeout", extra={"extra_fields": {"attempt": attempt + 1}})
                if attempt >= self.max_retries:
                    raise AdzunaAPIError(f"Adzuna API request timed out after {self.max_retries + 1} attempts.") from exc
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    raise AdzunaAPIError(f"Adzuna HTTP transport error: {exc}") from exc
            except ValueError as exc:
                raise AdzunaAPIError(f"Invalid JSON returned by Adzuna API: {exc}") from exc

        raise AdzunaAPIError(f"Adzuna API failed: {last_err}")

    def search_jobs(
        self,
        query: str,
        location: str = "",
        country: str | None = None,
        max_results: int = 50,
    ) -> list[JobPosting]:
        """Search Adzuna across paginated pages up to max_results and return normalized postings."""
        self._validate_credentials()
        country_code = (country or infer_country_code(location)).lower()
        per_page = min(50, max(1, max_results))
        total_pages = max(1, math.ceil(max_results / per_page))

        postings: list[JobPosting] = []
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client()
        try:
            for page in range(1, total_pages + 1):
                data = self._fetch_page(
                    client=client,
                    country=country_code,
                    page=page,
                    query=query,
                    location=location,
                    results_per_page=per_page,
                )
                results = data.get("results", [])
                if not results:
                    break
                for item in results:
                    if isinstance(item, dict):
                        postings.append(normalize_adzuna_job(item, country_code))
                        if len(postings) >= max_results:
                            break
                if len(postings) >= max_results or len(results) < per_page:
                    break
        finally:
            if owns_client:
                client.close()

        return postings


_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", html.unescape(text or ""))).strip()


class FreePublicJobsClient:
    """Zero-key public jobs client using Remotive & Arbeitnow (no credit card or API key required)."""

    REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
    ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"

    def __init__(self, timeout_seconds: float = 15.0, http_client: httpx.Client | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def search_jobs(
        self,
        query: str,
        location: str = "",
        country: str | None = None,
        max_results: int = 50,
    ) -> list[JobPosting]:
        """Fetch live job postings from Remotive and Arbeitnow without requiring API keys."""
        postings: list[JobPosting] = []
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client()
        query_terms = [t.lower() for t in query.split() if len(t) > 1]
        loc_lower = location.strip().lower()
        provider_errors: list[str] = []
        succeeded_providers = 0

        try:
            # 1. Remotive search
            try:
                resp = client.get(
                    self.REMOTIVE_URL,
                    params={"search": query, "limit": min(max_results, 50)},
                    timeout=self.timeout_seconds,
                )
                if resp.status_code == 200:
                    succeeded_providers += 1
                    data = resp.json()
                    jobs = data.get("jobs", [])
                    # If exact multi-word query yields 0, retry with the last keyword (e.g. "Junior software" -> "software")
                    if not jobs and len(query_terms) > 1:
                        resp2 = client.get(
                            self.REMOTIVE_URL,
                            params={"search": query_terms[-1], "limit": min(max_results, 50)},
                            timeout=self.timeout_seconds,
                        )
                        if resp2.status_code == 200:
                            jobs = resp2.json().get("jobs", [])
                    for item in jobs:
                        if not isinstance(item, dict):
                            continue
                        loc_str = str(item.get("candidate_required_location") or "Remote").strip()
                        postings.append(
                            JobPosting(
                                posting_id=f"remotive-{item.get('id', '')}",
                                source="remotive",
                                title=str(item.get("title") or "Untitled Role").strip(),
                                employer=str(item.get("company_name") or "Undisclosed Employer").strip(),
                                location=loc_str,
                                description=_strip_html(str(item.get("description") or "")),
                                posted_date=str(item.get("publication_date") or "").strip() or None,
                                url=str(item.get("url") or "").strip() or None,
                            )
                        )
                        if len(postings) >= max_results:
                            break
                else:
                    provider_errors.append(f"Remotive HTTP {resp.status_code}")
            except Exception as exc:
                provider_errors.append(f"Remotive: {exc}")
                logger.warning("Remotive fetch warning", extra={"extra_fields": {"error": str(exc)}})

            # 2. Arbeitnow search if more results needed
            if len(postings) < max_results:
                try:
                    resp = client.get(self.ARBEITNOW_URL, timeout=self.timeout_seconds)
                    if resp.status_code == 200:
                        succeeded_providers += 1
                        data = resp.json()
                        for item in data.get("data", []):
                            if not isinstance(item, dict):
                                continue
                            title = str(item.get("title") or "").strip()
                            desc = _strip_html(str(item.get("description") or ""))
                            item_loc = str(item.get("location") or "").strip()
                            haystack = f"{title} {desc}".lower()
                            if query_terms and not any(t in haystack for t in query_terms):
                                continue
                            if loc_lower and loc_lower not in {"any", "remote", "anywhere"}:
                                if loc_lower not in item_loc.lower() and not item.get("remote"):
                                    continue
                            postings.append(
                                JobPosting(
                                    posting_id=f"arbeitnow-{item.get('slug', '')}",
                                    source="arbeitnow",
                                    title=title or "Untitled Role",
                                    employer=str(item.get("company_name") or "Undisclosed Employer").strip(),
                                    location=item_loc or ("Remote" if item.get("remote") else ""),
                                    description=desc,
                                    posted_date=str(item.get("created_at") or "").strip() or None,
                                    url=str(item.get("url") or "").strip() or None,
                                )
                            )
                            if len(postings) >= max_results:
                                break
                    else:
                        provider_errors.append(f"Arbeitnow HTTP {resp.status_code}")
                except Exception as exc:
                    provider_errors.append(f"Arbeitnow: {exc}")
                    logger.warning("Arbeitnow fetch warning", extra={"extra_fields": {"error": str(exc)}})
        finally:
            if owns_client:
                client.close()

        if succeeded_providers == 0 and provider_errors:
            raise AdzunaAPIError(
                "Unable to reach public jobs APIs (" + "; ".join(provider_errors) + "). "
                "Ensure the app is running with outbound internet access."
            )

        return postings[:max_results]


