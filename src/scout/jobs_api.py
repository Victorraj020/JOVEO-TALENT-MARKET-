"""Jobs API clients: optional Adzuna plus no-login public job boards."""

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
_DESC_SALARY_RANGE_RE = re.compile(
    r"(?P<sym>[$£€₹])\s*(?P<min>\d{2,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<kmin>k|K)?\s*(?:-|to|–|—)\s*(?:[$£€₹])?\s*(?P<max>\d{2,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<kmax>k|K)?(?:\s*(?:/|per\s+)?(?P<unit>hr|hour|yr|year|annum|month))?",
    re.IGNORECASE,
)
_SYM_CURRENCY = {"$": "USD", "£": "GBP", "€": "EUR", "₹": "INR"}


def extract_salary_from_text(text: str) -> tuple[float | None, float | None, str | None, SalaryPeriod]:
    """Extract explicit salary range from job description text without inventing figures."""
    if not text:
        return None, None, None, "unknown"
    match = _DESC_SALARY_RANGE_RE.search(text)
    if not match:
        return None, None, None, "unknown"
    sym = match.group("sym")
    raw_min = match.group("min")
    k_min = match.group("kmin")
    raw_max = match.group("max")
    k_max = match.group("kmax")
    unit = match.group("unit")
    try:
        v_min = float(raw_min.replace(",", "")) * (1000.0 if k_min else 1.0)
        v_max = float(raw_max.replace(",", "")) * (1000.0 if k_max else 1.0)
    except ValueError:
        return None, None, None, "unknown"
    if v_min <= 0 or v_max < v_min:
        return None, None, None, "unknown"
    unit_low = (unit or "").lower()
    if unit_low in {"hr", "hour"} or v_max < 300:
        period: SalaryPeriod = "hourly"
    elif unit_low == "month":
        period = "monthly"
    else:
        period = "annual"
    return v_min, v_max, _SYM_CURRENCY.get(sym, "USD"), period
PUBLIC_USER_AGENT = "JoveoTalentScout/1.0 (internship-assessment; no-auth public boards)"


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", html.unescape(text or ""))).strip()


def _to_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(str(v).replace(",", ""))
        return f if math.isfinite(f) and f > 0 else None
    except (TypeError, ValueError):
        return None


def _period_from_label(label: str | None) -> SalaryPeriod | None:
    if not label:
        return None
    low = str(label).lower()
    if "hour" in low:
        return "hourly"
    if "month" in low:
        return "monthly"
    if "year" in low or "annual" in low:
        return "annual"
    return None


def _attach_salary(
    posting: JobPosting,
    salary_min: Any = None,
    salary_max: Any = None,
    currency: str | None = None,
    period_label: str | None = None,
) -> JobPosting:
    """Fill salary fields from structured API values or conservative text extraction."""
    smin = _to_float(salary_min)
    smax = _to_float(salary_max)
    if smin is None and smax is None:
        smin, smax, currency, inferred_period = _extract_salary_from_text(posting.description)
        if inferred_period != "unknown":
            posting.salary_period = inferred_period
    else:
        posting.salary_period = _period_from_label(period_label) or _infer_salary_period(
            smin, smax, posting.title, posting.description
        )
    posting.salary_min = smin
    posting.salary_max = smax
    if smin or smax:
        posting.salary_currency = (currency or posting.salary_currency or "USD").upper()
        if posting.salary_currency.startswith("$"):
            posting.salary_currency = "USD"
    return posting


_SALARY_RANGE_RE = re.compile(
    r"(?P<cur>USD|INR|GBP|EUR|CAD|AUD|SGD|\$|₹|£|€)\s*(?P<min>\d[\d,]*(?:\.\d+)?)\s*(?:k)?\s*(?:-|to|–|—)\s*"
    r"(?:USD|INR|GBP|EUR|CAD|AUD|SGD|\$|₹|£|€)?\s*(?P<max>\d[\d,]*(?:\.\d+)?)\s*(?P<k>k)?",
    re.IGNORECASE,
)
_LPA_RE = re.compile(
    r"(?P<min>\d+(?:\.\d+)?)\s*(?:-|to|–)?\s*(?P<max>\d+(?:\.\d+)?)?\s*(?:lpa|lakhs?\s+per\s+annum)",
    re.IGNORECASE,
)


def _extract_salary_from_text(text: str) -> tuple[float | None, float | None, str | None, SalaryPeriod]:
    """Parse a salary range from description text. Returns unknowns rather than guessing."""
    if not text:
        return None, None, None, "unknown"
    sample = text[:4000]
    m = _SALARY_RANGE_RE.search(sample)
    if m:
        cur_raw = m.group("cur").upper()
        cur_map = {"$": "USD", "₹": "INR", "£": "GBP", "€": "EUR"}
        currency = cur_map.get(m.group("cur"), cur_raw)
        smin = _to_float(m.group("min"))
        smax = _to_float(m.group("max"))
        if m.group("k") and smin is not None:
            smin *= 1000
        if m.group("k") and smax is not None:
            smax *= 1000
        period = "hourly" if (smin is not None and smin < 300) else "annual"
        return smin, smax, currency, period
    m = _LPA_RE.search(sample)
    if m:
        smin = _to_float(m.group("min"))
        smax = _to_float(m.group("max")) if m.group("max") else smin
        if smin is not None:
            smin *= 100000
        if smax is not None:
            smax *= 100000
        return smin, smax, "INR", "annual"
    return None, None, None, "unknown"


class PublicJobsClient:
    """No-login aggregator over Remotive, Jobicy, RemoteOK, Himalayas, and Arbeitnow.

    These boards are public JSON APIs (no app id, no OAuth). Coverage is strongest
    for remote/global listings; local classified boards like Adzuna still require keys.
    """

    REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
    ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"
    JOBICY_URL = "https://jobicy.com/api/v2/remote-jobs"
    REMOTEOK_URL = "https://remoteok.com/api"
    HIMALAYAS_URL = "https://himalayas.app/jobs/api"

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
        """Fetch live job postings from public boards without API keys."""
        from scout.analysis import is_posting_relevant

        postings: list[JobPosting] = []
        seen: set[str] = set()
        owns_client = self._http_client is None
        headers = {"User-Agent": PUBLIC_USER_AGENT, "Accept": "application/json"}
        client = self._http_client or httpx.Client(headers=headers)
        provider_errors: list[str] = []
        succeeded_providers = 0

        def _add(p: JobPosting) -> None:
            key = f"{p.source}|{p.posting_id}|{p.title.lower()}|{p.employer.lower()}"
            if key in seen:
                return
            if not is_posting_relevant(p, query, location, relax_location=True):
                return
            seen.add(key)
            postings.append(p)

        try:
            succeeded_providers += self._fetch_remotive(client, query, max_results, _add, provider_errors)
            if len(postings) < max_results:
                succeeded_providers += self._fetch_jobicy(client, query, max_results, _add, provider_errors)
            if len(postings) < max_results:
                succeeded_providers += self._fetch_remoteok(client, query, max_results, _add, provider_errors)
            if len(postings) < max_results:
                succeeded_providers += self._fetch_himalayas(client, query, max_results, _add, provider_errors)
            if len(postings) < max_results:
                succeeded_providers += self._fetch_arbeitnow(client, query, location, max_results, _add, provider_errors)
        finally:
            if owns_client:
                client.close()

        if succeeded_providers == 0 and provider_errors:
            raise AdzunaAPIError(
                "Unable to reach public jobs APIs (" + "; ".join(provider_errors) + "). "
                "Ensure the app is running with outbound internet access."
            )

        # Prefer stricter location matches first, then fill with remote/global hits.
        strict = [p for p in postings if is_posting_relevant(p, query, location, relax_location=False)]
        if strict:
            return strict[:max_results]
        return postings[:max_results]

    def _ok(self, resp: httpx.Response, name: str, errors: list[str]) -> bool:
        if resp.status_code == 200:
            return True
        errors.append(f"{name} HTTP {resp.status_code}")
        return False

    def _fetch_remotive(self, client: httpx.Client, query: str, max_results: int, add, errors: list[str]) -> int:
        try:
            resp = client.get(
                self.REMOTIVE_URL,
                params={"search": query, "limit": min(max_results, 50)},
                timeout=self.timeout_seconds,
            )
            if not self._ok(resp, "Remotive", errors):
                return 0
            for item in resp.json().get("jobs", []):
                if not isinstance(item, dict):
                    continue
                posting = JobPosting(
                    posting_id=f"remotive-{item.get('id', '')}",
                    source="remotive",
                    title=str(item.get("title") or "Untitled Role").strip(),
                    employer=str(item.get("company_name") or "Undisclosed Employer").strip() or "Undisclosed Employer",
                    location=str(item.get("candidate_required_location") or "Remote").strip(),
                    description=_strip_html(str(item.get("description") or "")),
                    posted_date=str(item.get("publication_date") or "").strip() or None,
                    url=str(item.get("url") or "").strip() or None,
                )
                add(_attach_salary(posting, item.get("salary"), None, None, None))
            return 1
        except Exception as exc:
            errors.append(f"Remotive: {exc}")
            logger.warning("Remotive fetch warning", extra={"extra_fields": {"error": str(exc)}})
            return 0

    def _fetch_jobicy(self, client: httpx.Client, query: str, max_results: int, add, errors: list[str]) -> int:
        try:
            tag = query.strip().replace(" ", "-")
            resp = client.get(
                self.JOBICY_URL,
                params={"count": min(max_results, 50), "tag": tag},
                timeout=self.timeout_seconds,
            )
            if not self._ok(resp, "Jobicy", errors):
                return 0
            for item in resp.json().get("jobs", []):
                if not isinstance(item, dict):
                    continue
                posting = JobPosting(
                    posting_id=f"jobicy-{item.get('id', '')}",
                    source="jobicy",
                    title=str(item.get("jobTitle") or "Untitled Role").strip(),
                    employer=str(item.get("companyName") or "Undisclosed Employer").strip() or "Undisclosed Employer",
                    location=str(item.get("jobGeo") or "Remote").strip(),
                    description=_strip_html(str(item.get("jobDescription") or item.get("jobExcerpt") or "")),
                    posted_date=str(item.get("pubDate") or "").strip() or None,
                    url=str(item.get("url") or "").strip() or None,
                )
                add(
                    _attach_salary(
                        posting,
                        item.get("salaryMin"),
                        item.get("salaryMax"),
                        item.get("salaryCurrency"),
                        item.get("salaryPeriod"),
                    )
                )
            return 1
        except Exception as exc:
            errors.append(f"Jobicy: {exc}")
            logger.warning("Jobicy fetch warning", extra={"extra_fields": {"error": str(exc)}})
            return 0

    def _fetch_remoteok(self, client: httpx.Client, query: str, max_results: int, add, errors: list[str]) -> int:
        try:
            resp = client.get(self.REMOTEOK_URL, timeout=self.timeout_seconds)
            if not self._ok(resp, "RemoteOK", errors):
                return 0
            payload = resp.json()
            if not isinstance(payload, list):
                errors.append("RemoteOK: unexpected JSON shape")
                return 0
            for item in payload:
                if not isinstance(item, dict) or not item.get("position"):
                    continue
                loc = item.get("location")
                if isinstance(loc, list):
                    loc = ", ".join(str(x) for x in loc)
                posting = JobPosting(
                    posting_id=f"remoteok-{item.get('id', '')}",
                    source="remoteok",
                    title=str(item.get("position") or "Untitled Role").strip(),
                    employer=str(item.get("company") or "Undisclosed Employer").strip() or "Undisclosed Employer",
                    location=str(loc or "Remote").strip(),
                    description=_strip_html(str(item.get("description") or "")),
                    posted_date=str(item.get("date") or "").strip() or None,
                    url=str(item.get("url") or item.get("apply_url") or "").strip() or None,
                )
                add(
                    _attach_salary(
                        posting,
                        item.get("salary_min"),
                        item.get("salary_max"),
                        "USD",
                        "annual",
                    )
                )
            return 1
        except Exception as exc:
            errors.append(f"RemoteOK: {exc}")
            logger.warning("RemoteOK fetch warning", extra={"extra_fields": {"error": str(exc)}})
            return 0

    def _fetch_himalayas(self, client: httpx.Client, query: str, max_results: int, add, errors: list[str]) -> int:
        try:
            cursor = None
            pages = 0
            while pages < 3:
                params: dict[str, Any] = {"limit": 20}
                if cursor:
                    params["cursor"] = cursor
                resp = client.get(self.HIMALAYAS_URL, params=params, timeout=self.timeout_seconds)
                if not self._ok(resp, "Himalayas", errors):
                    return 1 if pages else 0
                data = resp.json()
                for item in data.get("jobs", []):
                    if not isinstance(item, dict):
                        continue
                    restrictions = item.get("locationRestrictions") or []
                    loc = ", ".join(str(x) for x in restrictions) if isinstance(restrictions, list) else str(restrictions)
                    posting = JobPosting(
                        posting_id=f"himalayas-{item.get('guid') or item.get('slug') or item.get('title')}",
                        source="himalayas",
                        title=str(item.get("title") or "Untitled Role").strip(),
                        employer=str(item.get("companyName") or "Undisclosed Employer").strip() or "Undisclosed Employer",
                        location=loc or "Remote",
                        description=_strip_html(str(item.get("description") or item.get("excerpt") or "")),
                        posted_date=str(item.get("pubDate") or "").strip() or None,
                        url=str(item.get("applicationLink") or "").strip() or None,
                    )
                    add(
                        _attach_salary(
                            posting,
                            item.get("minSalary"),
                            item.get("maxSalary"),
                            item.get("currency"),
                            item.get("salaryPeriod"),
                        )
                    )
                cursor = data.get("nextCursor")
                pages += 1
                if not cursor:
                    break
            return 1
        except Exception as exc:
            errors.append(f"Himalayas: {exc}")
            logger.warning("Himalayas fetch warning", extra={"extra_fields": {"error": str(exc)}})
            return 0

    def _fetch_arbeitnow(self, client: httpx.Client, query: str, location: str, max_results: int, add, errors: list[str]) -> int:
        try:
            resp = client.get(self.ARBEITNOW_URL, timeout=self.timeout_seconds)
            if not self._ok(resp, "Arbeitnow", errors):
                return 0
            for item in resp.json().get("data", []):
                if not isinstance(item, dict):
                    continue
                item_loc = str(item.get("location") or "").strip()
                posting = JobPosting(
                    posting_id=f"arbeitnow-{item.get('slug', '')}",
                    source="arbeitnow",
                    title=str(item.get("title") or "Untitled Role").strip(),
                    employer=str(item.get("company_name") or "Undisclosed Employer").strip() or "Undisclosed Employer",
                    location=item_loc or ("Remote" if item.get("remote") else ""),
                    description=_strip_html(str(item.get("description") or "")),
                    posted_date=str(item.get("created_at") or "").strip() or None,
                    url=str(item.get("url") or "").strip() or None,
                )
                add(_attach_salary(posting))
            return 1
        except Exception as exc:
            errors.append(f"Arbeitnow: {exc}")
            logger.warning("Arbeitnow fetch warning", extra={"extra_fields": {"error": str(exc)}})
            return 0


# Backwards-compatible name used by older tests and docs.
FreePublicJobsClient = PublicJobsClient




class OpenWebNinjaJSearchClient:
    """Jobs client using OpenWeb Ninja JSearch API (x-api-key)."""

    SEARCH_URL = "https://api.openwebninja.com/jsearch/search"

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings: Settings = get_settings()
        self.api_key = (api_key if api_key is not None else settings.openwebninja_api_key).strip()
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def search_jobs(
        self,
        query: str,
        location: str = "",
        country: str | None = None,
        max_results: int = 50,
    ) -> list[JobPosting]:
        """Search live job postings via OpenWeb Ninja JSearch."""
        if not self.api_key:
            raise AdzunaConfigError("OPENWEBNINJA_API_KEY is missing.")

        full_query = (
            f"{query} in {location}".strip()
            if location and location.lower() not in {"any", "anywhere"}
            else query
        )
        params: dict[str, Any] = {
            "query": full_query,
            "page": "1",
            "num_pages": "1",
        }
        if country:
            params["country"] = country.lower()

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client()
        try:
            resp = client.get(
                self.SEARCH_URL,
                params=params,
                headers={"x-api-key": self.api_key},
                timeout=self.timeout_seconds,
            )
            if resp.status_code in (401, 403):
                raise AdzunaConfigError(f"OpenWeb Ninja authentication failed (HTTP {resp.status_code}).")
            if resp.status_code == 429:
                raise AdzunaAPIError("OpenWeb Ninja rate limit exceeded (HTTP 429).")
            if resp.status_code >= 400:
                raise AdzunaAPIError(f"OpenWeb Ninja error (HTTP {resp.status_code}): {resp.text[:200]}")

            payload = resp.json()
            items = payload.get("data") or []
            postings: list[JobPosting] = []
            for item in items[:max_results]:
                if not isinstance(item, dict):
                    continue
                city = str(item.get("job_city") or "").strip()
                state = str(item.get("job_state") or "").strip()
                ctry = str(item.get("job_country") or "").strip()
                loc_str = ", ".join(p for p in (city, state, ctry) if p) or (
                    "Remote" if item.get("job_is_remote") else ""
                )

                sal_min = item.get("job_min_salary")
                sal_max = item.get("job_max_salary")
                sal_cur = item.get("job_salary_currency")
                raw_period = str(item.get("job_salary_period") or "").lower()
                period: SalaryPeriod = "unknown"
                if "hour" in raw_period:
                    period = "hourly"
                elif "month" in raw_period:
                    period = "monthly"
                elif "year" in raw_period or sal_min or sal_max:
                    period = "annual"

                desc_text = str(item.get("job_description") or "").strip()
                if sal_min is None and sal_max is None:
                    ext_min, ext_max, ext_cur, ext_period = extract_salary_from_text(desc_text)
                    if ext_min is not None:
                        sal_min, sal_max, sal_cur, period = ext_min, ext_max, ext_cur, ext_period

                postings.append(
                    JobPosting(
                        posting_id=str(item.get("job_id") or f"jsearch-{len(postings)}"),
                        source="openwebninja_jsearch",
                        title=str(item.get("job_title") or "Untitled Role").strip(),
                        employer=str(item.get("employer_name") or "Undisclosed Employer").strip(),
                        location=loc_str,
                        description=desc_text,
                        posted_date=str(item.get("job_posted_at_datetime_utc") or "").strip() or None,
                        url=str(item.get("job_apply_link") or "").strip() or None,
                        salary_min=float(sal_min) if sal_min is not None else None,
                        salary_max=float(sal_max) if sal_max is not None else None,
                        salary_currency=str(sal_cur).upper() if sal_cur else None,
                        salary_period=period,
                    )
                )
            return postings
        except httpx.TimeoutException as exc:
            raise AdzunaAPIError("OpenWeb Ninja JSearch request timed out.") from exc
        except httpx.HTTPError as exc:
            raise AdzunaAPIError(f"OpenWeb Ninja HTTP error: {exc}") from exc
        finally:
            if owns_client:
                client.close()
