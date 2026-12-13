"""Application configuration, constants, and confidence thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


# Explicit numeric confidence thresholds documented in README and brief
CONFIDENCE_THRESHOLDS = {
    "high_min_evidence": 25,
    "medium_min_evidence": 8,
    "high_min_salary_disclosed": 12,
    "medium_min_salary_disclosed": 5,
}

# Standard conversion assumptions (explicitly disclosed in compensation analysis)
HOURS_PER_YEAR = 2080  # 40 hours/week * 52 weeks
MONTHS_PER_YEAR = 12

# Approximate reference FX rates relative to USD for cross-currency normalization.
# Always disclosed in compensation assumptions when conversion occurs.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0118,   # ~84.7 INR per USD
    "GBP": 1.27,     # ~0.79 GBP per USD
    "EUR": 1.08,     # ~0.93 EUR per USD
    "CAD": 0.72,     # ~1.39 CAD per USD
    "AUD": 0.65,     # ~1.54 AUD per USD
    "SGD": 0.75,     # ~1.33 SGD per USD
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "GBP": "£",
    "EUR": "€",
    "CAD": "CA$",
    "AUD": "A$",
    "SGD": "S$",
}

# Country code mapping for Adzuna API endpoints
COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "uk": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    adzuna_app_id: str
    adzuna_app_key: str
    adzuna_default_country: str
    openwebninja_api_key: str
    jobs_provider: str
    llm_provider: str
    google_api_key: str
    gemini_model: str
    openai_api_key: str
    openai_model: str
    batch_size: int
    batch_split_threshold: int
    min_relevant_postings: int
    max_results_per_search: int
    max_broadening_retries: int
    log_level: str

    @property
    def has_adzuna_credentials(self) -> bool:
        return bool(
            self.adzuna_app_id
            and self.adzuna_app_key
            and "your_adzuna" not in self.adzuna_app_id.lower()
            and "your_adzuna" not in self.adzuna_app_key.lower()
        )

    @property
    def has_openwebninja_credentials(self) -> bool:
        return bool(self.openwebninja_api_key and "your_" not in self.openwebninja_api_key.lower())

    @property
    def has_llm_credentials(self) -> bool:
        if self.llm_provider == "gemini":
            return bool(self.google_api_key and "your_google" not in self.google_api_key.lower())
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        return False


def get_settings() -> Settings:
    """Load and return current environment settings."""
    load_dotenv(override=False)
    return Settings(
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        adzuna_default_country=os.getenv("ADZUNA_DEFAULT_COUNTRY", "us").strip().lower(),
        openwebninja_api_key=os.getenv("OPENWEBNINJA_API_KEY", "").strip(),
        jobs_provider=os.getenv("JOBS_PROVIDER", "auto").strip().lower(),
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        batch_size=max(10, int(os.getenv("SCOUT_BATCH_SIZE", "50"))),
        batch_split_threshold=200,
        min_relevant_postings=max(3, int(os.getenv("SCOUT_MIN_RELEVANT_POSTINGS", "10"))),
        max_results_per_search=min(100, max(10, int(os.getenv("SCOUT_MAX_RESULTS_PER_SEARCH", "50")))),
        max_broadening_retries=2,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )

