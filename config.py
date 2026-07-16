"""
config.py — Cell 0: Secrets loading and LLM provider switcher

All API keys are loaded exclusively via google.colab.userdata.get() with an
os.environ fallback for local development. Switching the LLM_PROVIDER variable
is the only change required to use a different provider — no other cell or
module needs editing.

Requirements: 12.1, 12.2, 14.5
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helper: secure secret loading
# ---------------------------------------------------------------------------

def _get_secret(key_name: str) -> str | None:
    """
    Load a secret first from Google Colab userdata, falling back to an
    environment variable of the same name for local development.

    Never returns a hardcoded value — callers receive None when the secret
    is absent, which lets them fail loudly rather than silently using a
    wrong credential.
    """
    # Try Colab userdata first (production / notebook path)
    try:
        from google.colab import userdata  # type: ignore[import]
        value = userdata.get(key_name)
        if value:
            return value
    except (ImportError, Exception):
        # Not running inside Colab, or key not set — fall through to env var
        pass

    # Fallback for local VS Code / Python execution
    try:
        import os
        value = os.environ.get(key_name)
        if value:
            return value
    except Exception:
        pass

    # Fallback: environment variable (local dev / CI)
    return os.environ.get(key_name)


# ---------------------------------------------------------------------------
# API keys — loaded at import time, never hardcoded (Req 12.1, 12.2)
# ---------------------------------------------------------------------------

OPENAI_API_KEY: str | None = _get_secret("OPENAI_API_KEY")
ANTHROPIC_API_KEY: str | None = _get_secret("ANTHROPIC_API_KEY")
GOOGLE_API_KEY: str | None = _get_secret("GOOGLE_API_KEY")

SERPAPI_API_KEY: str | None = _get_secret("SERPAPI_API_KEY")
TAVILY_API_KEY: str | None = _get_secret("TAVILY_API_KEY")
NEWSAPI_KEY: str | None = _get_secret("NEWSAPI_KEY")
GNEWS_API_KEY: str | None = _get_secret("GNEWS_API_KEY")


# ---------------------------------------------------------------------------
# LLM provider / model selection — change ONLY these two variables to switch
# providers; no other file or cell needs editing (Req 14.5)
# ---------------------------------------------------------------------------

# Accepted values: "openai" | "anthropic" | "google"
LLM_PROVIDER: Literal["openai", "anthropic", "google"] = "openai"

# Model name is scoped to the selected provider
_DEFAULT_MODELS: dict[str, str] = {
    "openai":    "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-20241022",
    "google":    "gemini-1.5-flash",
}
LLM_MODEL: str = _DEFAULT_MODELS[LLM_PROVIDER]


# ---------------------------------------------------------------------------
# Optional feature flags
# ---------------------------------------------------------------------------

# Set True to convert Markdown output files to PDF using markdown + weasyprint
PDF_EXPORT_ENABLED: bool = False


# ---------------------------------------------------------------------------
# Web search provider selection
# ---------------------------------------------------------------------------

# Accepted values: "serpapi" | "tavily" | "duckduckgo"
SEARCH_PROVIDER: Literal["serpapi", "tavily", "duckduckgo"] = "duckduckgo"


# ---------------------------------------------------------------------------
# get_llm_client() — module-level factory; returns the appropriate SDK client
# based on LLM_PROVIDER without requiring changes in any other file (Req 14.5)
# ---------------------------------------------------------------------------

def get_llm_client():
    """
    Factory that instantiates and returns the correct LLM SDK client based on
    the LLM_PROVIDER config variable.

    Raises:
        ValueError: if LLM_PROVIDER is not one of the supported values.
        EnvironmentError: if the required API key for the selected provider is
            absent (guards against accidental unauthenticated calls).
    """
    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Add it to Colab Secrets or your "
                "environment variables."
            )
        try:
            from openai import OpenAI  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "openai package is not installed. Run: pip install openai"
            ) from exc
        return OpenAI(api_key=OPENAI_API_KEY)

    elif LLM_PROVIDER == "anthropic":
        if not ANTHROPIC_API_KEY:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. Add it to Colab Secrets or "
                "your environment variables."
            )
        try:
            import anthropic  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "anthropic package is not installed. Run: pip install anthropic"
            ) from exc
        return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    elif LLM_PROVIDER == "google":
        if not GOOGLE_API_KEY:
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set. Add it to Colab Secrets or your "
                "environment variables."
            )
        try:
            import google.generativeai as genai  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "google-generativeai package is not installed. "
                "Run: pip install google-generativeai"
            ) from exc
        genai.configure(api_key=GOOGLE_API_KEY)
        return genai.GenerativeModel(LLM_MODEL)

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: '{LLM_PROVIDER}'. "
            "Must be one of: 'openai', 'anthropic', 'google'."
        )


# ---------------------------------------------------------------------------
# PipelineConfig — single source of truth for all pipeline parameters
# ---------------------------------------------------------------------------

def load_config(**overrides) -> "PipelineConfig":
    """Create a PipelineConfig instance with optional overrides."""
    config = PipelineConfig()
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


@dataclass
class PipelineConfig:
    """
    Centralised configuration dataclass. Instantiate once in Cell 0 and pass
    to the Orchestrator; no other cell or module reads global config variables
    directly — they use this object instead.

    Field names match the task specification exactly so that all downstream
    modules can destructure from this object without any translation layer.
    """

    # ── LLM settings ────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "anthropic", "google"] = LLM_PROVIDER
    llm_model: str = LLM_MODEL

    # ── Feature flags ────────────────────────────────────────────────────────
    pdf_export_enabled: bool = PDF_EXPORT_ENABLED

    # ── Search / news tool config ────────────────────────────────────────────
    # search_provider selects the web-search backend (serpapi / tavily / duckduckgo)
    search_provider: Literal["serpapi", "tavily", "duckduckgo"] = SEARCH_PROVIDER
    # search_api_key is the key for the selected search provider
    search_api_key: str | None = field(default=None, repr=False)
    # news_api_key is the NewsAPI / GNews key used by NewsAggregatorTool
    news_api_key: str | None = field(default=None, repr=False)

    # ── Discovery parameters ─────────────────────────────────────────────────
    segments: list[str] = field(
        default_factory=lambda: ["OEM", "Tier1", "ComponentManufacturer"]
    )
    min_revenue_cr: float = 500.0
    top_n: int = 15

    # ── News sentiment window ────────────────────────────────────────────────
    lookback_days: int = 180

    # ── Rate limiting (requests per second per domain) ───────────────────────
    rate_limit_per_sec: float = 1.0

    # ── Storage paths ────────────────────────────────────────────────────────
    cache_dir: str = "/tmp/xyz_cache"
    checkpoint_dir: str = "/tmp/xyz_checkpoints"
    output_dir: str = "./exports"
    index_dir: str = "./index"
    handbook_path: str = "product_knowledge_handbook.pdf"

    # ── Pipeline metadata ────────────────────────────────────────────────────
    pipeline_version: str = "1.0.0"

    # ── Orchestrator defaults ────────────────────────────────────────────────
    max_candidates: int = 20
    chunk_size: int = 400
    overlap: int = 50
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── Phase 2 parallelism ──────────────────────────────────────────────────
    max_workers: int = 10

    # ── LLM retry / backoff ──────────────────────────────────────────────────
    llm_max_retries: int = 3
    llm_backoff_base_seconds: float = 2.0

    def __post_init__(self) -> None:
        """
        Resolve search_api_key and news_api_key from module-level secrets when
        not explicitly provided, based on the selected search_provider.
        """
        if self.search_api_key is None:
            if self.search_provider == "serpapi":
                self.search_api_key = SERPAPI_API_KEY
            elif self.search_provider == "tavily":
                self.search_api_key = TAVILY_API_KEY
            # duckduckgo requires no API key — leave as None

        if self.news_api_key is None:
            # Prefer NewsAPI; fall back to GNews
            self.news_api_key = NEWSAPI_KEY or GNEWS_API_KEY

    def get_llm_client(self):
        """
        Returns the LLM client for this config's provider/model combination.

        Mirrors the module-level get_llm_client() but uses instance fields so
        that PipelineConfig objects created with non-default providers work
        correctly without touching global variables.

        Raises:
            ValueError: if llm_provider is not one of the supported values.
            EnvironmentError: if the required API key is absent.
        """
        # Resolve the active provider API key from module-level secrets
        _provider_keys: dict[str, str | None] = {
            "openai":    OPENAI_API_KEY,
            "anthropic": ANTHROPIC_API_KEY,
            "google":    GOOGLE_API_KEY,
        }
        active_key = _provider_keys.get(self.llm_provider)

        if self.llm_provider == "openai":
            if not active_key:
                raise EnvironmentError(
                    "OPENAI_API_KEY is not set. Add it to Colab Secrets or "
                    "your environment variables."
                )
            try:
                from openai import OpenAI  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "openai package is not installed. Run: pip install openai"
                ) from exc
            return OpenAI(api_key=active_key)

        elif self.llm_provider == "anthropic":
            if not active_key:
                raise EnvironmentError(
                    "ANTHROPIC_API_KEY is not set. Add it to Colab Secrets or "
                    "your environment variables."
                )
            try:
                import anthropic  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "anthropic package is not installed. Run: pip install anthropic"
                ) from exc
            return anthropic.Anthropic(api_key=active_key)

        elif self.llm_provider == "google":
            if not active_key:
                raise EnvironmentError(
                    "GOOGLE_API_KEY is not set. Add it to Colab Secrets or "
                    "your environment variables."
                )
            try:
                import google.generativeai as genai  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "google-generativeai package is not installed. "
                    "Run: pip install google-generativeai"
                ) from exc
            genai.configure(api_key=active_key)
            return genai.GenerativeModel(self.llm_model)

        else:
            raise ValueError(
                f"Unsupported llm_provider: '{self.llm_provider}'. "
                "Must be one of: 'openai', 'anthropic', 'google'."
            )
