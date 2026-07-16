"""
tools/web_search.py — WebSearchTool: configurable web search with caching and rate limiting.

Wraps SerpAPI, Tavily, or DuckDuckGo (selected via PipelineConfig.search_provider).
Search results are cached to /tmp/xyz_cache/ keyed by the SHA-256 hash of the query
string. All external requests are routed through a RateLimiter at 1 req/sec per domain.

Requirements: 10.2, 10.3, 12.4
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict
from typing import TYPE_CHECKING

from models import SearchResult
from tools.rate_limiter import RateLimiter

if TYPE_CHECKING:
    from models import PipelineConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _cache_key(query: str, num_results: int, site_filter: str | None) -> str:
    """
    Build a deterministic SHA-256 cache key from the search parameters.

    Including num_results and site_filter ensures that different queries with
    the same text but different constraints are stored independently.
    """
    payload = json.dumps(
        {"query": query, "num_results": num_results, "site_filter": site_filter},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: str, key: str) -> str:
    return os.path.join(cache_dir, f"search_{key}.json")


def _read_cache(cache_dir: str, key: str) -> list[SearchResult] | None:
    """Return cached results for *key*, or None if no valid cache entry exists."""
    path = _cache_path(cache_dir, key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return [SearchResult(**item) for item in data]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Cache read failed for key=%s: %s", key, exc)
        return None


def _write_cache(cache_dir: str, key: str, results: list[SearchResult]) -> None:
    """Persist *results* to the cache directory under *key*."""
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_dir, key)
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([asdict(r) for r in results], fh, ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Cache write failed for key=%s: %s", key, exc)


# ---------------------------------------------------------------------------
# Provider-specific search backends
# ---------------------------------------------------------------------------

def _search_serpapi(
    query: str,
    num_results: int,
    site_filter: str | None,
    api_key: str,
    rate_limiter: RateLimiter,
) -> list[SearchResult]:
    """Execute a search via SerpAPI and return normalised SearchResult objects."""
    try:
        import requests  # type: ignore[import]
    except ImportError as exc:
        raise ImportError("requests package is required: pip install requests") from exc

    full_query = f"{query} {site_filter}" if site_filter else query
    domain = "serpapi.com"
    rate_limiter.acquire(domain)

    params = {
        "engine": "google",
        "q": full_query,
        "num": num_results,
        "api_key": api_key,
    }
    try:
        response = requests.get(
            "https://serpapi.com/search",
            params=params,
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:  # noqa: BLE001
        logger.error("SerpAPI request failed: %s", exc)
        return []

    organic = data.get("organic_results", [])
    results: list[SearchResult] = []
    for item in organic[:num_results]:
        results.append(
            SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                source="serpapi",
            )
        )
    return results


def _search_tavily(
    query: str,
    num_results: int,
    site_filter: str | None,
    api_key: str,
    rate_limiter: RateLimiter,
) -> list[SearchResult]:
    """Execute a search via Tavily and return normalised SearchResult objects."""
    try:
        import requests  # type: ignore[import]
    except ImportError as exc:
        raise ImportError("requests package is required: pip install requests") from exc

    full_query = f"{query} {site_filter}" if site_filter else query
    domain = "api.tavily.com"
    rate_limiter.acquire(domain)

    headers = {"Content-Type": "application/json"}
    payload = {
        "api_key": api_key,
        "query": full_query,
        "max_results": num_results,
        "search_depth": "basic",
    }
    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json=payload,
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:  # noqa: BLE001
        logger.error("Tavily request failed: %s", exc)
        return []

    items = data.get("results", [])
    results: list[SearchResult] = []
    for item in items[:num_results]:
        results.append(
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content", ""),
                source="tavily",
            )
        )
    return results


def _search_duckduckgo(
    query: str,
    num_results: int,
    site_filter: str | None,
    rate_limiter: RateLimiter,
) -> list[SearchResult]:
    """
    Execute a search via DuckDuckGo (no API key required).

    Falls back to the duckduckgo_search package if available, otherwise uses
    the DuckDuckGo HTML endpoint via requests + BeautifulSoup.
    """
    full_query = f"{query} {site_filter}" if site_filter else query

    # Preferred: duckduckgo_search package
    try:
        from duckduckgo_search import DDGS  # type: ignore[import]

        domain = "duckduckgo.com"
        rate_limiter.acquire(domain)
        results: list[SearchResult] = []
        with DDGS() as ddgs:
            for item in ddgs.text(full_query, max_results=num_results):
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("href", ""),
                        snippet=item.get("body", ""),
                        source="duckduckgo",
                    )
                )
        return results
    except ImportError:
        logger.debug("duckduckgo_search not installed; falling back to HTML scrape")

    # Fallback: scrape DuckDuckGo HTML lite endpoint
    try:
        import requests  # type: ignore[import]
        from bs4 import BeautifulSoup  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "requests and beautifulsoup4 are required for DuckDuckGo fallback: "
            "pip install requests beautifulsoup4"
        ) from exc

    domain = "html.duckduckgo.com"
    rate_limiter.acquire(domain)

    headers = {"User-Agent": "Mozilla/5.0 (compatible; XYZBot/1.0)"}
    try:
        response = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": full_query},
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        logger.error("DuckDuckGo HTML request failed: %s", exc)
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    results = []
    for link in soup.select("a.result__a")[:num_results]:
        title = link.get_text(strip=True)
        href = link.get("href", "")
        # Extract the actual URL from DuckDuckGo's redirect wrapper
        if "uddg=" in href:
            try:
                from urllib.parse import parse_qs, urlparse as _urlparse
                qs = parse_qs(_urlparse(href).query)
                href = qs.get("uddg", [href])[0]
            except Exception:
                pass
        snippet_el = link.find_parent("div", class_="result")
        snippet = ""
        if snippet_el:
            snip_tag = snippet_el.select_one(".result__snippet")
            if snip_tag:
                snippet = snip_tag.get_text(strip=True)
        results.append(
            SearchResult(
                title=title,
                url=href,
                snippet=snippet,
                source="duckduckgo",
            )
        )
    return results


# ---------------------------------------------------------------------------
# WebSearchTool
# ---------------------------------------------------------------------------

class WebSearchTool:
    """
    Configurable web search tool with caching and rate limiting.

    Supported providers (selected via ``PipelineConfig.search_provider``):
    - ``"serpapi"``    — requires ``SERPAPI_API_KEY`` in config
    - ``"tavily"``     — requires ``TAVILY_API_KEY`` in config
    - ``"duckduckgo"`` — no API key required; uses ``duckduckgo_search``
                         package or HTML fallback

    Search results are cached to ``PipelineConfig.cache_dir`` keyed by the
    SHA-256 hash of the full query payload (query + num_results + site_filter).
    On a cache hit no external HTTP request is made (Req 10.2, 10.3).

    All external requests are routed through a :class:`~tools.rate_limiter.RateLimiter`
    at ``PipelineConfig.rate_limit_per_sec`` requests per second per domain
    (Req 12.4).

    Args:
        config: A ``PipelineConfig`` (or ``models.PipelineConfig``) instance.
            Provider selection, API key, cache directory, and rate limit are
            all read from this object.
        rate_limiter: Optional pre-constructed :class:`RateLimiter`.  When
            omitted a new limiter is created from ``config.rate_limit_per_sec``.

    Example::

        from config import PipelineConfig
        from tools.web_search import WebSearchTool

        config = PipelineConfig(search_provider="duckduckgo")
        tool = WebSearchTool(config)
        results = tool.search("Tata Motors warranty claims 2024", num_results=5)
        for r in results:
            print(r.title, r.url)
    """

    def __init__(
        self,
        config: "PipelineConfig" | None = None,
        rate_limiter: RateLimiter | None = None,
        cache_dir: str | None = None,
    ) -> None:
        if config is None:
            self._provider = "duckduckgo"
            self._api_key = None
            self._cache_dir = cache_dir or "/tmp/xyz_cache"
            self._rate_limiter = rate_limiter or RateLimiter(rate_per_sec=1.0)
        else:
            self._provider: str = getattr(config, "search_provider", "duckduckgo")
            self._api_key: str | None = getattr(config, "search_api_key", None)
            self._cache_dir: str = getattr(config, "cache_dir", "/tmp/xyz_cache")
            self._rate_limiter: RateLimiter = rate_limiter or RateLimiter(
                rate_per_sec=getattr(config, "rate_limit_per_sec", 1.0)
            )

        logger.info(
            "WebSearchTool initialised: provider=%s, cache_dir=%s",
            self._provider,
            self._cache_dir,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        num_results: int = 10,
        site_filter: str | None = None,
    ) -> list[SearchResult]:
        """
        Execute a web search and return a list of :class:`~models.SearchResult`.

        On a cache hit the cached list is returned immediately without any
        external request (Req 10.3).  On a cache miss the configured provider
        is called, results are written to the cache, then returned.

        Args:
            query: The search query string.
            num_results: Maximum number of results to return (default 10).
            site_filter: Optional site restriction, e.g. ``"site:screener.in"``.
                         Appended to the query before calling the provider.

        Returns:
            A list of :class:`~models.SearchResult` objects, possibly empty if
            the provider returns no results or encounters an error.

        Example::

            results = tool.search(
                "Mahindra & Mahindra supply chain disruption 2024",
                num_results=5,
                site_filter="site:economictimes.indiatimes.com",
            )
        """
        key = _cache_key(query, num_results, site_filter)

        # Cache hit — return without external request (Req 10.3)
        cached = _read_cache(self._cache_dir, key)
        if cached is not None:
            logger.debug("Cache hit for query=%r (key=%s)", query[:60], key[:12])
            return cached

        # Cache miss — call the configured provider
        logger.debug(
            "Cache miss for query=%r; calling provider=%s", query[:60], self._provider
        )
        results = self._call_provider(query, num_results, site_filter)

        # Persist to cache (Req 10.2)
        _write_cache(self._cache_dir, key, results)
        logger.debug(
            "Cached %d result(s) for query=%r (key=%s)",
            len(results),
            query[:60],
            key[:12],
        )
        return results

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    def _call_provider(
        self,
        query: str,
        num_results: int,
        site_filter: str | None,
    ) -> list[SearchResult]:
        """Dispatch the search to the configured provider backend."""
        if self._provider == "serpapi":
            if not self._api_key:
                logger.error(
                    "search_provider='serpapi' but search_api_key is not set. "
                    "Set SERPAPI_API_KEY in Colab Secrets or PipelineConfig."
                )
                return []
            return _search_serpapi(
                query, num_results, site_filter, self._api_key, self._rate_limiter
            )

        elif self._provider == "tavily":
            if not self._api_key:
                logger.error(
                    "search_provider='tavily' but search_api_key is not set. "
                    "Set TAVILY_API_KEY in Colab Secrets or PipelineConfig."
                )
                return []
            return _search_tavily(
                query, num_results, site_filter, self._api_key, self._rate_limiter
            )

        elif self._provider == "duckduckgo":
            return _search_duckduckgo(
                query, num_results, site_filter, self._rate_limiter
            )

        else:
            logger.error(
                "Unknown search_provider=%r. Must be 'serpapi', 'tavily', or "
                "'duckduckgo'. Returning empty result list.",
                self._provider,
            )
            return []
