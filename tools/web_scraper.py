"""
tools/web_scraper.py — WebScraperTool: page fetching and parsing with caching and rate limiting.

Fetches and parses web page content using requests + BeautifulSoup4.
Scraped content is cached to /tmp/xyz_cache/ keyed by the SHA-256 hash of the
URL.  On a cache hit no external request is made (Req 10.3).  On 403, 429,
timeout, or CAPTCHA detection the tool falls back to cached search snippets,
logs a warning with the company name and URL, and sets scraped_from_snippet=True
on the returned ScrapedContent (Req 3.6, 10.1, 11.1).

Requirements: 3.6, 10.1, 10.3, 11.1
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from models import ScrapedContent
from tools.rate_limiter import RateLimiter

if TYPE_CHECKING:
    pass  # no circular imports needed here

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CACHE_DIR = "/tmp/xyz_cache"

_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

# Tags that contribute no useful visible text
_NOISE_TAGS = {"script", "style", "nav", "footer", "header", "noscript", "aside"}


# ---------------------------------------------------------------------------
# Cache helpers  (keyed by SHA-256 of the URL — Req 10.1, 10.3)
# ---------------------------------------------------------------------------

def _url_cache_key(url: str) -> str:
    """Return the SHA-256 hex digest of *url* (used as the cache file stem)."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: str, key: str) -> str:
    return os.path.join(cache_dir, f"{key}.json")


def _read_cache(cache_dir: str, url: str) -> ScrapedContent | None:
    """
    Return the cached :class:`~models.ScrapedContent` for *url*, or ``None``
    if no valid cache entry exists.
    """
    key = _url_cache_key(url)
    path = _cache_path(cache_dir, key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # Restore datetime field
        if isinstance(data.get("scraped_at"), str):
            data["scraped_at"] = datetime.fromisoformat(data["scraped_at"])
        return ScrapedContent(**data)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Cache read failed for url=%s: %s", url, exc)
        return None


def _write_cache(cache_dir: str, content: ScrapedContent) -> None:
    """
    Persist *content* to the cache directory keyed by SHA-256 of its URL.
    (Req 10.1)
    """
    os.makedirs(cache_dir, exist_ok=True)
    key = _url_cache_key(content.url)
    path = _cache_path(cache_dir, key)
    try:
        data: dict = {
            "url": content.url,
            "title": content.title,
            "text": content.text,
            "sections": content.sections,
            # Serialize datetime as ISO-8601 string
            "scraped_at": content.scraped_at.isoformat(),
            "scraped_from_snippet": content.scraped_from_snippet,
            "cached": content.cached,
            "company_name": content.company_name,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Cache write failed for url=%s: %s", content.url, exc)


# ---------------------------------------------------------------------------
# HTML parsing helpers
# ---------------------------------------------------------------------------

def _clean_soup(soup: "BeautifulSoup") -> "BeautifulSoup":  # type: ignore[name-defined]
    """Remove noise tags from *soup* in-place and return it."""
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()
    return soup


def _extract_title(soup: "BeautifulSoup") -> str:  # type: ignore[name-defined]
    """Return the text of the <title> tag, or empty string."""
    title_tag = soup.find("title")
    return title_tag.get_text(strip=True) if title_tag else ""


def _extract_full_text(soup: "BeautifulSoup") -> str:  # type: ignore[name-defined]
    """Return all visible text joined by spaces."""
    return soup.get_text(separator=" ", strip=True)


def _extract_named_sections(
    soup: "BeautifulSoup",  # type: ignore[name-defined]
    extract_sections: list[str],
) -> dict[str, str]:
    """
    For each name in *extract_sections*, attempt to locate a heading (h1–h4)
    or a <div>/<section> whose id or class contains that name (case-insensitive).
    Returns a dict mapping found section names to their text content.
    """
    sections: dict[str, str] = {}
    for section_name in extract_sections:
        needle = section_name.lower()
        matched_text = ""

        # 1. Check headings h1–h4 whose text contains the section name
        for level in ("h1", "h2", "h3", "h4"):
            for heading in soup.find_all(level):
                if needle in heading.get_text(strip=True).lower():
                    # Collect sibling text until the next same-level heading
                    parts = [heading.get_text(separator=" ", strip=True)]
                    for sibling in heading.next_siblings:
                        if hasattr(sibling, "name") and sibling.name in (
                            "h1", "h2", "h3", "h4"
                        ):
                            break
                        if hasattr(sibling, "get_text"):
                            parts.append(sibling.get_text(separator=" ", strip=True))
                    matched_text = " ".join(filter(None, parts))
                    break
            if matched_text:
                break

        # 2. Fall back to div/section with matching id or class
        if not matched_text:
            for tag in soup.find_all(["div", "section", "article"]):
                tag_id = (tag.get("id") or "").lower()
                tag_classes = " ".join(tag.get("class") or []).lower()
                if needle in tag_id or needle in tag_classes:
                    matched_text = tag.get_text(separator=" ", strip=True)
                    break

        if matched_text:
            sections[section_name] = matched_text

    return sections


# ---------------------------------------------------------------------------
# CAPTCHA detection helper
# ---------------------------------------------------------------------------

def _looks_like_captcha(url: str, body: str) -> bool:
    """Return True if the response URL or body suggests a CAPTCHA page."""
    return "captcha" in url.lower() or "captcha" in body.lower()


# ---------------------------------------------------------------------------
# WebScraperTool
# ---------------------------------------------------------------------------

class WebScraperTool:
    """
    Fetches and parses web page content using requests + BeautifulSoup4.

    Scraped content is cached at ``/tmp/xyz_cache/{sha256_of_url}.json``.
    On a cache hit the stored result is returned immediately without any
    external HTTP request (Req 10.3).

    On a 403, 429, timeout, or CAPTCHA response the tool falls back to
    cached search snippets (if any were provided via ``snippet_cache``), logs
    a warning with the company name and URL, and sets
    ``scraped_from_snippet=True`` on the returned object (Req 3.6, 11.1).

    Args:
        rate_limiter: :class:`~tools.rate_limiter.RateLimiter` instance used
            to throttle requests per domain (Req 12.4).
        snippet_cache: Optional mapping of URL → snippet text.  Used as a
            fallback when the live scrape cannot be completed.
        cache_dir: Override the default cache directory (``/tmp/xyz_cache``).

    Example::

        from tools.rate_limiter import RateLimiter
        from tools.web_scraper import WebScraperTool

        limiter = RateLimiter(rate_per_sec=1.0)
        scraper = WebScraperTool(rate_limiter=limiter)
        result = scraper.scrape(
            "https://www.tatamotors.com/",
            extract_sections=["about", "products"],
            company_name="Tata Motors",
        )
        print(result.title, result.scraped_from_snippet)
    """

    def __init__(
        self,
        rate_limiter: RateLimiter | None = None,
        snippet_cache: dict[str, str] | None = None,
        cache_dir: str = CACHE_DIR,
    ) -> None:
        self._rate_limiter: RateLimiter = rate_limiter or RateLimiter(rate_per_sec=1.0)
        self._snippet_cache: dict[str, str] = snippet_cache or {}
        self._cache_dir: str = cache_dir

        logger.info(
            "WebScraperTool initialised: cache_dir=%s, snippet_cache_entries=%d",
            self._cache_dir,
            len(self._snippet_cache),
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def scrape(
        self,
        url: str,
        extract_sections: list[str] | None = None,
        company_name: str | None = None,
    ) -> ScrapedContent:
        """
        Scrape *url* and return a :class:`~models.ScrapedContent`.

        1. Check the on-disk cache for a hit (Req 10.3).
        2. On miss: throttle via :class:`~tools.rate_limiter.RateLimiter`, then
           fetch with ``requests.get`` (timeout=15 s).
        3. On success (2xx): parse with BeautifulSoup4; write to cache (Req 10.1).
        4. On 403 / 429 / timeout / CAPTCHA: fall back to snippet cache, log a
           warning, return with ``scraped_from_snippet=True`` (Req 3.6, 11.1).

        Args:
            url: Full URL to scrape.
            extract_sections: Optional list of section names to extract as a
                ``sections`` dict in the result.  Matched against heading text
                and element id/class names.
            company_name: Optional company name used in warning log messages
                (Req 3.6, 11.1).

        Returns:
            A :class:`~models.ScrapedContent` instance.
        """
        # -- 1. Cache hit check (Req 10.3) ----------------------------------
        cached = _read_cache(self._cache_dir, url)
        if cached is not None:
            logger.debug(
                "Cache hit for url=%s (company=%s)", url, company_name or "unknown"
            )
            cached.cached = True
            return cached

        # -- 2. Live fetch ---------------------------------------------------
        domain = RateLimiter.domain_from_url(url)
        self._rate_limiter.acquire(domain)

        try:
            import requests  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "requests package is required: pip install requests"
            ) from exc

        try:
            response = requests.get(url, headers=_REQUEST_HEADERS, timeout=15)
        except requests.exceptions.Timeout:
            return self._fallback(
                url=url,
                company_name=company_name,
                reason="request timed out",
                extract_sections=extract_sections,
            )
        except requests.exceptions.RequestException as exc:
            return self._fallback(
                url=url,
                company_name=company_name,
                reason=f"request exception: {exc}",
                extract_sections=extract_sections,
            )

        # -- 3. CAPTCHA / block checks (Req 3.6, 11.1) ----------------------
        if response.status_code in (403, 429):
            return self._fallback(
                url=url,
                company_name=company_name,
                reason=f"HTTP {response.status_code}",
                extract_sections=extract_sections,
            )

        if _looks_like_captcha(response.url, response.text):
            return self._fallback(
                url=url,
                company_name=company_name,
                reason="CAPTCHA detected",
                extract_sections=extract_sections,
            )

        # Non-2xx that isn't 403/429 — treat as scrape failure
        if not response.ok:
            return self._fallback(
                url=url,
                company_name=company_name,
                reason=f"HTTP {response.status_code}",
                extract_sections=extract_sections,
            )

        # -- 4. Parse successful response ------------------------------------
        try:
            from bs4 import BeautifulSoup  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "beautifulsoup4 package is required: pip install beautifulsoup4"
            ) from exc

        soup = BeautifulSoup(response.text, "html.parser")
        soup = _clean_soup(soup)

        title = _extract_title(soup)
        text = _extract_full_text(soup)
        sections = (
            _extract_named_sections(soup, extract_sections)
            if extract_sections
            else {}
        )

        content = ScrapedContent(
            url=url,
            title=title,
            text=text,
            sections=sections,
            scraped_at=datetime.utcnow(),
            scraped_from_snippet=False,
            cached=False,
            company_name=company_name,
        )

        # -- 5. Write to cache (Req 10.1) ------------------------------------
        _write_cache(self._cache_dir, content)
        logger.debug(
            "Scraped and cached url=%s, title=%r (company=%s)",
            url,
            title[:60] if title else "",
            company_name or "unknown",
        )

        return content

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fallback(
        self,
        url: str,
        company_name: str | None,
        reason: str,
        extract_sections: list[str] | None,
    ) -> ScrapedContent:
        """
        Log a warning and return a :class:`~models.ScrapedContent` built from
        the snippet cache (Req 3.6, 11.1).

        If no snippet is available the ``text`` field will be empty.
        """
        label = company_name or url
        logger.warning(
            "[WebScraperTool] Scraping failed for %s: %s — %s. "
            "Falling back to snippets.",
            label,
            url,
            reason,
        )

        snippet_text = self._snippet_cache.get(url, "")
        sections: dict[str, str] = {}

        # Best-effort section extraction from the snippet text if requested
        if extract_sections and snippet_text:
            for section_name in extract_sections:
                needle = section_name.lower()
                if needle in snippet_text.lower():
                    sections[section_name] = snippet_text

        return ScrapedContent(
            url=url,
            title="",
            text=snippet_text,
            sections=sections,
            scraped_at=datetime.utcnow(),
            scraped_from_snippet=True,
            cached=False,
            company_name=company_name,
        )
