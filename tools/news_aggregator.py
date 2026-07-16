"""
tools/news_aggregator.py — Multi-source news aggregation for the AI Sales
Intelligence Agent pipeline.

Fetches recent news articles about a target company from up to five backends:
  * GNews API     (gnews.io)
  * NewsAPI       (newsapi.org)
  * RSS feed      — Economic Times Auto
  * RSS feed      — Autocar Professional
  * RSS feed      — Google News (fallback when no API key is available)

Articles are date-filtered, deduplicated across sources, and returned as a
list of NewsArticle dataclass instances.

Requirements: 5.1
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from urllib.parse import urlencode, urlparse

try:
    import requests  # type: ignore[import]
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False

try:
    import feedparser  # type: ignore[import]
    _FEEDPARSER_AVAILABLE = True
except ImportError:
    _FEEDPARSER_AVAILABLE = False

from models import NewsArticle
from tools.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_NEWSAPI_ENDPOINT = "https://newsapi.org/v2/everything"
_GNEWS_ENDPOINT = "https://gnews.io/api/v4/search"

_RSS_ET_AUTO = "https://economictimes.indiatimes.com/industry/auto/rss.cms"
_RSS_AUTOCAR = "https://www.autocarpro.in/rss"
_RSS_GOOGLE_NEWS = "https://news.google.com/rss/search"

_DEFAULT_SOURCES = ["google_news", "et_auto", "autocar_professional"]

# Timeout for all outbound HTTP requests (seconds)
_HTTP_TIMEOUT = 15


# ---------------------------------------------------------------------------
# NewsAggregatorTool
# ---------------------------------------------------------------------------

class NewsAggregatorTool:
    """
    Aggregates news articles about a company from multiple backends.

    Supported source identifiers (passed via the ``sources`` parameter):

    * ``"google_news"``          — GNews API if a key is set, else NewsAPI,
                                   else Google News RSS fallback.
    * ``"et_auto"``              — Economic Times Auto RSS feed.
    * ``"autocar_professional"`` — Autocar Professional RSS feed.
    * ``"newsapi"``              — Direct NewsAPI call (requires API key).
    * ``"gnews"``                — Direct GNews API call (requires API key).

    Results are cached per (company, keywords, days, source) tuple under
    ``cache_dir`` so that repeated runs with the same parameters avoid
    redundant network requests.

    Args:
        rate_limiter: A :class:`~tools.rate_limiter.RateLimiter` instance
            used to throttle outbound requests.  A default 1 req/s limiter
            is created when *None* is supplied.
        cache_dir: Directory path for the on-disk JSON cache.
            Defaults to ``"/tmp/xyz_cache"``.
        gnews_api_key: API key for gnews.io.  Falls back to the
            ``GNEWS_API_KEY`` environment variable when *None*.
        news_api_key: API key for newsapi.org.  Falls back to the
            ``NEWSAPI_KEY`` environment variable when *None*.
    """

    def __init__(
        self,
        rate_limiter: RateLimiter | None = None,
        cache_dir: str = "/tmp/xyz_cache",
        gnews_api_key: str | None = None,
        news_api_key: str | None = None,
    ) -> None:
        self._rate_limiter: RateLimiter = rate_limiter or RateLimiter(rate_per_sec=1.0)
        self._cache_dir: str = cache_dir
        self._gnews_api_key: str | None = gnews_api_key or os.environ.get("GNEWS_API_KEY")
        self._news_api_key: str | None = news_api_key or os.environ.get("NEWSAPI_KEY")

        os.makedirs(self._cache_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fetch_news(
        self,
        company: str,
        keywords: list[str],
        days: int = 180,
        sources: list[str] | None = None,
    ) -> list[NewsArticle]:
        """
        Fetch recent news articles about *company* from one or more backends.

        Args:
            company: Company name to search for (e.g. ``"Tata Motors"``).
            keywords: Additional automotive keywords to include in the query
                (e.g. ``["EV", "recall", "supply chain"]``).  Pass an empty
                list to search only by company name.
            days: Lookback window in calendar days from today.  Articles
                older than this are discarded.  Defaults to 180.
            sources: List of source identifiers to query.  Accepts any
                combination of ``"google_news"``, ``"et_auto"``,
                ``"autocar_professional"``, ``"newsapi"``, ``"gnews"``.
                Defaults to ``["google_news", "et_auto", "autocar_professional"]``.

        Returns:
            Deduplicated list of :class:`~models.NewsArticle` objects, each
            published within the specified lookback window.  Never raises;
            returns an empty list if all backends fail.
        """
        if sources is None:
            sources = list(_DEFAULT_SOURCES)

        all_articles: list[NewsArticle] = []

        for source in sources:
            try:
                articles = self._fetch_from_source(source, company, keywords, days)
                all_articles.extend(articles)
                logger.debug(
                    "source=%s company=%r fetched=%d", source, company, len(articles)
                )
            except Exception as exc:  # pragma: no cover
                logger.warning(
                    "Unexpected error fetching source=%s company=%r: %s",
                    source,
                    company,
                    exc,
                )

        filtered = self._filter_by_date(all_articles, days)
        deduplicated = self._deduplicate(filtered)
        logger.info(
            "fetch_news company=%r days=%d sources=%s total=%d",
            company,
            days,
            sources,
            len(deduplicated),
        )
        return deduplicated

    # ------------------------------------------------------------------
    # Source routing
    # ------------------------------------------------------------------

    def _fetch_from_source(
        self,
        source: str,
        company: str,
        keywords: list[str],
        days: int,
    ) -> list[NewsArticle]:
        """Route a fetch request to the correct backend for *source*."""
        if source == "google_news":
            if self._gnews_api_key:
                return self._fetch_gnews(company, keywords, days)
            elif self._news_api_key:
                return self._fetch_newsapi(company, keywords, days)
            else:
                return self._fetch_rss(
                    _RSS_GOOGLE_NEWS,
                    source_name="Google News",
                    company=company,
                    keywords=keywords,
                    days=days,
                    is_google_news=True,
                )
        elif source == "et_auto":
            return self._fetch_rss(
                _RSS_ET_AUTO,
                source_name="Economic Times Auto",
                company=company,
                keywords=keywords,
                days=days,
            )
        elif source == "autocar_professional":
            return self._fetch_rss(
                _RSS_AUTOCAR,
                source_name="Autocar Professional",
                company=company,
                keywords=keywords,
                days=days,
            )
        elif source == "newsapi":
            return self._fetch_newsapi(company, keywords, days)
        elif source == "gnews":
            return self._fetch_gnews(company, keywords, days)
        else:
            logger.warning("Unknown source identifier: %r — skipping.", source)
            return []

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def _build_query(self, company: str, keywords: list[str]) -> str:
        """Construct the search query string."""
        if keywords:
            return f'"{company}" {" ".join(keywords)}'
        return company

    # ------------------------------------------------------------------
    # Backend: NewsAPI
    # ------------------------------------------------------------------

    def _fetch_newsapi(
        self,
        company: str,
        keywords: list[str],
        days: int,
    ) -> list[NewsArticle]:
        """
        Fetch articles from NewsAPI (newsapi.org).

        Args:
            company: Company name to search for.
            keywords: Additional keywords.
            days: Lookback window in days.

        Returns:
            List of :class:`~models.NewsArticle` instances, or empty list on
            any error (network failure, missing key, API error, etc.).
        """
        if not _REQUESTS_AVAILABLE:
            logger.warning("requests library not available; skipping NewsAPI.")
            return []
        if not self._news_api_key:
            logger.warning("news_api_key not set; skipping NewsAPI.")
            return []

        query = self._build_query(company, keywords)
        from_date = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
        cache_key = self._build_cache_key("newsapi", company, keywords, days)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return self._parse_newsapi_response(cached, company)

        params = {
            "q": query,
            "from": from_date,
            "sortBy": "publishedAt",
            "language": "en",
            "apiKey": self._news_api_key,
            "pageSize": 100,
        }

        try:
            self._rate_limiter.wait("newsapi.org")
            response = requests.get(
                _NEWSAPI_ENDPOINT, params=params, timeout=_HTTP_TIMEOUT
            )
            response.raise_for_status()
            data = response.json()
            self._save_cache(cache_key, data)
            return self._parse_newsapi_response(data, company)
        except Exception as exc:
            logger.warning("NewsAPI fetch failed for %r: %s", company, exc)
            return []

    def _parse_newsapi_response(
        self, data: dict, company: str
    ) -> list[NewsArticle]:
        """Parse a NewsAPI JSON response dict into NewsArticle instances."""
        articles: list[NewsArticle] = []
        for item in data.get("articles", []):
            title = item.get("title") or ""
            url = item.get("url") or ""
            if not title or not url:
                continue
            published_at = _parse_datetime(item.get("publishedAt"))
            content = item.get("content") or item.get("description") or ""
            source_name = (item.get("source") or {}).get("name") or "NewsAPI"
            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    content=content,
                    published_at=published_at,
                    source=source_name,
                )
            )
        return articles

    # ------------------------------------------------------------------
    # Backend: GNews API
    # ------------------------------------------------------------------

    def _fetch_gnews(
        self,
        company: str,
        keywords: list[str],
        days: int,
    ) -> list[NewsArticle]:
        """
        Fetch articles from the GNews API (gnews.io).

        Args:
            company: Company name to search for.
            keywords: Additional keywords.
            days: Lookback window in days.

        Returns:
            List of :class:`~models.NewsArticle` instances, or empty list on
            any error.
        """
        if not _REQUESTS_AVAILABLE:
            logger.warning("requests library not available; skipping GNews.")
            return []
        if not self._gnews_api_key:
            logger.warning("gnews_api_key not set; skipping GNews.")
            return []

        query = self._build_query(company, keywords)
        from_date = (datetime.utcnow() - timedelta(days=days)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        cache_key = self._build_cache_key("gnews", company, keywords, days)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return self._parse_gnews_response(cached, company)

        params = {
            "q": query,
            "from": from_date,
            "lang": "en",
            "max": 100,
            "token": self._gnews_api_key,
        }

        try:
            self._rate_limiter.wait("gnews.io")
            response = requests.get(
                _GNEWS_ENDPOINT, params=params, timeout=_HTTP_TIMEOUT
            )
            response.raise_for_status()
            data = response.json()
            self._save_cache(cache_key, data)
            return self._parse_gnews_response(data, company)
        except Exception as exc:
            logger.warning("GNews fetch failed for %r: %s", company, exc)
            return []

    def _parse_gnews_response(
        self, data: dict, company: str
    ) -> list[NewsArticle]:
        """Parse a GNews API JSON response dict into NewsArticle instances."""
        articles: list[NewsArticle] = []
        for item in data.get("articles", []):
            title = item.get("title") or ""
            url = item.get("url") or ""
            if not title or not url:
                continue
            published_at = _parse_datetime(item.get("publishedAt"))
            content = item.get("content") or item.get("description") or ""
            source_name = (item.get("source") or {}).get("name") or "GNews"
            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    content=content,
                    published_at=published_at,
                    source=source_name,
                )
            )
        return articles

    # ------------------------------------------------------------------
    # Backend: RSS feeds
    # ------------------------------------------------------------------

    def _fetch_rss(
        self,
        feed_url: str,
        source_name: str,
        company: str,
        keywords: list[str],
        days: int,
        is_google_news: bool = False,
    ) -> list[NewsArticle]:
        """
        Fetch and parse an RSS feed, optionally appending a search query for
        the Google News RSS endpoint.

        Articles are filtered client-side to those mentioning the company name
        (case-insensitive) when the feed is not query-scoped (e.g. ET Auto).

        Args:
            feed_url: Base URL of the RSS feed.
            source_name: Human-readable source label (used in NewsArticle.source).
            company: Company name — used for client-side filtering on generic feeds.
            keywords: Additional keywords for Google News query construction.
            days: Lookback window for date filtering.
            is_google_news: When True, appends ``?q=<query>`` to the URL.

        Returns:
            List of :class:`~models.NewsArticle` instances, or empty list on error.
        """
        if not _REQUESTS_AVAILABLE:
            logger.warning("requests library not available; skipping RSS for %s.", source_name)
            return []

        actual_url = feed_url
        if is_google_news:
            query = self._build_query(company, keywords)
            actual_url = f"{feed_url}?{urlencode({'q': query})}"

        domain = urlparse(actual_url).netloc
        cache_key = self._build_cache_key(f"rss_{source_name}", company, keywords, days)
        cached = self._load_cache(cache_key)
        if cached is not None:
            raw_xml = cached.get("raw_xml", "")
            if raw_xml:
                return self._parse_rss_xml(
                    raw_xml, source_name, company, is_google_news
                )

        try:
            self._rate_limiter.wait(domain)
            response = requests.get(
                actual_url,
                timeout=_HTTP_TIMEOUT,
                headers={"User-Agent": "Mozilla/5.0 (compatible; XYZ-NewsBot/1.0)"},
            )
            response.raise_for_status()
            raw_xml = response.text
            self._save_cache(cache_key, {"raw_xml": raw_xml})
        except Exception as exc:
            logger.warning("RSS fetch failed for %s / %r: %s", source_name, company, exc)
            return []

        return self._parse_rss_xml(raw_xml, source_name, company, is_google_news)

    def _parse_rss_xml(
        self,
        xml_text: str,
        source_name: str,
        company: str,
        is_google_news: bool,
    ) -> list[NewsArticle]:
        """
        Parse RSS XML text into NewsArticle instances.

        Tries ``feedparser`` first; falls back to stdlib
        ``xml.etree.ElementTree`` when feedparser is absent.

        For feeds that are *not* scoped to the company query (e.g. ET Auto,
        Autocar Professional), articles are filtered client-side to those
        whose title or summary mentions the company name.

        Args:
            xml_text: Raw RSS XML string.
            source_name: Label used in NewsArticle.source.
            company: Company name for client-side filtering.
            is_google_news: When True, the feed is already query-scoped so
                client-side keyword filtering is skipped.

        Returns:
            List of parsed :class:`~models.NewsArticle` instances.
        """
        if _FEEDPARSER_AVAILABLE:
            return self._parse_rss_feedparser(
                xml_text, source_name, company, is_google_news
            )
        return self._parse_rss_stdlib(xml_text, source_name, company, is_google_news)

    def _parse_rss_feedparser(
        self,
        xml_text: str,
        source_name: str,
        company: str,
        is_google_news: bool,
    ) -> list[NewsArticle]:
        """Parse RSS using the feedparser library."""
        articles: list[NewsArticle] = []
        try:
            feed = feedparser.parse(xml_text)
        except Exception as exc:
            logger.warning("feedparser failed for %s: %s", source_name, exc)
            return []

        company_lower = company.lower()
        for entry in feed.get("entries", []):
            title = entry.get("title") or ""
            url = entry.get("link") or ""
            if not title or not url:
                continue

            # For generic feeds, require company name in title or summary
            if not is_google_news:
                summary = entry.get("summary") or ""
                if company_lower not in title.lower() and company_lower not in summary.lower():
                    continue

            published_at = _parse_datetime(
                entry.get("published") or entry.get("updated")
            )
            content = entry.get("summary") or entry.get("description") or ""
            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    content=content,
                    published_at=published_at,
                    source=source_name,
                )
            )
        return articles

    def _parse_rss_stdlib(
        self,
        xml_text: str,
        source_name: str,
        company: str,
        is_google_news: bool,
    ) -> list[NewsArticle]:
        """Parse RSS using stdlib xml.etree.ElementTree as a fallback."""
        articles: list[NewsArticle] = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.warning("XML parse error for %s: %s", source_name, exc)
            return []

        company_lower = company.lower()
        # Handle both <rss><channel><item> and Atom <feed><entry>
        items = root.findall(".//item") or root.findall(
            ".//{http://www.w3.org/2005/Atom}entry"
        )

        for item in items:
            title_el = item.find("title") or item.find(
                "{http://www.w3.org/2005/Atom}title"
            )
            link_el = (
                item.find("link")
                or item.find("{http://www.w3.org/2005/Atom}link")
            )
            desc_el = (
                item.find("description")
                or item.find("{http://www.w3.org/2005/Atom}summary")
                or item.find("{http://www.w3.org/2005/Atom}content")
            )
            pub_el = (
                item.find("pubDate")
                or item.find("{http://www.w3.org/2005/Atom}published")
                or item.find("{http://www.w3.org/2005/Atom}updated")
            )

            title = (title_el.text or "").strip() if title_el is not None else ""
            # <link> in Atom may carry the URL in an attribute rather than text
            if link_el is not None:
                url = (link_el.text or "").strip() or link_el.get("href", "")
            else:
                url = ""
            if not title or not url:
                continue

            desc = (desc_el.text or "").strip() if desc_el is not None else ""

            if not is_google_news:
                if (
                    company_lower not in title.lower()
                    and company_lower not in desc.lower()
                ):
                    continue

            pub_text = (pub_el.text or "").strip() if pub_el is not None else ""
            published_at = _parse_datetime(pub_text)

            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    content=desc,
                    published_at=published_at,
                    source=source_name,
                )
            )
        return articles

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _build_cache_key(
        self,
        backend: str,
        company: str,
        keywords: list[str],
        days: int,
    ) -> str:
        """
        Build a deterministic cache key for a (backend, company, keywords, days)
        tuple using a SHA-256 digest.

        Args:
            backend: Source/backend identifier (e.g. ``"newsapi"``).
            company: Company name.
            keywords: List of keyword strings.
            days: Lookback window in days.

        Returns:
            Hex digest string suitable for use as a filename component.
        """
        raw = json.dumps(
            {"backend": backend, "company": company, "keywords": sorted(keywords), "days": days},
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def _load_cache(self, cache_key: str) -> dict | None:
        """
        Load a cached response from disk.

        Args:
            cache_key: SHA-256 hex digest used as part of the filename.

        Returns:
            Parsed JSON dict if the cache file exists and is valid; ``None``
            otherwise.
        """
        path = os.path.join(self._cache_dir, f"news_{cache_key}.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:
            logger.debug("Cache load failed for %s: %s", path, exc)
            return None

    def _save_cache(self, cache_key: str, data: dict) -> None:
        """
        Persist a response dict to disk as JSON.

        Args:
            cache_key: SHA-256 hex digest used as part of the filename.
            data: Serialisable dict to persist.
        """
        path = os.path.join(self._cache_dir, f"news_{cache_key}.json")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
        except Exception as exc:
            logger.debug("Cache save failed for %s: %s", path, exc)

    # ------------------------------------------------------------------
    # Post-processing helpers
    # ------------------------------------------------------------------

    def _filter_by_date(
        self, articles: list[NewsArticle], days: int
    ) -> list[NewsArticle]:
        """
        Discard articles published more than *days* days ago.

        Args:
            articles: Input article list (may contain naive or aware datetimes).
            days: Maximum age in calendar days.

        Returns:
            Filtered list containing only articles within the lookback window.
        """
        cutoff = datetime.utcnow() - timedelta(days=days)
        result: list[NewsArticle] = []
        for article in articles:
            pub = article.published_at
            # Normalise aware datetimes to naive UTC for comparison
            if pub.tzinfo is not None:
                pub = pub.replace(tzinfo=None) - pub.utcoffset()  # type: ignore[operator]
            if pub >= cutoff:
                result.append(article)
        return result

    def _deduplicate(self, articles: list[NewsArticle]) -> list[NewsArticle]:
        """
        Remove duplicate articles that share the same URL.

        When duplicates exist the first occurrence (preserving source order)
        is kept.

        Args:
            articles: Input article list, potentially containing duplicates.

        Returns:
            Deduplicated list preserving insertion order.
        """
        seen: set[str] = set()
        result: list[NewsArticle] = []
        for article in articles:
            if article.url and article.url not in seen:
                seen.add(article.url)
                result.append(article)
        return result


# ---------------------------------------------------------------------------
# Module-level datetime parsing helper
# ---------------------------------------------------------------------------

def _parse_datetime(value: str | None) -> datetime:
    """
    Attempt to parse a datetime string in several common formats.

    Tries ISO-8601, RFC-2822 (RSS pubDate), and a few additional patterns.
    Returns ``datetime.utcnow()`` when the string cannot be parsed or is None.

    Args:
        value: Raw datetime string from a news API or RSS feed.

    Returns:
        A timezone-naive UTC :class:`datetime` object.
    """
    if not value:
        return datetime.utcnow()

    value = value.strip()

    # ISO-8601 variants (NewsAPI, GNews)
    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(value, fmt)
            # Strip timezone offset to return naive UTC
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            return dt
        except ValueError:
            pass

    # RFC-2822 (RSS pubDate: "Wed, 21 Jun 2023 10:00:00 +0000")
    try:
        import email.utils
        parsed = email.utils.parsedate_to_datetime(value)
        return parsed.replace(tzinfo=None)
    except Exception:
        pass

    logger.debug("Could not parse datetime string: %r", value)
    return datetime.utcnow()
