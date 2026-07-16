"""
tools/exchange_data.py — NSE/BSE listed-company data fetcher.

Fetches company information and financial data from NSE/BSE exchanges.
Primary source is nsepython (when available); falls back to direct BSE/NSE
API calls and Screener.in scraping for financials.

Requirements: 3.2, 4.1
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import TYPE_CHECKING
from urllib.parse import urlparse

try:
    import requests  # type: ignore[import]
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False

try:
    import bs4  # type: ignore[import]
    from bs4 import BeautifulSoup
    _BS4_AVAILABLE = True
except ImportError:
    _BS4_AVAILABLE = False

# nsepython is optional — lazy import guarded throughout
_nsepython = None
_NSEPYTHON_AVAILABLE = False

def _try_import_nsepython() -> bool:
    """Attempt to import nsepython; return True on success."""
    global _nsepython, _NSEPYTHON_AVAILABLE
    if _NSEPYTHON_AVAILABLE:
        return True
    try:
        import nsepython as _nse  # type: ignore[import]
        _nsepython = _nse
        _NSEPYTHON_AVAILABLE = True
        return True
    except Exception:
        return False

from tools.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_HTTP_TIMEOUT = 15
_SCREENER_BASE = "https://www.screener.in/company"
_NSE_EQUITY_CSV = "https://www.nseindia.com/market-data/securities-available-for-trading"
_BSE_CORP_API = "https://api.bseindia.com/BseIndiaAPI/api/getScripHeaderData/w"
_CACHE_SUBDIR = "exchange"


# ---------------------------------------------------------------------------
# NSE sector codes used for search_by_sector mapping
# ---------------------------------------------------------------------------

# Broad automotive sector strings recognised by NSE/BSE
_AUTO_SECTOR_ALIASES: dict[str, list[str]] = {
    "AUTOMOBILE": ["AUTOMOBILE", "AUTO"],
    "AUTO ANCILLARIES": ["AUTO ANCILLARIES", "AUTO ANCILLARY", "ANCILLARIES"],
    "AUTO COMPONENTS": ["AUTO COMPONENTS", "AUTO COMPONENT"],
}


# ---------------------------------------------------------------------------
# ExchangeDataTool
# ---------------------------------------------------------------------------

class ExchangeDataTool:
    """
    Fetches listed company data via nsepython or direct BSE/NSE API calls.

    Company information and financials are cached under
    ``{cache_dir}/exchange/`` as JSON files keyed by the SHA-256 hash of the
    query parameters, so that repeated calls avoid redundant network requests.

    Args:
        rate_limiter: Optional :class:`~tools.rate_limiter.RateLimiter` used
            to throttle outbound requests.  A default 1 req/s limiter is
            created when *None* is supplied.
        cache_dir: Root directory for the file-based cache.
            Defaults to ``"/tmp/xyz_cache"``.
    """

    def __init__(
        self,
        rate_limiter: RateLimiter | None = None,
        cache_dir: str = "/tmp/xyz_cache",
    ) -> None:
        self._rate_limiter: RateLimiter = rate_limiter or RateLimiter(rate_per_sec=1.0)
        self._cache_dir: str = cache_dir
        self._exchange_cache_dir = os.path.join(cache_dir, _CACHE_SUBDIR)
        os.makedirs(self._exchange_cache_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_company_info(self, ticker: str) -> dict | None:
        """
        Fetch basic company information for an NSE/BSE ticker.

        Tries nsepython first; falls back to a direct BSE Corporate API call;
        finally falls back to NSE equity-list data.

        Args:
            ticker: NSE or BSE ticker symbol (e.g. ``"TATAMOTORS"``).

        Returns:
            Dict with keys such as ``symbol``, ``company_name``, ``sector``,
            ``industry``, ``isin``, ``listed_exchange``; or ``None`` when the
            ticker is not found or any unrecoverable error occurs.
        """
        ticker = ticker.strip().upper()
        cache_key = self._build_cache_key("company_info", ticker)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached if cached else None

        # ── attempt 1: nsepython ─────────────────────────────────────────
        result = self._get_company_info_nsepython(ticker)
        if result:
            self._save_cache(cache_key, result)
            return result

        # ── attempt 2: BSE Corporate API ──────────────────────────────────
        result = self._get_company_info_bse(ticker)
        if result:
            self._save_cache(cache_key, result)
            return result

        # ── attempt 3: NSE equity CSV list ───────────────────────────────
        result = self._get_company_info_nse_csv(ticker)
        if result:
            self._save_cache(cache_key, result)
            return result

        logger.warning("get_company_info: ticker=%r not found on any source", ticker)
        # Cache a negative result (empty dict) to avoid repeated lookups
        self._save_cache(cache_key, {})
        return None

    def get_financials(self, ticker: str, years: int = 3) -> dict | None:
        """
        Fetch financial data for the last *years* fiscal years.

        Tries nsepython first; falls back to scraping Screener.in.

        Args:
            ticker: NSE/BSE ticker symbol.
            years: Number of fiscal years to retrieve (default 3).

        Returns:
            Dict with keys ``fiscal_years``, ``revenue_cr``,
            ``ebitda_margin_pct``, ``net_profit_cr``, ``debt_equity_ratio``,
            ``capex_cr`` (all lists of length *years*, with ``None`` for
            unavailable data points); or ``None`` on any failure.
        """
        ticker = ticker.strip().upper()
        cache_key = self._build_cache_key("financials", ticker, str(years))
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached if cached else None

        # ── attempt 1: nsepython ─────────────────────────────────────────
        result = self._get_financials_nsepython(ticker, years)
        if result:
            self._save_cache(cache_key, result)
            return result

        # ── attempt 2: Screener.in scrape ─────────────────────────────────
        result = self._get_financials_screener(ticker, years)
        if result:
            self._save_cache(cache_key, result)
            return result

        logger.warning(
            "get_financials: ticker=%r years=%d — no data from any source",
            ticker, years,
        )
        self._save_cache(cache_key, {})
        return None

    def search_by_sector(self, sector: str) -> list[dict]:
        """
        Search for listed companies in a given NSE/BSE sector.

        Args:
            sector: Sector string such as ``"AUTOMOBILE"`` or
                ``"AUTO ANCILLARIES"``.

        Returns:
            List of dicts with at minimum ``symbol``, ``company_name``,
            ``sector``, ``industry`` keys; empty list on any failure.
        """
        sector_upper = sector.strip().upper()
        cache_key = self._build_cache_key("sector", sector_upper)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached if cached else []

        # ── attempt 1: nsepython equity list ──────────────────────────────
        result = self._search_sector_nsepython(sector_upper)
        if result:
            self._save_cache(cache_key, result)
            return result

        # ── attempt 2: NSE equity CSV download ────────────────────────────
        result = self._search_sector_nse_csv(sector_upper)
        if result:
            self._save_cache(cache_key, result)
            return result

        logger.warning("search_by_sector: sector=%r returned no results", sector)
        self._save_cache(cache_key, [])
        return []

    # ------------------------------------------------------------------
    # get_company_info backends
    # ------------------------------------------------------------------

    def _get_company_info_nsepython(self, ticker: str) -> dict | None:
        """Try nsepython to get basic company info."""
        if not _try_import_nsepython():
            return None
        try:
            data = _nsepython.nse_eq(ticker)  # type: ignore[union-attr]
            if not data:
                return None
            info = data.get("info", {})
            metadata = data.get("metadata", {})
            return {
                "symbol": ticker,
                "company_name": info.get("companyName") or metadata.get("companyName", ""),
                "sector": info.get("industry", ""),
                "industry": info.get("industry", ""),
                "isin": metadata.get("isin", ""),
                "listed_exchange": "NSE",
                "series": metadata.get("series", ""),
                "face_value": info.get("faceValue"),
                "market_cap_cr": None,
            }
        except Exception as exc:
            logger.debug("nsepython get_company_info failed for %r: %s", ticker, exc)
            return None

    def _get_company_info_bse(self, ticker: str) -> dict | None:
        """Fall back to BSE Corporate API for basic company info."""
        if not _REQUESTS_AVAILABLE:
            return None
        try:
            self._rate_limiter.wait("api.bseindia.com")
            # BSE uses numeric scrip codes; we try a search via their public API
            search_url = (
                f"https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w"
                f"?Group=&Scripcode=&industry=&segment=Equity&status=Active"
            )
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; XYZ-Bot/1.0)",
                "Referer": "https://www.bseindia.com/",
            }
            resp = requests.get(search_url, headers=headers, timeout=_HTTP_TIMEOUT)
            resp.raise_for_status()
            rows: list[dict] = resp.json() if isinstance(resp.json(), list) else []
            ticker_upper = ticker.upper()
            for row in rows:
                scrip = (row.get("SCRIP_CD") or "").upper()
                name = (row.get("Scrip_Name") or "").upper()
                if scrip == ticker_upper or name.startswith(ticker_upper):
                    return {
                        "symbol": ticker,
                        "company_name": row.get("Scrip_Name", ""),
                        "sector": row.get("INDUSTRY", ""),
                        "industry": row.get("INDUSTRY", ""),
                        "isin": row.get("ISIN_NO", ""),
                        "listed_exchange": "BSE",
                        "bse_scrip_code": row.get("SCRIP_CD", ""),
                    }
        except Exception as exc:
            logger.debug("BSE API get_company_info failed for %r: %s", ticker, exc)
        return None

    def _get_company_info_nse_csv(self, ticker: str) -> dict | None:
        """Fall back to NSE equity CSV for basic company info."""
        if not _REQUESTS_AVAILABLE:
            return None
        try:
            self._rate_limiter.wait("www.nseindia.com")
            # NSE provides a downloadable CSV of all equity securities
            csv_url = (
                "https://www.nseindia.com/api/equity-stockIndices"
                "?index=SECURITIES%20IN%20F%26O"
            )
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; XYZ-Bot/1.0)",
                "Referer": "https://www.nseindia.com/",
                "Accept": "application/json, text/plain, */*",
            }
            resp = requests.get(csv_url, headers=headers, timeout=_HTTP_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            ticker_upper = ticker.upper()
            for row in data.get("data", []):
                if (row.get("symbol") or "").upper() == ticker_upper:
                    return {
                        "symbol": ticker,
                        "company_name": row.get("meta", {}).get("companyName", ticker),
                        "sector": row.get("meta", {}).get("industry", ""),
                        "industry": row.get("meta", {}).get("industry", ""),
                        "isin": row.get("meta", {}).get("isin", ""),
                        "listed_exchange": "NSE",
                    }
        except Exception as exc:
            logger.debug("NSE CSV get_company_info failed for %r: %s", ticker, exc)
        return None

    # ------------------------------------------------------------------
    # get_financials backends
    # ------------------------------------------------------------------

    def _get_financials_nsepython(self, ticker: str, years: int) -> dict | None:
        """Try nsepython for financial data."""
        if not _try_import_nsepython():
            return None
        try:
            # nsepython exposes nse_get_advances_declines and other helpers;
            # financial statements are via nse_fno or nse_eq annual report data.
            # nse_eq returns limited financial info; use as best-effort.
            data = _nsepython.nse_eq(ticker)  # type: ignore[union-attr]
            if not data:
                return None
            fin = data.get("financialData") or data.get("priceInfo", {})
            if not fin:
                return None
            # nsepython doesn't provide multi-year financials in standard calls;
            # return a minimal structure for the current year only.
            fiscal_year = _current_fiscal_year()
            return {
                "fiscal_years": [fiscal_year],
                "revenue_cr": [None],
                "ebitda_margin_pct": [None],
                "net_profit_cr": [None],
                "debt_equity_ratio": [None],
                "capex_cr": [None],
                "_source": "nsepython_partial",
            }
        except Exception as exc:
            logger.debug("nsepython get_financials failed for %r: %s", ticker, exc)
            return None

    def _get_financials_screener(self, ticker: str, years: int) -> dict | None:
        """Scrape financial data from Screener.in."""
        if not _REQUESTS_AVAILABLE:
            return None
        url = f"{_SCREENER_BASE}/{ticker}/"
        try:
            self._rate_limiter.wait("www.screener.in")
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; XYZ-Bot/1.0)",
                "Accept": "text/html,application/xhtml+xml",
            }
            resp = requests.get(url, headers=headers, timeout=_HTTP_TIMEOUT)
            if resp.status_code == 404:
                logger.debug("Screener.in: ticker=%r returned 404", ticker)
                return None
            resp.raise_for_status()
            return self._parse_screener_html(resp.text, ticker, years)
        except Exception as exc:
            logger.warning(
                "get_financials screener scrape failed for ticker=%r: %s", ticker, exc
            )
            return None

    def _parse_screener_html(self, html: str, ticker: str, years: int) -> dict | None:
        """Parse Screener.in HTML to extract key financial ratios."""
        if not _BS4_AVAILABLE:
            logger.debug("BeautifulSoup not available; skipping Screener parse")
            return None
        try:
            soup = BeautifulSoup(html, "html.parser")
            return self._extract_screener_financials(soup, ticker, years)
        except Exception as exc:
            logger.warning("Screener HTML parse error for %r: %s", ticker, exc)
            return None

    def _extract_screener_financials(
        self, soup: "bs4.BeautifulSoup", ticker: str, years: int
    ) -> dict | None:
        """
        Extract fiscal-year financial data from a parsed Screener.in page.

        Screener renders an annual P&L table with rows like:
          Sales, Operating Profit, OPM%, Net Profit, Borrowings, CAPEX

        Returns a dict matching FinancialSummary field keys, or None when the
        required table cannot be found.
        """
        # ── locate the P&L / profit-loss section ─────────────────────────
        pl_section = soup.find("section", {"id": "profit-loss"})
        if pl_section is None:
            logger.debug("Screener: profit-loss section not found for %r", ticker)
            return None

        table = pl_section.find("table")
        if table is None:
            return None

        # Build a row-name → list-of-values mapping from the table
        rows: dict[str, list[str]] = {}
        headers: list[str] = []

        thead = table.find("thead")
        if thead:
            for th in thead.find_all("th"):
                headers.append(th.get_text(strip=True))

        for tr in table.find_all("tr"):
            cells = tr.find_all(["td", "th"])
            if len(cells) < 2:
                continue
            row_name = cells[0].get_text(strip=True).lower()
            values = [c.get_text(strip=True) for c in cells[1:]]
            rows[row_name] = values

        if not rows:
            return None

        # Determine fiscal year labels from the header row (skip first column)
        fy_labels = headers[1:] if headers else []
        # Trim / extend to requested number of years (take most recent `years`)
        fy_labels = fy_labels[-years:] if len(fy_labels) >= years else fy_labels

        def _parse_col(row_key_fragments: list[str]) -> list[float | None]:
            """Find the first matching row and parse its numeric values."""
            for key, vals in rows.items():
                if any(frag in key for frag in row_key_fragments):
                    trimmed = vals[-years:] if len(vals) >= years else vals
                    return [_safe_float(v) for v in trimmed]
            return [None] * years

        revenue     = _parse_col(["sales", "revenue", "net sales"])
        ebitda_pct  = _parse_col(["opm%", "opm %", "operating profit margin"])
        net_profit  = _parse_col(["net profit", "profit after tax", "pat"])
        debt_equity = _parse_col(["debt / equity", "borrowings to equity", "d/e"])
        capex       = _parse_col(["capex", "capital expenditure"])

        # Pad lists to `years` length with None if shorter
        def _pad(lst: list, length: int) -> list:
            return lst + [None] * (length - len(lst))

        n = len(fy_labels) if fy_labels else years
        return {
            "fiscal_years":      _pad(fy_labels, n),
            "revenue_cr":        _pad(revenue, n),
            "ebitda_margin_pct": _pad(ebitda_pct, n),
            "net_profit_cr":     _pad(net_profit, n),
            "debt_equity_ratio": _pad(debt_equity, n),
            "capex_cr":          _pad(capex, n),
            "_source":           "screener.in",
        }

    # ------------------------------------------------------------------
    # search_by_sector backends
    # ------------------------------------------------------------------

    def _search_sector_nsepython(self, sector: str) -> list[dict]:
        """Use nsepython to list companies in a sector."""
        if not _try_import_nsepython():
            return []
        aliases = _sector_aliases(sector)
        results: list[dict] = []
        try:
            # nsepython.equity_list() returns a DataFrame of all NSE equities
            eq_list = _nsepython.equity_list()  # type: ignore[union-attr]
            if eq_list is None or (hasattr(eq_list, "empty") and eq_list.empty):
                return []
            for _, row in eq_list.iterrows():
                row_sector = str(row.get("INDUSTRY", "") or "").upper()
                if any(alias in row_sector for alias in aliases):
                    results.append({
                        "symbol": str(row.get("SYMBOL", "")),
                        "company_name": str(row.get("NAME OF COMPANY", "")),
                        "sector": str(row.get("INDUSTRY", "")),
                        "industry": str(row.get("INDUSTRY", "")),
                        "isin": str(row.get("ISIN NUMBER", "")),
                        "listed_exchange": "NSE",
                    })
        except Exception as exc:
            logger.debug("nsepython search_by_sector failed for %r: %s", sector, exc)
        return results

    def _search_sector_nse_csv(self, sector: str) -> list[dict]:
        """Download NSE equity master CSV and filter by sector."""
        if not _REQUESTS_AVAILABLE:
            return []
        aliases = _sector_aliases(sector)
        results: list[dict] = []
        try:
            # NSE provides a downloadable equity list
            url = "https://www.nseindia.com/api/equity-master"
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; XYZ-Bot/1.0)",
                "Referer": "https://www.nseindia.com/",
                "Accept": "application/json, text/plain, */*",
            }
            self._rate_limiter.wait("www.nseindia.com")
            resp = requests.get(url, headers=headers, timeout=_HTTP_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            # The endpoint returns a dict of sector → list of [symbol, name]
            for sector_key, companies in data.items():
                sector_upper = sector_key.strip().upper()
                if any(alias in sector_upper for alias in aliases):
                    for company_entry in companies:
                        if isinstance(company_entry, (list, tuple)) and len(company_entry) >= 2:
                            results.append({
                                "symbol": str(company_entry[0]),
                                "company_name": str(company_entry[1]),
                                "sector": sector_key,
                                "industry": sector_key,
                                "listed_exchange": "NSE",
                            })
        except Exception as exc:
            logger.debug("NSE CSV search_by_sector failed for %r: %s", sector, exc)
        return results

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _build_cache_key(self, *parts: str) -> str:
        """
        Build a deterministic SHA-256 cache key from the given string parts.

        Args:
            *parts: Arbitrary strings that together uniquely identify a query.

        Returns:
            64-character hex digest string.
        """
        raw = json.dumps(list(parts), sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _load_cache(self, cache_key: str):
        """
        Load a cached JSON value from disk.

        Returns the parsed object (could be a dict or list), or ``None`` when
        no cache file exists or the file cannot be parsed.
        """
        path = os.path.join(self._exchange_cache_dir, f"{cache_key}.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:
            logger.debug("Cache load failed for %s: %s", path, exc)
            return None

    def _save_cache(self, cache_key: str, data) -> None:
        """
        Persist a JSON-serialisable value to disk.

        Args:
            cache_key: SHA-256 hex digest used as the filename.
            data: JSON-serialisable dict or list to persist.
        """
        path = os.path.join(self._exchange_cache_dir, f"{cache_key}.json")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
        except Exception as exc:
            logger.debug("Cache save failed for %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _safe_float(value: str) -> float | None:
    """
    Parse a string like ``"1,234.56"`` or ``"12.3%"`` into a float.

    Returns ``None`` when the value is empty, non-numeric, or unparseable.
    """
    if not value:
        return None
    # Strip commas, percent signs, and surrounding whitespace
    cleaned = value.replace(",", "").replace("%", "").strip()
    if cleaned in ("", "-", "--", "N/A", "n/a"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _current_fiscal_year() -> str:
    """Return the current Indian fiscal year label, e.g. ``"FY24"``."""
    from datetime import date
    today = date.today()
    # Indian FY starts April 1; FY ending March 31 of year Y is labelled "FY{Y-2000}"
    if today.month >= 4:
        fy_end = today.year + 1
    else:
        fy_end = today.year
    return f"FY{fy_end % 100:02d}"


def _sector_aliases(sector: str) -> list[str]:
    """
    Return a list of sector name variants to match against exchange data.

    Merges entries from ``_AUTO_SECTOR_ALIASES`` when the input matches a
    known key, otherwise returns a list containing just the input itself.
    """
    sector_upper = sector.strip().upper()
    # Check exact key match first
    if sector_upper in _AUTO_SECTOR_ALIASES:
        return _AUTO_SECTOR_ALIASES[sector_upper]
    # Check if any alias list contains the input
    for key, aliases in _AUTO_SECTOR_ALIASES.items():
        if sector_upper in aliases:
            return aliases
    # Fallback: use the sector string itself
    return [sector_upper]
