"""
agents/company_profiler.py — CompanyProfilerAgent: builds structured profiles
from company websites and BSE/NSE exchange filings.

For each CandidateCompany this agent:
  1. Scrapes the company website via WebScraperTool for product portfolio,
     customers, geographies, strategic priorities, and data maturity signals.
  2. When the company has a known ticker, fetches BSE/NSE filing data via
     ExchangeDataTool for additional context (quality incidents, supply-chain
     flags, strategic mentions).
  3. Uses the LLM client to parse raw HTML/text into structured CompanyProfile
     fields.
  4. On 403 / timeout / CAPTCHA falls back to WebSearchTool to obtain search
     snippets, sets scraped_from_snippet=True on the returned profile, and
     logs a warning.

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

from models import CandidateCompany, CompanyProfile

if TYPE_CHECKING:
    from tools.exchange_data import ExchangeDataTool
    from tools.web_scraper import WebScraperTool
    from tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keyword lists for keyword-based fallback extraction
# ---------------------------------------------------------------------------

_STRATEGIC_KEYWORDS: list[str] = [
    "ev transition", "electric vehicle", "electrification",
    "export growth", "exports", "global expansion",
    "localization", "localisation", "indigenization",
    "digital transformation", "industry 4.0", "automation",
    "sustainability", "green manufacturing", "net zero",
    "capacity expansion", "capex", "greenfield", "brownfield",
]

_QUALITY_KEYWORDS: list[str] = [
    "recall", "warranty claim", "warranty issue", "defect",
    "quality incident", "nhtsa", "safety notice", "product liability",
    "oes complaint", "batch recall", "consumer complaint",
]

_SUPPLY_CHAIN_KEYWORDS: list[str] = [
    "supply disruption", "supply chain disruption", "shortage",
    "component shortage", "logistics delay", "vendor issue",
    "raw material", "semiconductor shortage", "chip shortage",
    "single source", "supplier default", "inventory issue",
]

_DATA_MATURITY_KEYWORDS: list[str] = [
    "erp", "sap", "oracle", "iot", "internet of things",
    "telematics", "connected vehicle", "obd", "predictive maintenance",
    "data analytics", "machine learning", "ai", "artificial intelligence",
    "industry 4.0", "digital twin", "scada", "mes", "plm",
    "cloud", "aws", "azure", "gcp", "big data",
]

_SECTIONS_TO_SCRAPE: list[str] = [
    "products", "solutions", "services", "about", "customers",
    "clients", "geography", "presence", "locations", "leadership",
    "management", "team", "quality", "certification",
]


# ---------------------------------------------------------------------------
# LLM prompt templates
# ---------------------------------------------------------------------------

_PROFILE_EXTRACTION_PROMPT = """You are an expert automotive industry analyst. \
Extract structured information from the following company web page content for \
the company "{company_name}".

Return a JSON object with exactly these keys:
- description: string (2-3 sentence company summary)
- product_portfolio: list of strings (key products or service lines)
- customers: list of strings (known OEM / Tier-1 customers mentioned)
- employee_count_band: string (headcount band like "1000-5000", or "" if unknown)
- geographies: list of strings (states/countries of operation)
- strategic_priorities: list of strings (EV transition, exports, localisation, etc.)
- quality_incidents: list of strings (recalls, warranty notices from public data)
- supply_chain_flags: list of strings (disruption mentions)
- data_maturity_signals: list of strings (ERP, IoT, telematics mentions)

CONTENT:
{content}

Return ONLY valid JSON, no markdown, no explanation.
"""

_FILING_EXTRACTION_PROMPT = """You are an expert automotive industry analyst. \
Extract strategic and operational signals from the following BSE/NSE filing or \
financial data for the company "{company_name}".

Return a JSON object with exactly these keys:
- strategic_priorities: list of strings (EV transition, exports, localisation, capex plans, etc.)
- quality_incidents: list of strings (recalls, warranty notices, NHTSA mentions)
- supply_chain_flags: list of strings (disruption mentions, supplier issues)
- data_maturity_signals: list of strings (ERP, IoT, telematics, digital mentions)

CONTENT:
{content}

Return ONLY valid JSON, no markdown, no explanation.
"""

_SNIPPET_EXTRACTION_PROMPT = """You are an expert automotive industry analyst. \
Extract basic information from the following web search snippets for the company \
"{company_name}". Note: this is low-confidence snippet data, not a full web scrape.

Return a JSON object with exactly these keys:
- description: string (2-3 sentence company summary, or "" if insufficient data)
- product_portfolio: list of strings
- customers: list of strings
- employee_count_band: string (or "")
- geographies: list of strings
- strategic_priorities: list of strings
- quality_incidents: list of strings
- supply_chain_flags: list of strings
- data_maturity_signals: list of strings

CONTENT:
{content}

Return ONLY valid JSON, no markdown, no explanation.
"""


# ---------------------------------------------------------------------------
# Helper: keyword-based fallback extraction (no LLM required)
# ---------------------------------------------------------------------------

def _extract_by_keywords(text: str, keywords: list[str]) -> list[str]:
    """
    Return sentences from *text* that contain any of the given *keywords*.

    Used as a fallback when the LLM is unavailable or returns unusable output.
    Each matched sentence is de-duplicated and capped at 10 items.
    """
    if not text:
        return []
    text_lower = text.lower()
    found: list[str] = []
    sentences = [s.strip() for s in text.replace("\n", ". ").split(".") if s.strip()]
    for sentence in sentences:
        s_lower = sentence.lower()
        if any(kw in s_lower for kw in keywords):
            # Normalise whitespace and cap sentence length
            clean = " ".join(sentence.split())[:300]
            if clean and clean not in found:
                found.append(clean)
        if len(found) >= 10:
            break
    return found


def _extract_list_items(text: str, section_hints: list[str]) -> list[str]:
    """
    Look for list items (bullet or line-separated) near section headings
    that match any of *section_hints*.  Returns up to 15 unique entries.
    """
    if not text:
        return []
    items: list[str] = []
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    capture = False
    for line in lines:
        ll = line.lower()
        if any(hint in ll for hint in section_hints):
            capture = True
            continue
        if capture:
            # Stop at next major heading (all-caps or starts with #)
            if line.startswith("#") or (len(line) > 4 and line.isupper()):
                capture = False
                continue
            # Treat short lines as list items
            stripped = line.lstrip("-*•·>0123456789. ").strip()
            if 2 < len(stripped) < 150 and stripped not in items:
                items.append(stripped)
        if len(items) >= 15:
            break
    return items


def _parse_llm_json(raw: str, expected_keys: list[str]) -> dict[str, Any]:
    """
    Attempt to parse a JSON object from the LLM response string.

    Falls back to an empty dict with the expected keys if parsing fails.
    """
    if not raw:
        return {k: [] if k != "description" and k != "employee_count_band" else "" for k in expected_keys}
    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(
            l for l in lines if not l.startswith("```")
        ).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass
    # Try to find the first { ... } block
    try:
        start = cleaned.index("{")
        end = cleaned.rindex("}") + 1
        data = json.loads(cleaned[start:end])
        if isinstance(data, dict):
            return data
    except (ValueError, json.JSONDecodeError):
        pass
    logger.debug("LLM JSON parse failed; returning empty structure")
    return {k: [] if k not in ("description", "employee_count_band") else "" for k in expected_keys}


def _coerce_list(value: Any) -> list[str]:
    """Ensure a value from LLM JSON is a list of non-empty strings."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _coerce_str(value: Any) -> str:
    """Ensure a value from LLM JSON is a string."""
    if isinstance(value, str):
        return value.strip()
    if value is not None:
        return str(value).strip()
    return ""


# ---------------------------------------------------------------------------
# CompanyProfilerAgent
# ---------------------------------------------------------------------------

class CompanyProfilerAgent:
    """
    Builds a structured :class:`~models.CompanyProfile` for a single candidate
    company from its public web presence and exchange filings.

    Args:
        scraper: :class:`~tools.web_scraper.WebScraperTool` for fetching and
            parsing company websites.
        exchange: :class:`~tools.exchange_data.ExchangeDataTool` for fetching
            BSE/NSE listed-company data.
        search: :class:`~tools.web_search.WebSearchTool` used as fallback when
            the scraper encounters 403 / timeout / CAPTCHA.
        llm_client: An LLM client with a ``chat(prompt: str) -> str`` or
            ``generate(prompt: str) -> str`` method used to extract structured
            profile data from raw text.  When ``None``, keyword-based extraction
            is used as a fallback.

    Example::

        from tools.rate_limiter import RateLimiter
        from tools.web_scraper import WebScraperTool
        from tools.exchange_data import ExchangeDataTool
        from tools.web_search import WebSearchTool
        from agents.company_profiler import CompanyProfilerAgent

        limiter = RateLimiter(rate_per_sec=1.0)
        agent = CompanyProfilerAgent(
            scraper=WebScraperTool(rate_limiter=limiter),
            exchange=ExchangeDataTool(rate_limiter=limiter),
            search=WebSearchTool(config),
            llm_client=my_llm,
        )
        profile = agent.build_company_profile(candidate)
    """

    def __init__(
        self,
        scraper: "WebScraperTool",
        exchange: "ExchangeDataTool",
        search: "WebSearchTool",
        llm_client: Any | None = None,
    ) -> None:
        self._scraper = scraper
        self._exchange = exchange
        self._search = search
        self._llm = llm_client

        logger.info(
            "CompanyProfilerAgent initialised: llm=%s",
            type(llm_client).__name__ if llm_client else "None (keyword fallback)",
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def build_company_profile(self, candidate: CandidateCompany) -> CompanyProfile:
        """
        Build and return a :class:`~models.CompanyProfile` for *candidate*.

        Execution flow:
        1. Scrape candidate website (Req 3.1). On 403/timeout/CAPTCHA the
           scraper internally falls back to its snippet cache.  If
           ``scraped_from_snippet`` is True on the result, also perform a
           ``WebSearchTool`` search to augment snippets (Req 3.6).
        2. Fetch BSE/NSE exchange data when ``candidate.ticker`` is set
           (Req 3.2).
        3. Use the LLM (or keyword heuristics) to extract structured fields
           from the combined text corpus.
        4. Populate and return the :class:`~models.CompanyProfile`.

        Args:
            candidate: The :class:`~models.CandidateCompany` to profile.

        Returns:
            A :class:`~models.CompanyProfile` with all available fields
            populated.  ``scraped_from_snippet`` is set to ``True`` when
            the scraper was blocked (Req 3.6).
        """
        company_name = candidate.name
        logger.info("CompanyProfilerAgent: profiling '%s'", company_name)

        scraped_from_snippet = False
        website_text = ""
        website_sections: dict[str, str] = {}

        # ------------------------------------------------------------------
        # Step 1 — Scrape company website (Req 3.1)
        # ------------------------------------------------------------------
        if candidate.website:
            website_content = self._scraper.scrape(
                url=candidate.website,
                extract_sections=_SECTIONS_TO_SCRAPE,
                company_name=company_name,
            )
            scraped_from_snippet = website_content.scraped_from_snippet
            website_text = website_content.text or ""
            website_sections = website_content.sections or {}

            if scraped_from_snippet:
                # Req 3.6 — augment with WebSearchTool snippets
                logger.warning(
                    "[CompanyProfilerAgent] Scrape blocked for '%s' (%s); "
                    "augmenting via WebSearchTool.",
                    company_name,
                    candidate.website,
                )
                snippet_text = self._fetch_search_snippets(company_name)
                if snippet_text and not website_text:
                    website_text = snippet_text
        else:
            # No website — fall straight to search snippets
            logger.warning(
                "[CompanyProfilerAgent] No website URL for '%s'; "
                "falling back to search snippets.",
                company_name,
            )
            scraped_from_snippet = True
            website_text = self._fetch_search_snippets(company_name)

        # ------------------------------------------------------------------
        # Step 2 — Fetch exchange filing data (Req 3.2)
        # ------------------------------------------------------------------
        filing_text = ""
        if candidate.ticker:
            filing_text = self._fetch_exchange_data(candidate.ticker, company_name)

        # ------------------------------------------------------------------
        # Step 3 — Extract structured fields (LLM or keyword heuristics)
        # ------------------------------------------------------------------
        combined_text = "\n\n".join(
            filter(None, [
                website_text,
                "\n".join(website_sections.values()),
                filing_text,
            ])
        )

        if self._llm:
            profile_data = self._extract_with_llm(
                company_name=company_name,
                website_text=combined_text,
                filing_text=filing_text,
                scraped_from_snippet=scraped_from_snippet,
            )
        else:
            profile_data = self._extract_with_keywords(combined_text)

        # ------------------------------------------------------------------
        # Step 4 — Assemble CompanyProfile
        # ------------------------------------------------------------------
        return CompanyProfile(
            candidate=candidate,
            description=profile_data.get("description", ""),
            product_portfolio=_coerce_list(profile_data.get("product_portfolio", [])),
            customers=_coerce_list(profile_data.get("customers", [])),
            employee_count_band=_coerce_str(profile_data.get("employee_count_band", "")),
            geographies=_coerce_list(profile_data.get("geographies", [])),
            strategic_priorities=_coerce_list(profile_data.get("strategic_priorities", [])),
            quality_incidents=_coerce_list(profile_data.get("quality_incidents", [])),
            supply_chain_flags=_coerce_list(profile_data.get("supply_chain_flags", [])),
            data_maturity_signals=_coerce_list(profile_data.get("data_maturity_signals", [])),
            scraped_at=datetime.utcnow(),
            scraped_from_snippet=scraped_from_snippet,
        )

    def profile_company(self, candidate: CandidateCompany) -> CompanyProfile:
        return self.build_company_profile(candidate)

    # ------------------------------------------------------------------
    # Step 1 helpers — scraping and snippet fallback
    # ------------------------------------------------------------------

    def _fetch_search_snippets(self, company_name: str) -> str:
        """
        Use :class:`~tools.web_search.WebSearchTool` to retrieve search result
        snippets for *company_name*.  Returns concatenated snippet text.
        (Req 3.6)
        """
        queries = [
            f"{company_name} products customers automotive India",
            f"{company_name} annual report strategic priorities EV",
            f"{company_name} quality recalls supply chain",
        ]
        all_snippets: list[str] = []
        for query in queries:
            try:
                results = self._search.search(query, num_results=5)
                for r in results:
                    if r.snippet:
                        all_snippets.append(f"[{r.title}] {r.snippet}")
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "WebSearchTool search failed for '%s': %s", company_name, exc
                )
        return "\n".join(all_snippets)

    # ------------------------------------------------------------------
    # Step 2 helpers — exchange data fetching
    # ------------------------------------------------------------------

    def _fetch_exchange_data(self, ticker: str, company_name: str) -> str:
        """
        Fetch company info and financial data from BSE/NSE via
        :class:`~tools.exchange_data.ExchangeDataTool`.

        Returns a text summary suitable for LLM or keyword extraction.
        (Req 3.2)
        """
        parts: list[str] = []

        # Company info
        try:
            info = self._exchange.get_company_info(ticker)
            if info:
                parts.append(
                    f"Company: {info.get('company_name', company_name)}\n"
                    f"Sector: {info.get('sector', '')}\n"
                    f"Industry: {info.get('industry', '')}\n"
                    f"Listed: {info.get('listed_exchange', '')}"
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "ExchangeDataTool.get_company_info failed for '%s': %s",
                ticker, exc,
            )

        # Financials
        try:
            financials = self._exchange.get_financials(ticker, years=3)
            if financials:
                fy_labels = financials.get("fiscal_years", [])
                revenue = financials.get("revenue_cr", [])
                net_profit = financials.get("net_profit_cr", [])
                capex = financials.get("capex_cr", [])
                parts.append(
                    f"Fiscal years: {fy_labels}\n"
                    f"Revenue (INR Cr): {revenue}\n"
                    f"Net Profit (INR Cr): {net_profit}\n"
                    f"CapEx (INR Cr): {capex}"
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "ExchangeDataTool.get_financials failed for '%s': %s",
                ticker, exc,
            )

        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Step 3 helpers — structured field extraction
    # ------------------------------------------------------------------

    def _extract_with_llm(
        self,
        company_name: str,
        website_text: str,
        filing_text: str,
        scraped_from_snippet: bool,
    ) -> dict[str, Any]:
        """
        Use the LLM client to extract structured profile fields.

        Two LLM calls are made (when filing text is available):
        1. Website / snippet extraction → main profile fields.
        2. Filing extraction → supplement strategic_priorities,
           quality_incidents, supply_chain_flags, data_maturity_signals.

        Returns a merged dict of all profile fields.
        """
        # Truncate to avoid exceeding context windows (~8K chars each)
        max_chars = 8000
        web_truncated = website_text[:max_chars] if website_text else ""

        # --- Call 1: website/snippet ---
        prompt_template = (
            _SNIPPET_EXTRACTION_PROMPT if scraped_from_snippet
            else _PROFILE_EXTRACTION_PROMPT
        )
        prompt1 = prompt_template.format(
            company_name=company_name,
            content=web_truncated or "(no content available)",
        )
        raw1 = self._call_llm(prompt1)
        main_data = _parse_llm_json(
            raw1,
            [
                "description", "product_portfolio", "customers",
                "employee_count_band", "geographies", "strategic_priorities",
                "quality_incidents", "supply_chain_flags", "data_maturity_signals",
            ],
        )

        # --- Call 2: filing supplement (optional) ---
        if filing_text:
            filing_truncated = filing_text[:max_chars]
            prompt2 = _FILING_EXTRACTION_PROMPT.format(
                company_name=company_name,
                content=filing_truncated,
            )
            raw2 = self._call_llm(prompt2)
            filing_data = _parse_llm_json(
                raw2,
                [
                    "strategic_priorities", "quality_incidents",
                    "supply_chain_flags", "data_maturity_signals",
                ],
            )
            # Merge: append filing-derived items without duplicating
            for key in (
                "strategic_priorities",
                "quality_incidents",
                "supply_chain_flags",
                "data_maturity_signals",
            ):
                existing = _coerce_list(main_data.get(key, []))
                additions = _coerce_list(filing_data.get(key, []))
                merged = existing + [a for a in additions if a not in existing]
                main_data[key] = merged

        return main_data

    def _call_llm(self, prompt: str) -> str:
        """
        Invoke the LLM client with *prompt* and return the text response.

        Supports clients that expose:
        - `chat(prompt)` → str
        - `generate(prompt)` → str
        - `complete(prompt)` → str
        - OpenAI-style `chat.completions.create(model, messages)` via
          `self._llm.chat.completions.create`
        - A callable that accepts a single string and returns a string

        Falls back to empty string on any error.
        """
        if self._llm is None:
            return ""
        try:
            # Simple string-callable
            if callable(self._llm) and not hasattr(self._llm, "chat"):
                result = self._llm(prompt)
                return result if isinstance(result, str) else str(result)

            # chat(prompt) → str
            if hasattr(self._llm, "chat") and callable(self._llm.chat):
                # Distinguish plain .chat() from OpenAI-style .chat.completions
                chat_attr = self._llm.chat
                if hasattr(chat_attr, "completions"):
                    # OpenAI SDK style
                    model = getattr(self._llm, "model", "gpt-4o-mini")
                    response = chat_attr.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.1,
                    )
                    return response.choices[0].message.content or ""
                else:
                    result = chat_attr(prompt)
                    return result if isinstance(result, str) else str(result)

            # generate(prompt) → str
            if hasattr(self._llm, "generate") and callable(self._llm.generate):
                result = self._llm.generate(prompt)
                return result if isinstance(result, str) else str(result)

            # complete(prompt) → str
            if hasattr(self._llm, "complete") and callable(self._llm.complete):
                result = self._llm.complete(prompt)
                return result if isinstance(result, str) else str(result)

        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM call failed: %s", exc)
        return ""

    def _extract_with_keywords(self, text: str) -> dict[str, Any]:
        """
        Keyword-based extraction used when no LLM client is configured.

        Returns a dict whose structure matches the expected profile fields.
        """
        if not text:
            return {
                "description": "",
                "product_portfolio": [],
                "customers": [],
                "employee_count_band": "",
                "geographies": [],
                "strategic_priorities": [],
                "quality_incidents": [],
                "supply_chain_flags": [],
                "data_maturity_signals": [],
            }

        # Build a 2-3 sentence description from the first substantive lines
        sentences = [
            s.strip()
            for s in text.replace("\n", " ").split(". ")
            if 20 < len(s.strip()) < 300
        ]
        description = ". ".join(sentences[:3]).strip()
        if description and not description.endswith("."):
            description += "."

        return {
            "description": description,
            "product_portfolio": _extract_list_items(
                text,
                ["product", "solution", "service", "offering", "portfolio"],
            ),
            "customers": _extract_list_items(
                text,
                ["customer", "client", "oem", "partner", "serves"],
            ),
            "employee_count_band": "",
            "geographies": _extract_list_items(
                text,
                ["location", "presence", "plant", "facility", "office",
                 "headquarter", "state", "country", "region"],
            ),
            "strategic_priorities": _extract_by_keywords(
                text, _STRATEGIC_KEYWORDS
            ),
            "quality_incidents": _extract_by_keywords(
                text, _QUALITY_KEYWORDS
            ),
            "supply_chain_flags": _extract_by_keywords(
                text, _SUPPLY_CHAIN_KEYWORDS
            ),
            "data_maturity_signals": _extract_by_keywords(
                text, _DATA_MATURITY_KEYWORDS
            ),
        }
