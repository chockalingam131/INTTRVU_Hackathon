"""
tools/rate_limiter.py — Token-bucket rate limiter for per-domain request throttling.

Implements a thread-safe token-bucket algorithm that enforces a configurable
maximum requests-per-second per domain. Used by WebSearchTool and
WebScraperTool to stay within polite-crawling limits.

Requirements: 12.4
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Dict
from urllib.parse import urlparse

if TYPE_CHECKING:
    # Avoid a circular import at runtime; PipelineConfig is only needed for
    # the from_config() classmethod type signature.
    from models import PipelineConfig


class RateLimiter:
    """
    Per-domain token-bucket rate limiter.

    Each domain gets its own independent bucket.  A bucket starts full (one
    token).  Consuming a token allows one HTTP request; tokens refill at
    ``rate_per_sec`` tokens per second up to a maximum of one token.

    Thread safety is achieved with a per-instance :class:`threading.Lock` so
    that concurrent Phase-2 workers cannot race on bucket state.

    Args:
        rate_per_sec: Maximum requests per second per domain (default 1.0).
                      Must be positive.  Fractional values are accepted
                      (e.g. 0.5 → one request every two seconds).

    Usage::

        limiter = RateLimiter(rate_per_sec=1.0)
        limiter.acquire("screener.in")   # blocks until slot available
        response = requests.get("https://screener.in/company/TATAMOTORS/")

    Or construct directly from a ``PipelineConfig``::

        limiter = RateLimiter.from_config(config)
        limiter.acquire(RateLimiter.domain_from_url(url))
    """

    def __init__(self, rate_per_sec: float = 1.0) -> None:
        if rate_per_sec <= 0:
            raise ValueError(f"rate_per_sec must be positive, got {rate_per_sec}")

        self._rate: float = rate_per_sec
        # interval between successive requests in seconds
        self._interval: float = 1.0 / rate_per_sec

        # Per-domain state: maps domain → {"tokens": float, "last_refill": float}
        self._buckets: Dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Class-level factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "PipelineConfig") -> "RateLimiter":
        """
        Construct a :class:`RateLimiter` from a :class:`~models.PipelineConfig`.

        Uses ``config.rate_limit_per_sec`` as the per-domain rate.  The
        default value in ``PipelineConfig`` is ``1.0`` (1 request per second),
        satisfying Requirement 12.4.

        Args:
            config: The pipeline-wide configuration object.

        Returns:
            A fully initialised :class:`RateLimiter` instance.

        Example::

            from config import PipelineConfig
            limiter = RateLimiter.from_config(PipelineConfig())
        """
        return cls(rate_per_sec=config.rate_limit_per_sec)

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def domain_from_url(url: str) -> str:
        """
        Extract the bare hostname (domain) from a full URL.

        Leading ``www.`` prefixes are stripped so that
        ``https://www.screener.in/…`` and ``https://screener.in/…`` map to
        the same bucket.

        Args:
            url: A full URL string (e.g. ``"https://www.screener.in/company/…"``).

        Returns:
            The lowercase domain without scheme or path, e.g. ``"screener.in"``.
            Returns the original ``url`` unchanged if parsing fails.

        Example::

            domain = RateLimiter.domain_from_url("https://www.moneycontrol.com/stocks/")
            # → "moneycontrol.com"
        """
        try:
            hostname = urlparse(url).hostname or url
            # Strip leading "www." so www.screener.in and screener.in share a bucket
            if hostname.startswith("www."):
                hostname = hostname[4:]
            return hostname.lower()
        except Exception:
            return url

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_create_bucket(self, domain: str) -> dict:
        """Return the bucket dict for *domain*, creating it if needed."""
        if domain not in self._buckets:
            self._buckets[domain] = {
                "tokens": 1.0,
                "last_refill": time.monotonic(),
            }
        return self._buckets[domain]

    def _refill(self, bucket: dict) -> None:
        """Add tokens to *bucket* based on elapsed time since last refill."""
        now = time.monotonic()
        elapsed = now - bucket["last_refill"]
        earned = elapsed * self._rate
        bucket["tokens"] = min(1.0, bucket["tokens"] + earned)
        bucket["last_refill"] = now

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def acquire(self, domain: str) -> None:
        """
        Block the calling thread until a request slot for *domain* is available,
        then consume that slot.

        This is the primary method callers should use before every external
        HTTP request.  If a token is already in the bucket the call returns
        immediately (zero delay).  Otherwise the thread sleeps for precisely
        the duration needed for the bucket to refill to one token, then
        consumes it.

        Thread-safe: multiple Phase-2 worker threads may call this
        concurrently for the same or different domains without data races.

        Args:
            domain: The target domain string (e.g. ``"screener.in"``).
                    Use :meth:`domain_from_url` to extract a domain from a
                    full URL before passing it here.

        Example::

            limiter.acquire("moneycontrol.com")
            response = requests.get("https://moneycontrol.com/financials/…")
        """
        while True:
            with self._lock:
                bucket = self._get_or_create_bucket(domain)
                self._refill(bucket)

                if bucket["tokens"] >= 1.0:
                    bucket["tokens"] -= 1.0
                    return  # allowed — consume token and proceed

                # Calculate exact sleep needed for one token to become available
                deficit = 1.0 - bucket["tokens"]
                sleep_for = deficit / self._rate

            # Sleep outside the lock so other threads are not blocked
            time.sleep(sleep_for)

    def wait(self, domain: str) -> None:
        """
        Alias for :meth:`acquire`.  Kept for backwards compatibility.

        Prefer :meth:`acquire` in new code.

        Args:
            domain: The target domain (e.g. ``"screener.in"``).
        """
        self.acquire(domain)

    def is_allowed(self, domain: str) -> bool:
        """
        Non-blocking check: return ``True`` if a request to *domain* can be
        made right now *without* consuming a token or modifying any state.

        This is a read-only peek at the simulated bucket level; it does
        **not** reserve or consume a token.  Use :meth:`acquire` when you
        want to actually gate a request.

        Args:
            domain: The target domain (e.g. ``"google.com"``).

        Returns:
            ``True`` if the bucket currently holds at least one token after
            a simulated refill; ``False`` otherwise.
        """
        with self._lock:
            bucket = self._get_or_create_bucket(domain)
            # Simulate a refill on a temporary copy to keep state unchanged
            now = time.monotonic()
            elapsed = now - bucket["last_refill"]
            earned = elapsed * self._rate
            simulated_tokens = min(1.0, bucket["tokens"] + earned)
            return simulated_tokens >= 1.0
