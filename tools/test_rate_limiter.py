"""
tools/test_rate_limiter.py — Unit tests for RateLimiter (token-bucket).

Covers:
  - Default 1 req/sec per domain (Req 12.4)
  - PipelineConfig wiring via from_config() (Task 4.6)
  - Per-domain isolation
  - Thread safety (concurrent Phase-2 workers)
  - acquire() / wait() alias
  - domain_from_url() helper
  - is_allowed() non-blocking peek
  - Input validation
"""

from __future__ import annotations

import threading
import time

import pytest

# ---------------------------------------------------------------------------
# The class under test
# ---------------------------------------------------------------------------
from tools.rate_limiter import RateLimiter


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_limiter(rate: float = 1.0) -> RateLimiter:
    return RateLimiter(rate_per_sec=rate)


# ---------------------------------------------------------------------------
# 1. Construction and validation
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_default_rate_is_one(self) -> None:
        rl = RateLimiter()
        assert rl._rate == 1.0

    def test_custom_rate_stored(self) -> None:
        rl = RateLimiter(rate_per_sec=2.5)
        assert rl._rate == 2.5

    def test_zero_rate_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            RateLimiter(rate_per_sec=0)

    def test_negative_rate_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            RateLimiter(rate_per_sec=-1.0)

    def test_interval_computed(self) -> None:
        rl = RateLimiter(rate_per_sec=2.0)
        assert rl._interval == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 2. from_config() factory
# ---------------------------------------------------------------------------

class TestFromConfig:
    def test_from_config_uses_rate_limit_per_sec(self) -> None:
        """RateLimiter.from_config() must read PipelineConfig.rate_limit_per_sec."""
        # Use the lightweight models.PipelineConfig (avoids importing heavy config.py)
        from models import PipelineConfig
        cfg = PipelineConfig(rate_limit_per_sec=2.0)
        rl = RateLimiter.from_config(cfg)
        assert rl._rate == 2.0

    def test_from_config_default_is_one(self) -> None:
        """Default PipelineConfig gives 1 req/sec — satisfies Req 12.4."""
        from models import PipelineConfig
        cfg = PipelineConfig()
        rl = RateLimiter.from_config(cfg)
        assert rl._rate == 1.0

    def test_from_config_returns_rate_limiter_instance(self) -> None:
        from models import PipelineConfig
        rl = RateLimiter.from_config(PipelineConfig())
        assert isinstance(rl, RateLimiter)


# ---------------------------------------------------------------------------
# 3. domain_from_url() helper
# ---------------------------------------------------------------------------

class TestDomainFromUrl:
    def test_strips_scheme(self) -> None:
        assert RateLimiter.domain_from_url("https://screener.in/company/TATAMOTORS/") == "screener.in"

    def test_strips_www(self) -> None:
        assert RateLimiter.domain_from_url("https://www.moneycontrol.com/stocks/") == "moneycontrol.com"

    def test_strips_http_scheme(self) -> None:
        assert RateLimiter.domain_from_url("http://www.example.com/path") == "example.com"

    def test_lowercase(self) -> None:
        assert RateLimiter.domain_from_url("https://SCREENER.IN/") == "screener.in"

    def test_no_www(self) -> None:
        assert RateLimiter.domain_from_url("https://nseindia.com/get-quotes") == "nseindia.com"

    def test_bare_domain_passthrough(self) -> None:
        # If no scheme, urlparse hostname may be empty; should return original
        result = RateLimiter.domain_from_url("screener.in")
        # We accept either the domain or original — just must not raise
        assert isinstance(result, str) and len(result) > 0


# ---------------------------------------------------------------------------
# 4. acquire() — first call is immediate (bucket starts full)
# ---------------------------------------------------------------------------

class TestAcquireFirstCall:
    def test_first_acquire_returns_immediately(self) -> None:
        rl = _make_limiter()
        t0 = time.monotonic()
        rl.acquire("example.com")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"First acquire took too long: {elapsed:.3f}s"

    def test_bucket_consumed_after_first_acquire(self) -> None:
        rl = _make_limiter()
        rl.acquire("example.com")
        # Immediately after, bucket should be empty
        assert not rl.is_allowed("example.com")


# ---------------------------------------------------------------------------
# 5. acquire() — second call respects 1 req/sec rate
# ---------------------------------------------------------------------------

class TestAcquireRateEnforcement:
    def test_second_acquire_waits_approx_one_second(self) -> None:
        """Two consecutive acquires on a 1 req/sec limiter must be ≥1 s apart."""
        rl = _make_limiter(rate=1.0)
        rl.acquire("test.com")   # consume the initial token
        t0 = time.monotonic()
        rl.acquire("test.com")   # must wait ~1 s
        elapsed = time.monotonic() - t0
        # Allow ±150 ms tolerance for scheduler jitter
        assert elapsed >= 0.85, f"Rate not enforced — waited only {elapsed:.3f}s"
        assert elapsed < 1.5, f"Waited too long: {elapsed:.3f}s"

    def test_high_rate_allows_faster_requests(self) -> None:
        """At 10 req/sec the second acquire should be roughly 0.1 s after the first."""
        rl = _make_limiter(rate=10.0)
        rl.acquire("fast.com")
        t0 = time.monotonic()
        rl.acquire("fast.com")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"High-rate second acquire too slow: {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# 6. wait() alias
# ---------------------------------------------------------------------------

class TestWaitAlias:
    def test_wait_is_alias_for_acquire(self) -> None:
        """wait() and acquire() must exhibit identical blocking behaviour."""
        rl = _make_limiter()
        # Both first calls should return quickly (bucket starts full)
        t0 = time.monotonic()
        rl.wait("alias-test.com")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05

    def test_wait_consumes_token(self) -> None:
        rl = _make_limiter()
        rl.wait("alias.com")
        assert not rl.is_allowed("alias.com")


# ---------------------------------------------------------------------------
# 7. Per-domain isolation
# ---------------------------------------------------------------------------

class TestPerDomainIsolation:
    def test_domains_are_independent(self) -> None:
        """Consuming domain-A's token must not affect domain-B's token."""
        rl = _make_limiter()
        rl.acquire("domain-a.com")
        # domain-b is untouched — first acquire should be immediate
        t0 = time.monotonic()
        rl.acquire("domain-b.com")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"Domain isolation broken — waited {elapsed:.3f}s"

    def test_separate_buckets_created(self) -> None:
        rl = _make_limiter()
        rl.acquire("alpha.com")
        rl.acquire("beta.com")
        assert "alpha.com" in rl._buckets
        assert "beta.com" in rl._buckets


# ---------------------------------------------------------------------------
# 8. is_allowed() non-blocking peek
# ---------------------------------------------------------------------------

class TestIsAllowed:
    def test_true_before_first_acquire(self) -> None:
        rl = _make_limiter()
        assert rl.is_allowed("fresh.com") is True

    def test_false_immediately_after_acquire(self) -> None:
        rl = _make_limiter()
        rl.acquire("fresh.com")
        assert rl.is_allowed("fresh.com") is False

    def test_does_not_consume_token(self) -> None:
        """is_allowed() must be read-only — repeated calls must not drain tokens."""
        rl = _make_limiter()
        for _ in range(5):
            assert rl.is_allowed("peek.com") is True
        # First actual acquire should still be immediate
        t0 = time.monotonic()
        rl.acquire("peek.com")
        assert time.monotonic() - t0 < 0.05


# ---------------------------------------------------------------------------
# 9. Thread safety
# ---------------------------------------------------------------------------

class TestThreadSafety:
    def test_concurrent_acquires_are_serialised(self) -> None:
        """
        Ten threads each acquiring once on the same domain must produce
        timestamps at least 1/rate apart (serialised, not parallel).

        We use a fast rate (10 req/sec) to keep the test under ~1 s wall-clock.
        """
        rl = _make_limiter(rate=10.0)
        N = 5
        timestamps: list[float] = []
        barrier = threading.Barrier(N)

        def worker():
            barrier.wait()  # all threads start simultaneously
            rl.acquire("concurrent.com")
            timestamps.append(time.monotonic())

        threads = [threading.Thread(target=worker) for _ in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(timestamps) == N, "Not all threads completed"

        timestamps.sort()
        gaps = [timestamps[i + 1] - timestamps[i] for i in range(N - 1)]
        # Each consecutive acquire must wait ~0.1 s (1/10 rate), allow 50 ms slack
        for gap in gaps:
            assert gap >= 0.05, f"Thread serialisation broken — gap {gap:.3f}s"

    def test_no_data_race_multiple_domains(self) -> None:
        """Multiple threads on different domains must not corrupt bucket state."""
        rl = _make_limiter(rate=5.0)
        errors: list[Exception] = []

        def worker(domain: str) -> None:
            try:
                for _ in range(3):
                    rl.acquire(domain)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(f"domain{i}.com",))
            for i in range(10)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        assert not errors, f"Thread errors: {errors}"
