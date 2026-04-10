"""Token-bucket rate limiter for LLM API calls with per-model limits."""

import time
import threading

__version__ = "0.1.0"


class TokenBucket:
    """Token bucket rate limiter."""

    def __init__(self, rate, capacity):
        self.rate = rate  # tokens per second
        self.capacity = capacity
        self._tokens = capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last_refill = now

    def acquire(self, tokens=1):
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def wait(self, tokens=1, timeout=None):
        start = time.monotonic()
        while True:
            if self.acquire(tokens):
                return True
            if timeout is not None and (time.monotonic() - start) >= timeout:
                return False
            time.sleep(0.01)

    @property
    def available(self):
        with self._lock:
            self._refill()
            return self._tokens


class RateLimiter:
    """Per-model rate limiter for LLM APIs."""

    # Default RPM limits for common models
    DEFAULT_LIMITS = {
        "gpt-4o": {"rpm": 500, "tpm": 30000},
        "gpt-4o-mini": {"rpm": 5000, "tpm": 150000},
        "gpt-4": {"rpm": 200, "tpm": 10000},
        "gpt-3.5-turbo": {"rpm": 3500, "tpm": 90000},
        "claude-3.5-sonnet": {"rpm": 1000, "tpm": 80000},
        "claude-3-opus": {"rpm": 500, "tpm": 40000},
        "claude-3-haiku": {"rpm": 2000, "tpm": 100000},
    }

    def __init__(self, custom_limits=None):
        self._buckets = {}
        self._limits = {**self.DEFAULT_LIMITS}
        if custom_limits:
            self._limits.update(custom_limits)

    def _get_bucket(self, model):
        if model not in self._buckets:
            limits = self._limits.get(model, {"rpm": 100, "tpm": 10000})
            rps = limits["rpm"] / 60
            self._buckets[model] = TokenBucket(rate=rps, capacity=limits["rpm"])
        return self._buckets[model]

    def acquire(self, model):
        return self._get_bucket(model).acquire()

    def wait(self, model, timeout=30):
        return self._get_bucket(model).wait(timeout=timeout)

    def available(self, model):
        return self._get_bucket(model).available

    def set_limit(self, model, rpm=None, tpm=None):
        self._limits[model] = {"rpm": rpm or 100, "tpm": tpm or 10000}
        if model in self._buckets:
            del self._buckets[model]


def rate_limited(limiter, model):
    """Decorator to rate-limit a function call."""
    def decorator(fn):
        def wrapper(*args, **kwargs):
            limiter.wait(model)
            return fn(*args, **kwargs)
        return wrapper
    return decorator
