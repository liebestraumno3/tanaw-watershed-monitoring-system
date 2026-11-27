"""Thread-safe in-memory sliding-window rate limiter for authentication endpoints."""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any, Hashable

from app.core.config import parse_int_env

DEFAULT_AUTH_RATE_LIMIT_MAX_ATTEMPTS = 10
DEFAULT_AUTH_RATE_LIMIT_WINDOW_SECONDS = 300


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter backed by per-key monotonic timestamp deques."""

    def __init__(
        self,
        max_attempts: int | None = None,
        window_seconds: int | None = None,
        *,
        max_attempts_env: str = "AUTH_RATE_LIMIT_MAX_ATTEMPTS",
        window_seconds_env: str = "AUTH_RATE_LIMIT_WINDOW_SECONDS",
        default_max_attempts: int = DEFAULT_AUTH_RATE_LIMIT_MAX_ATTEMPTS,
        default_window_seconds: int = DEFAULT_AUTH_RATE_LIMIT_WINDOW_SECONDS,
    ) -> None:
        self._max_attempts = max_attempts
        self._window_seconds = window_seconds
        self._max_attempts_env = max_attempts_env
        self._window_seconds_env = window_seconds_env
        self._default_max_attempts = default_max_attempts
        self._default_window_seconds = default_window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[Hashable, deque[float]] = {}

    def _resolve_limits(self) -> tuple[int, int]:
        max_attempts = (
            max(0, int(self._max_attempts))
            if self._max_attempts is not None
            else parse_int_env(
                self._max_attempts_env,
                self._default_max_attempts,
                minimum=0,
            )
        )
        window_seconds = (
            max(1, int(self._window_seconds))
            if self._window_seconds is not None
            else parse_int_env(
                self._window_seconds_env,
                self._default_window_seconds,
                minimum=1,
            )
        )
        return max_attempts, window_seconds

    def check_and_record(self, key: Hashable) -> tuple[bool, int]:
        """Check whether ``key`` is within its rate limit and record the attempt if allowed.

        Returns ``(allowed, retry_after_seconds)``. When ``max_attempts <= 0``,
        rate limiting is disabled and ``(True, 0)`` is returned.
        """
        max_attempts, window_seconds = self._resolve_limits()
        if max_attempts <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_attempts:
                retry_after = max(1, math.ceil((bucket[0] + window_seconds) - now))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def clear(self, key: Hashable) -> None:
        """Clear recorded attempts for a single key (e.g. after a successful login)."""
        with self._lock:
            self._buckets.pop(key, None)

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets."""
        with self._lock:
            self._buckets.clear()


def extract_client_ip(request: Any) -> str:
    """Resolve client IP from reverse-proxy X-Real-IP (see deploy/Caddyfile.example) or socket client."""
    headers = getattr(request, "headers", None)
    if headers is not None:
        real_ip = headers.get("X-Real-IP") or headers.get("x-real-ip")
        if real_ip:
            stripped = str(real_ip).strip()
            if stripped:
                return stripped
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client is not None else None
    if host:
        stripped_host = str(host).strip()
        if stripped_host:
            return stripped_host
    return "unknown"


login_rate_limiter = SlidingWindowRateLimiter()
