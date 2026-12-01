"""
Abuse protection for the public AI assistant endpoint (POST /api/assistant/chat).

Two independent controls:

1. Per-client request limit (sliding 60-second window + UTC-day counter). Over the limit
   the endpoint answers 429 with a Retry-After header. Rejected requests do not count.
2. Global daily budget of upstream OpenRouter HTTP requests across all clients (one slot
   per model attempt, so fallback retries count too). When it is spent, the assistant
   answers with its deterministic grounded summary instead of erroring, so the demo keeps
   working at zero cost.

Requests rejected by schema validation (422) still count against the per-client limit:
the limiter runs before body validation, on purpose, so malformed floods are throttled too.

Client identity is the TCP peer address (request.client.host). X-Forwarded-For is
ignored unless LOADLY_TRUSTED_PROXY_HOPS is set to the number of reverse proxies in
front of the app; the client is then the Nth entry from the right, i.e. the address
recorded by the outermost proxy you control. Left-hand entries are client-supplied and
spoofable, so they are never used. IPv6 clients are grouped by /64, because a single
host can usually rotate through a whole /64.

LIMITATION: all state is in memory and per process. It resets on restart and is not
shared between workers or replicas; run a single worker (the Docker image does) or the
effective limits multiply by the number of processes. The number of tracked clients is
bounded (least recently seen are evicted first), so the limiter cannot be used to
exhaust memory; an attacker rotating through more than MAX_TRACKED_CLIENTS addresses can
reset other clients' daily counters, but the global LLM budget still bounds the cost.
"""

import ipaddress
import logging
import math
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional

from fastapi import HTTPException, Request, status

logger = logging.getLogger(__name__)

CHAT_RATE_PER_MIN_ENV = "LOADLY_CHAT_RATE_PER_MIN"
CHAT_RATE_PER_DAY_ENV = "LOADLY_CHAT_RATE_PER_DAY"
LLM_DAILY_CAP_ENV = "LOADLY_LLM_DAILY_CAP"
TRUSTED_PROXY_HOPS_ENV = "LOADLY_TRUSTED_PROXY_HOPS"

DEFAULT_CHAT_RATE_PER_MIN = 10
DEFAULT_CHAT_RATE_PER_DAY = 100
DEFAULT_LLM_DAILY_CAP = 500
DEFAULT_TRUSTED_PROXY_HOPS = 0  # 0 = never read X-Forwarded-For

MAX_RATE_SETTING = 1_000_000
MAX_TRUSTED_PROXY_HOPS = 10
MAX_TRACKED_CLIENTS = 10_000

SECONDS_PER_MINUTE = 60
SECONDS_PER_DAY = 86_400
IPV6_CLIENT_PREFIX_LEN = 64
MAX_CLIENT_KEY_CHARS = 64
MAX_FORWARDED_FOR_CHARS = 2048
MAX_LOGGED_ENV_CHARS = 32
UNKNOWN_CLIENT_KEY = "unknown"
FORWARDED_FOR_HEADER = "x-forwarded-for"

RATE_LIMIT_DETAIL_TEMPLATE = "Too many questions. Please try again in {seconds} seconds."
LLM_UNAVAILABLE_NOTE = (
    "_The AI model is temporarily unavailable (daily demo limit reached), "
    "so this answer is a direct summary of the forecast data._"
)


@dataclass(frozen=True)
class ChatLimitSettings:
    per_minute: int = DEFAULT_CHAT_RATE_PER_MIN
    per_day: int = DEFAULT_CHAT_RATE_PER_DAY
    llm_daily_cap: int = DEFAULT_LLM_DAILY_CAP
    trusted_proxy_hops: int = DEFAULT_TRUSTED_PROXY_HOPS


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after_seconds: int = 0


def read_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    """Read an integer env var in [minimum, maximum]; on a bad value log a warning and use the default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    shown = raw[:MAX_LOGGED_ENV_CHARS]
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("%s=%r is not an integer; using the default %d", name, shown, default)
        return default
    if not minimum <= value <= maximum:
        logger.warning("%s=%d is outside [%d, %d]; using the default %d", name, value, minimum, maximum, default)
        return default
    return value


def load_chat_limit_settings() -> ChatLimitSettings:
    """Build settings from the environment (bad values fall back to defaults with a warning)."""
    return ChatLimitSettings(
        per_minute=read_int_env(CHAT_RATE_PER_MIN_ENV, DEFAULT_CHAT_RATE_PER_MIN, 1, MAX_RATE_SETTING),
        per_day=read_int_env(CHAT_RATE_PER_DAY_ENV, DEFAULT_CHAT_RATE_PER_DAY, 1, MAX_RATE_SETTING),
        # 0 is allowed: never call the LLM, always answer with the grounded summary.
        llm_daily_cap=read_int_env(LLM_DAILY_CAP_ENV, DEFAULT_LLM_DAILY_CAP, 0, MAX_RATE_SETTING),
        trusted_proxy_hops=read_int_env(
            TRUSTED_PROXY_HOPS_ENV, DEFAULT_TRUSTED_PROXY_HOPS, 0, MAX_TRUSTED_PROXY_HOPS
        ),
    )


def _day_index(wall_seconds: float) -> int:
    return int(wall_seconds // SECONDS_PER_DAY)


def _seconds_until_next_utc_day(wall_seconds: float) -> int:
    return math.ceil((_day_index(wall_seconds) + 1) * SECONDS_PER_DAY - wall_seconds)


@dataclass
class _ClientWindow:
    minute_hits: Deque[float]  # monotonic timestamps of accepted requests in the last minute
    day_index: int
    day_count: int


class ClientRateLimiter:
    """Thread-safe per-client limiter: N requests per sliding minute and M per UTC day."""

    def __init__(
        self,
        per_minute: int,
        per_day: int,
        max_clients: int = MAX_TRACKED_CLIENTS,
        monotonic: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._per_minute = per_minute
        self._per_day = per_day
        self._max_clients = max_clients
        self._monotonic = monotonic
        self._wall = wall
        self._clients: "OrderedDict[str, _ClientWindow]" = OrderedDict()
        self._lock = threading.Lock()

    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def _window_for(self, key: str, day: int) -> _ClientWindow:
        window = self._clients.get(key)
        if window is None:
            window = _ClientWindow(deque(maxlen=self._per_minute), day, 0)
            self._clients[key] = window
            if len(self._clients) > self._max_clients:
                self._clients.popitem(last=False)  # evict the least recently seen client
            return window
        self._clients.move_to_end(key)
        if window.day_index != day:
            window.day_index = day
            window.day_count = 0
        return window

    def check(self, key: str) -> RateLimitDecision:
        """Record a request for `key` if it is within limits; otherwise report how long to wait."""
        now = self._monotonic()
        wall_now = self._wall()
        day = _day_index(wall_now)
        with self._lock:
            window = self._window_for(key, day)
            hits = window.minute_hits
            while hits and hits[0] <= now - SECONDS_PER_MINUTE:
                hits.popleft()

            is_minute_full = len(hits) >= self._per_minute
            is_day_full = window.day_count >= self._per_day
            if is_minute_full or is_day_full:
                retry_after = math.ceil(hits[0] + SECONDS_PER_MINUTE - now) if is_minute_full else 0
                if is_day_full:
                    retry_after = max(retry_after, _seconds_until_next_utc_day(wall_now))
                return RateLimitDecision(allowed=False, retry_after_seconds=max(1, retry_after))

            hits.append(now)
            window.day_count += 1
            return RateLimitDecision(allowed=True)


class DailyCallBudget:
    """Thread-safe global counter of upstream LLM requests per UTC day."""

    def __init__(self, daily_cap: int, wall: Callable[[], float] = time.time) -> None:
        self._daily_cap = daily_cap
        self._wall = wall
        self._day = _day_index(wall())
        self._used = 0
        self._exhaustion_logged = False
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def try_acquire(self) -> bool:
        """Consume one request from today's budget; False when the budget is spent."""
        day = _day_index(self._wall())
        with self._lock:
            if day != self._day:
                self._day = day
                self._used = 0
                self._exhaustion_logged = False
            if self._used >= self._daily_cap:
                if not self._exhaustion_logged:
                    logger.warning(
                        "Daily LLM request cap (%d) reached; the assistant uses its grounded summary until 00:00 UTC",
                        self._daily_cap,
                    )
                    self._exhaustion_logged = True
                return False
            self._used += 1
            return True


def _normalize_ip(candidate: str) -> Optional[str]:
    """Return a limiter key for an IP literal (IPv6 grouped by /64), or None if not an IP."""
    text = candidate.strip()
    if text.startswith("[") and "]" in text:  # "[2001:db8::1]:443"
        text = text[1:text.index("]")]
    elif text.count(":") == 1:  # "203.0.113.7:51234"
        text = text.split(":", 1)[0]
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/{IPV6_CLIENT_PREFIX_LEN}", strict=False))
    return str(ip)


def client_key_from_request(request: Request, trusted_proxy_hops: int) -> str:
    """Identify the client for rate limiting; see the module docstring for the trust model."""
    peer = request.client.host if request.client else ""
    if trusted_proxy_hops > 0:
        forwarded = ",".join(request.headers.getlist(FORWARDED_FOR_HEADER))[-MAX_FORWARDED_FOR_CHARS:]
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        if len(hops) >= trusted_proxy_hops:
            from_proxy = _normalize_ip(hops[-trusted_proxy_hops])
            if from_proxy is not None:
                return from_proxy
    # Fewer entries than proxies, or garbage: fall back to the peer (the proxy itself),
    # which groups such requests together, i.e. stricter rather than bypassable.
    return _normalize_ip(peer) or (peer[:MAX_CLIENT_KEY_CHARS] or UNKNOWN_CLIENT_KEY)


# ---------------------------------------------------------------------------
# Process-wide state, built lazily so .env (loaded by server.py after the routes
# import) is honoured. Tests call reset_chat_limits() to start clean.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _ChatLimitState:
    settings: ChatLimitSettings
    limiter: ClientRateLimiter
    budget: DailyCallBudget


_state: Optional[_ChatLimitState] = None
_state_lock = threading.Lock()


def _build_state(settings: ChatLimitSettings) -> _ChatLimitState:
    return _ChatLimitState(
        settings=settings,
        limiter=ClientRateLimiter(settings.per_minute, settings.per_day),
        budget=DailyCallBudget(settings.llm_daily_cap),
    )


def _get_state() -> _ChatLimitState:
    global _state
    with _state_lock:
        if _state is None:
            _state = _build_state(load_chat_limit_settings())
        return _state


def reset_chat_limits(settings: Optional[ChatLimitSettings] = None) -> None:
    """Drop all counters; the next request rebuilds them from `settings` or the environment."""
    global _state
    with _state_lock:
        _state = _build_state(settings) if settings is not None else None


def enforce_chat_rate_limit(request: Request) -> None:
    """FastAPI dependency: raise 429 with Retry-After when the client is over its limit."""
    state = _get_state()
    key = client_key_from_request(request, state.settings.trusted_proxy_hops)
    decision = state.limiter.check(key)
    if decision.allowed:
        return
    seconds = decision.retry_after_seconds
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=RATE_LIMIT_DETAIL_TEMPLATE.format(seconds=seconds),
        headers={"Retry-After": str(seconds)},
    )


class LlmCallGate:
    """Callable handed to RAGEngine.query, consulted before each upstream request: consumes one
    slot of the global LLM budget and records a denial."""

    def __init__(self) -> None:
        self.denied = False

    def __call__(self) -> bool:
        allowed = _get_state().budget.try_acquire()
        self.denied = not allowed
        return allowed
