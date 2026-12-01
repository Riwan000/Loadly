"""
Abuse protection for POST /api/assistant/chat (api/rate_limit.py): per-client 429 limits,
X-Forwarded-For trust model, global daily LLM budget with grounded fallback, env parsing.

The autouse conftest fixture `isolated_chat_limits` resets limiter state around every test.
OpenRouter is always mocked; nothing here makes a network call.
"""

import logging

import pytest
from fastapi.testclient import TestClient

import api.routes as routes
from api import rate_limit
from api.rate_limit import (
    CHAT_RATE_PER_DAY_ENV,
    CHAT_RATE_PER_MIN_ENV,
    DEFAULT_CHAT_RATE_PER_DAY,
    DEFAULT_CHAT_RATE_PER_MIN,
    DEFAULT_LLM_DAILY_CAP,
    DEFAULT_TRUSTED_PROXY_HOPS,
    LLM_DAILY_CAP_ENV,
    LLM_UNAVAILABLE_NOTE,
    SECONDS_PER_DAY,
    SECONDS_PER_MINUTE,
    TRUSTED_PROXY_HOPS_ENV,
    ChatLimitSettings,
    ClientRateLimiter,
    DailyCallBudget,
    load_chat_limit_settings,
    reset_chat_limits,
)
from api.schemas import CHAT_MESSAGE_MAX_CHARS
from server import app
from utils import rag_engine as rag_engine_module
from utils.rag_engine import RAGEngine
from utils.vector_store import VectorStore

CHAT_URL = "/api/assistant/chat"
CLIENT_A = ("203.0.113.10", 50000)
CLIENT_B = ("203.0.113.20", 50000)
PROXY_PEER = ("10.0.0.5", 50000)
SMALL_PER_MINUTE = 2
OUT_OF_SCOPE_BODY = {"message": "tell me a joke"}
LLM_REPLY = "LLM answer about peak demand."
EMBEDDING_DIM = 384
FORECAST_CONTEXT = {
    "state": "Kerala",
    "horizon_days": 7,
    "start_date": "2026-11-21",
    "end_date": "2026-11-27",
    "avg_demand": 90.0,
    "peak_demand": 97.5,
    "peak_date": "2026-11-24",
    "min_demand": 85.0,
    "high_risk_days_count": 0,
    "high_risk_dates": [],
}


class FakeClock:
    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _client(peer=CLIENT_A) -> TestClient:
    return TestClient(app, client=peer)


@pytest.fixture
def out_of_scope_chat(monkeypatch):
    """Short-circuit the endpoint before any RAG/LLM work so only the limiter is exercised."""
    monkeypatch.setattr(routes, "is_query_in_scope", lambda _q: False)


# ---------------------------------------------------------------------------
# Limiter unit tests
# ---------------------------------------------------------------------------
def test_limiter_blocks_after_per_minute_limit_and_recovers():
    mono = FakeClock(1000.0)
    wall = FakeClock(SECONDS_PER_DAY * 100 + 10.0)
    limiter = ClientRateLimiter(per_minute=3, per_day=100, monotonic=mono, wall=wall)

    for _ in range(3):
        assert limiter.check("a").allowed
    denied = limiter.check("a")
    assert not denied.allowed
    assert 1 <= denied.retry_after_seconds <= SECONDS_PER_MINUTE

    mono.now += SECONDS_PER_MINUTE + 1
    assert limiter.check("a").allowed


def test_limiter_retry_after_counts_from_oldest_hit():
    mono = FakeClock(0.0)
    limiter = ClientRateLimiter(per_minute=2, per_day=100, monotonic=mono, wall=FakeClock(0.0))
    limiter.check("a")
    mono.now = 20.0
    limiter.check("a")
    mono.now = 30.0
    assert limiter.check("a").retry_after_seconds == SECONDS_PER_MINUTE - 30


def test_limiter_daily_limit_waits_until_utc_midnight():
    seconds_into_day = 3600.0
    wall = FakeClock(SECONDS_PER_DAY * 100 + seconds_into_day)
    mono = FakeClock(0.0)
    limiter = ClientRateLimiter(per_minute=100, per_day=2, monotonic=mono, wall=wall)

    assert limiter.check("a").allowed
    assert limiter.check("a").allowed
    denied = limiter.check("a")
    assert not denied.allowed
    assert denied.retry_after_seconds == SECONDS_PER_DAY - seconds_into_day

    wall.now += SECONDS_PER_DAY
    mono.now += SECONDS_PER_DAY
    assert limiter.check("a").allowed


def test_limiter_rejected_requests_do_not_consume_quota():
    mono = FakeClock(0.0)
    limiter = ClientRateLimiter(per_minute=1, per_day=2, monotonic=mono, wall=FakeClock(0.0))
    assert limiter.check("a").allowed
    for _ in range(5):
        assert not limiter.check("a").allowed
    mono.now += SECONDS_PER_MINUTE + 1
    assert limiter.check("a").allowed  # day quota (2) was not burned by the rejections


def test_limiter_memory_is_bounded_by_evicting_least_recent():
    limiter = ClientRateLimiter(per_minute=1, per_day=1, max_clients=3)
    for key in ("a", "b", "c", "d", "e"):
        limiter.check(key)
    assert limiter.tracked_clients() == 3
    assert limiter.check("e").allowed is False  # most recent entries are kept
    assert limiter.check("a").allowed is True   # oldest was evicted


def test_daily_budget_caps_and_resets_next_utc_day():
    wall = FakeClock(SECONDS_PER_DAY * 100 + 5.0)
    budget = DailyCallBudget(daily_cap=2, wall=wall)
    assert budget.try_acquire() and budget.try_acquire()
    assert not budget.try_acquire()
    assert budget.used == 2
    wall.now += SECONDS_PER_DAY
    assert budget.try_acquire()


def test_daily_budget_zero_never_allows():
    assert DailyCallBudget(daily_cap=0).try_acquire() is False


# ---------------------------------------------------------------------------
# Endpoint: per-client 429
# ---------------------------------------------------------------------------
def test_chat_returns_429_with_retry_after_after_limit(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=SMALL_PER_MINUTE))
    client = _client()
    for _ in range(SMALL_PER_MINUTE):
        assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 200

    res = client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY)
    assert res.status_code == 429
    retry_after = int(res.headers["Retry-After"])
    assert 1 <= retry_after <= SECONDS_PER_MINUTE
    detail = res.json()["detail"]
    assert detail.startswith("Too many questions")
    assert str(retry_after) in detail


def test_chat_429_does_not_leak_internals(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=1))
    client = _client()
    client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY)
    res = client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY)
    assert res.status_code == 429
    assert set(res.json()) == {"detail"}
    for internal in ("203.0.113", "rate_limit", "Traceback", "LOADLY_"):
        assert internal not in res.text


def test_chat_daily_limit_returns_429(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=100, per_day=1))
    client = _client()
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 200
    res = client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY)
    assert res.status_code == 429
    assert 1 <= int(res.headers["Retry-After"]) <= SECONDS_PER_DAY


def test_chat_limits_are_independent_per_ip(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=1))
    client_a, client_b = _client(CLIENT_A), _client(CLIENT_B)
    assert client_a.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 200
    assert client_a.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 429
    assert client_b.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 200


def test_other_endpoints_are_not_rate_limited(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=1))
    client = _client()
    client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY)
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 429
    assert client.get("/api/assistant/suggestions?state=Kerala").status_code == 200


# ---------------------------------------------------------------------------
# Client identity: X-Forwarded-For trust model
# ---------------------------------------------------------------------------
def test_forwarded_for_is_ignored_by_default(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=1))
    client = _client(PROXY_PEER)
    first = client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "198.51.100.1"})
    spoofed = client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "198.51.100.2"})
    assert first.status_code == 200
    assert spoofed.status_code == 429  # a fresh XFF value must not buy a fresh quota


def test_forwarded_for_used_when_proxy_hops_configured(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=1, trusted_proxy_hops=1))
    client = _client(PROXY_PEER)
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "198.51.100.1"}).status_code == 200
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "198.51.100.2"}).status_code == 200
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "198.51.100.1"}).status_code == 429


def test_client_supplied_forwarded_entries_are_not_trusted(out_of_scope_chat):
    """With one trusted proxy only the rightmost entry counts; left-hand entries are attacker-controlled."""
    reset_chat_limits(ChatLimitSettings(per_minute=1, trusted_proxy_hops=1))
    client = _client(PROXY_PEER)
    first = client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "1.1.1.1, 198.51.100.7"})
    spoofed = client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "2.2.2.2, 198.51.100.7"})
    assert first.status_code == 200
    assert spoofed.status_code == 429


def test_garbage_forwarded_for_falls_back_to_peer(out_of_scope_chat):
    reset_chat_limits(ChatLimitSettings(per_minute=1, trusted_proxy_hops=1))
    client = _client(PROXY_PEER)
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "not-an-ip"}).status_code == 200
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY, headers={"X-Forwarded-For": "also-garbage"}).status_code == 429


@pytest.mark.parametrize("raw, expected", [
    ("203.0.113.7", "203.0.113.7"),
    ("203.0.113.7:51234", "203.0.113.7"),
    ("::ffff:203.0.113.7", "203.0.113.7"),
    ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
    ("[2001:db8:1:2:bbbb::9]:443", "2001:db8:1:2::/64"),
    ("not-an-ip", None),
])
def test_ip_normalization(raw, expected):
    assert rate_limit._normalize_ip(raw) == expected


# ---------------------------------------------------------------------------
# Global LLM budget -> grounded fallback (counts upstream OpenRouter HTTP requests)
# ---------------------------------------------------------------------------
HTTP_OK = 200
HTTP_SERVICE_UNAVAILABLE = 503
CHAT_BODY = {"message": "What is the peak demand?", "state": "Kerala"}


class FakeHttpResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": LLM_REPLY}}]}


@pytest.fixture
def upstream(monkeypatch):
    """Mock OpenRouter at the HTTP layer; `upstream["status"]` sets the reply status, `calls` counts requests."""
    state = {"calls": 0, "status": HTTP_OK}

    def fake_post(url, **_kwargs):
        state["calls"] += 1
        return FakeHttpResponse(state["status"])

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-dummy-key")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.setattr(rag_engine_module.requests, "post", fake_post)
    monkeypatch.setattr(rag_engine_module, "get_embeddings", lambda texts: [[0.0] * EMBEDDING_DIM for _ in texts])
    return state


@pytest.fixture
def mocked_rag(monkeypatch, upstream):
    """A real RAGEngine over an empty store behind the endpoint; OpenRouter mocked by `upstream`."""
    engine = RAGEngine(VectorStore(dimension=EMBEDDING_DIM, index_path=None))
    monkeypatch.setattr(routes, "is_query_in_scope", lambda _q: True)
    monkeypatch.setattr(routes, "initialize_rag_system", lambda: (None, engine))
    monkeypatch.setattr(routes, "_build_assistant_forecast_context", lambda _s, _h: dict(FORECAST_CONTEXT))
    return upstream


def _model_attempts_per_answer() -> int:
    return len(rag_engine_module._get_model_candidates(None))


def test_global_cap_switches_to_grounded_fallback_without_calling_llm(mocked_rag):
    reset_chat_limits(ChatLimitSettings(llm_daily_cap=1))
    client = _client()

    first = client.post(CHAT_URL, json=CHAT_BODY).json()
    assert first["reply"] == LLM_REPLY
    assert first["llm_unavailable"] is False
    assert mocked_rag["calls"] == 1

    second = client.post(CHAT_URL, json=CHAT_BODY)
    assert second.status_code == 200
    data = second.json()
    assert mocked_rag["calls"] == 1  # OpenRouter not called once the budget is spent
    assert data["llm_unavailable"] is True
    assert data["reply"].startswith(LLM_UNAVAILABLE_NOTE)
    assert "97.5 MU" in data["reply"]  # grounded numbers still served
    assert data["is_out_of_scope"] is False


def test_global_cap_is_shared_across_clients(mocked_rag):
    reset_chat_limits(ChatLimitSettings(llm_daily_cap=1))
    assert _client(CLIENT_A).post(CHAT_URL, json=CHAT_BODY).json()["llm_unavailable"] is False
    assert _client(CLIENT_B).post(CHAT_URL, json=CHAT_BODY).json()["llm_unavailable"] is True
    assert mocked_rag["calls"] == 1


def test_zero_cap_never_calls_llm(mocked_rag):
    reset_chat_limits(ChatLimitSettings(llm_daily_cap=0))
    data = _client().post(CHAT_URL, json=CHAT_BODY).json()
    assert data["llm_unavailable"] is True
    assert mocked_rag["calls"] == 0


def test_failing_chain_consumes_one_slot_per_upstream_attempt(mocked_rag):
    attempts = _model_attempts_per_answer()
    assert attempts > 1  # the fallback chain is what this test is about
    reset_chat_limits(ChatLimitSettings(llm_daily_cap=attempts * 10))
    mocked_rag["status"] = HTTP_SERVICE_UNAVAILABLE

    data = _client().post(CHAT_URL, json=CHAT_BODY).json()

    assert mocked_rag["calls"] == attempts
    assert rate_limit._get_state().budget.used == attempts
    assert data["llm_unavailable"] is False  # budget left; every model just failed
    assert "97.5 MU" in data["reply"]


def test_cap_stops_failing_chain_mid_way_then_falls_back(mocked_rag):
    cap = 2
    reset_chat_limits(ChatLimitSettings(llm_daily_cap=cap))
    mocked_rag["status"] = HTTP_SERVICE_UNAVAILABLE
    client = _client()

    first = client.post(CHAT_URL, json=CHAT_BODY).json()
    assert mocked_rag["calls"] == cap  # never more upstream requests than the cap
    assert first["llm_unavailable"] is True
    assert first["reply"].startswith(LLM_UNAVAILABLE_NOTE)
    assert "97.5 MU" in first["reply"]

    second = client.post(CHAT_URL, json=CHAT_BODY).json()
    assert mocked_rag["calls"] == cap
    assert second["llm_unavailable"] is True


def test_budget_not_spent_without_api_key(mocked_rag, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    reset_chat_limits(ChatLimitSettings(llm_daily_cap=1))
    client = _client()
    for _ in range(3):
        data = client.post(CHAT_URL, json=CHAT_BODY).json()
        assert data["llm_unavailable"] is False
    assert rate_limit._get_state().budget.used == 0
    assert mocked_rag["calls"] == 0


def test_engine_gate_denial_skips_llm(upstream):
    engine = RAGEngine(VectorStore(dimension=EMBEDDING_DIM, index_path=None))
    reply, _, _ = engine.query(
        user_query="What is the peak demand?",
        current_state="Kerala",
        forecast_context=dict(FORECAST_CONTEXT),
        llm_gate=lambda: False,
    )
    assert upstream["calls"] == 0
    assert "97.5 MU" in reply


def test_call_openrouter_llm_without_gate_is_unchanged(upstream):
    upstream["status"] = HTTP_SERVICE_UNAVAILABLE
    with pytest.raises(ValueError):
        rag_engine_module.call_openrouter_llm([{"role": "user", "content": "hi"}])
    assert upstream["calls"] == _model_attempts_per_answer()


def test_call_openrouter_llm_raises_budget_error_when_gate_refuses(upstream):
    with pytest.raises(rag_engine_module.LlmBudgetExhaustedError):
        rag_engine_module.call_openrouter_llm([{"role": "user", "content": "hi"}], request_gate=lambda: False)
    assert upstream["calls"] == 0


# ---------------------------------------------------------------------------
# Environment parsing
# ---------------------------------------------------------------------------
def test_settings_defaults_when_env_unset():
    settings = load_chat_limit_settings()
    assert settings == ChatLimitSettings(
        per_minute=DEFAULT_CHAT_RATE_PER_MIN,
        per_day=DEFAULT_CHAT_RATE_PER_DAY,
        llm_daily_cap=DEFAULT_LLM_DAILY_CAP,
        trusted_proxy_hops=DEFAULT_TRUSTED_PROXY_HOPS,
    )


def test_settings_read_valid_env(monkeypatch):
    monkeypatch.setenv(CHAT_RATE_PER_MIN_ENV, "5")
    monkeypatch.setenv(CHAT_RATE_PER_DAY_ENV, " 50 ")
    monkeypatch.setenv(LLM_DAILY_CAP_ENV, "0")
    monkeypatch.setenv(TRUSTED_PROXY_HOPS_ENV, "2")
    assert load_chat_limit_settings() == ChatLimitSettings(5, 50, 0, 2)


@pytest.mark.parametrize("env_name, bad_value", [
    (CHAT_RATE_PER_MIN_ENV, "ten"),
    (CHAT_RATE_PER_MIN_ENV, "0"),
    (CHAT_RATE_PER_DAY_ENV, "-5"),
    (CHAT_RATE_PER_DAY_ENV, "1.5"),
    (LLM_DAILY_CAP_ENV, "-1"),
    (LLM_DAILY_CAP_ENV, "99999999999"),
    (TRUSTED_PROXY_HOPS_ENV, "yes"),
    (TRUSTED_PROXY_HOPS_ENV, "100"),
])
def test_settings_bad_env_falls_back_with_warning(monkeypatch, caplog, env_name, bad_value):
    monkeypatch.setenv(env_name, bad_value)
    with caplog.at_level(logging.WARNING, logger=rate_limit.__name__):
        settings = load_chat_limit_settings()
    assert settings == ChatLimitSettings()
    assert any(env_name in record.getMessage() for record in caplog.records)


def test_env_settings_apply_to_endpoint(monkeypatch, out_of_scope_chat):
    monkeypatch.setenv(CHAT_RATE_PER_MIN_ENV, "1")
    reset_chat_limits()  # rebuilt lazily from the environment on the next request
    client = _client()
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 200
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 429


# ---------------------------------------------------------------------------
# Request size
# ---------------------------------------------------------------------------
def test_oversize_message_rejected():
    res = _client().post(CHAT_URL, json={"message": "a" * (CHAT_MESSAGE_MAX_CHARS + 1)})
    assert res.status_code == 422


def test_schema_invalid_requests_count_against_client_limit(out_of_scope_chat):
    """Intentional: the limiter runs before body validation, so 422 floods are throttled too."""
    reset_chat_limits(ChatLimitSettings(per_minute=1))
    client = _client()
    assert client.post(CHAT_URL, json={"message": "a" * (CHAT_MESSAGE_MAX_CHARS + 1)}).status_code == 422
    assert client.post(CHAT_URL, json=OUT_OF_SCOPE_BODY).status_code == 429
