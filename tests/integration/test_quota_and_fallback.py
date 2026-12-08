"""Reserve/settle quota, token bucket and LLM fallback with circuit breaker."""

from __future__ import annotations

from uuid import uuid4

import httpx
import pytest
from app.api.deps import get_quota_service, get_rag_service
from app.core.config import get_settings
from app.core.errors import QuotaExceededError, RateLimitedError
from app.core.llm import CircuitBreaker, ResilientLLM
from app.core.rate_limiter import DailyQuota, RateLimiter
from app.main import create_app
from redis.asyncio import Redis, from_url

from tests.integration.test_ask_flow import (
    FakeLimiter,
    FakeReranker,
    RecordingGenerator,
    _seed,
    _service,
)

pytestmark = pytest.mark.integration


@pytest.fixture
async def redis_client() -> Redis:
    client = from_url(get_settings().redis_url, decode_responses=True)
    try:
        await client.ping()
    except Exception:
        pytest.skip("Redis is not available (docker compose up redis)")
    await client.flushdb()
    try:
        yield client
    finally:
        await client.flushdb()
        await client.aclose()


async def test_daily_quota_reserve_and_settle(redis_client: Redis) -> None:
    quota = DailyQuota(redis_client, daily_limit=100)
    tenant_id = uuid4()

    first = await quota.reserve(tenant_id, 60)
    assert first.tokens_used == 60
    assert first.remaining_tokens == 40

    with pytest.raises(QuotaExceededError):
        await quota.reserve(tenant_id, 50)

    settled = await quota.settle(tenant_id, reserved=60, actual=10)
    assert settled.tokens_used == 10
    assert settled.remaining_tokens == 90

    allowed = await quota.reserve(tenant_id, 80)
    assert allowed.tokens_used == 90


async def test_token_bucket_rejects_burst(redis_client: Redis) -> None:
    limiter = RateLimiter(redis_client, capacity=2, refill_per_second=0.001)
    tenant_id, user_id = uuid4(), uuid4()
    await limiter.consume(tenant_id=tenant_id, user_id=user_id)
    await limiter.consume(tenant_id=tenant_id, user_id=user_id)
    with pytest.raises(RateLimitedError):
        await limiter.consume(tenant_id=tenant_id, user_id=user_id)


class FlakyTransport:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def stream(
        self,
        *,
        model: str,
        prompt: str,
        system: str,
        temperature: float,
        response_mime_type: str | None = None,
    ):
        async def _gen():
            self.calls.append(model)
            if model == "primary":
                raise RuntimeError("503 service unavailable")
            yield "fallback answer"

        return _gen()


async def test_primary_503_falls_back_and_opens_breaker(caplog) -> None:
    transport = FlakyTransport()
    breaker = CircuitBreaker(threshold=2, reset_seconds=60)
    llm = ResilientLLM(
        transport,  # type: ignore[arg-type]
        models=["primary", "fallback"],
        max_retries=2,
        base_delay=0.0,
        breaker=breaker,
    )
    first = "".join([chunk async for chunk in llm.stream(prompt="q", system="s")])
    assert first == "fallback answer"
    assert transport.calls == ["primary", "primary", "fallback"]

    transport.calls.clear()
    second = "".join([chunk async for chunk in llm.stream(prompt="q", system="s")])
    assert second == "fallback answer"
    # Breaker is open: the primary model is not called again.
    assert transport.calls == ["fallback"]
    assert any("llm_call_failed" in record.message for record in caplog.records)


async def test_quota_exceeded_blocks_llm(
    owner_engine,
    app_engine,
    redis_client: Redis,
    auth_headers,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Политика возврата: деньги приходят за 14 дней.",
    )
    generator = RecordingGenerator("не должен вызываться")
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.9), generator=generator)
    quota = DailyQuota(redis_client, daily_limit=10)
    await quota.reserve(tenant_id, 10)

    application = create_app()
    application.state.rag_service = service
    application.state.quota = quota
    application.state.rate_limiter = FakeLimiter()
    application.dependency_overrides[get_rag_service] = lambda: service
    application.dependency_overrides[get_quota_service] = lambda: quota

    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/ask",
            headers=auth_headers(tenant_id=tenant_id),
            json={"question": "возврат", "use_cache": False},
        )
    application.dependency_overrides.clear()

    assert response.status_code == 429
    assert response.json()["error"]["code"] == "QUOTA_EXCEEDED"
    assert generator.calls == 0
