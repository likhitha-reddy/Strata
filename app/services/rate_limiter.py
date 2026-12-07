import hashlib
import uuid
from dataclasses import dataclass

from fastapi import HTTPException
from redis.asyncio import Redis
from redis.exceptions import NoScriptError, RedisError

from app.config import TenantRateLimits
from app.core.logging_config import get_logger

logger = get_logger(__name__)

_BUCKET_SCRIPT = """
local key = KEYS[1]
local rpm = tonumber(ARGV[1])
local tpm = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local reservation = 'reservation:' .. ARGV[4]
local operation = ARGV[5]
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
local stored = redis.call('HMGET', key, 'requests', 'tokens', 'updated')
local updated = tonumber(stored[3]) or now
now = math.max(now, updated)
local elapsed = now - updated
local requests = math.min(rpm, (tonumber(stored[1]) or rpm) + elapsed * rpm / 60)
local tokens = math.min(tpm, (tonumber(stored[2]) or tpm) + elapsed * tpm / 60)
local allowed = 1
local retry_after = 0

if operation == 'settle' then
    local reserved = redis.call('HGET', key, reservation)
    if reserved then
        tokens = math.min(tpm, tokens + tonumber(reserved) - cost)
        redis.call('HDEL', key, reservation)
    end
elseif operation == 'extend' then
    local reserved = redis.call('HGET', key, reservation)
    if not reserved then
        return {-1, math.floor(math.max(0, requests)), math.floor(math.max(0, tokens)), 0}
    elseif tokens >= cost and tonumber(reserved) + cost <= tpm then
        tokens = tokens - cost
        redis.call('HSET', key, reservation, tonumber(reserved) + cost)
    else
        allowed = 0
        retry_after = math.max(0, (cost - tokens) * 60 / tpm)
    end
elseif requests >= 1 and tokens >= cost then
    requests = requests - 1
    tokens = tokens - cost
    redis.call('HSET', key, reservation, cost)
else
    allowed = 0
    retry_after = math.max(0, (1 - requests) * 60 / rpm, (cost - tokens) * 60 / tpm)
end

redis.call('HSET', key, 'requests', requests, 'tokens', tokens, 'updated', now)
-- Retain outstanding reservations for long-running calls, and debt until fully refilled.
local ttl = math.ceil(math.max(3600, (rpm - requests) * 60 / rpm + 60,
                              (tpm - tokens) * 60 / tpm + 60))
redis.call('EXPIRE', key, ttl)
return {allowed, math.floor(math.max(0, requests)), math.floor(math.max(0, tokens)),
        math.ceil(retry_after)}
"""
_BUCKET_SHA = hashlib.sha1(_BUCKET_SCRIPT.encode("utf-8"), usedforsecurity=False).hexdigest()


@dataclass(frozen=True)
class RateLimitReservation:
    tenant: str
    id: str
    reserved_tokens: int
    limits: TenantRateLimits
    remaining_requests: int
    remaining_tokens: int

    def headers(self) -> dict[str, str]:
        return {
            "X-RateLimit-Limit": str(self.limits.requests_per_minute),
            "X-RateLimit-Remaining": str(self.remaining_requests),
            "X-RateLimit-Limit-Tokens": str(self.limits.tokens_per_minute),
            "X-RateLimit-Remaining-Tokens": str(self.remaining_tokens),
        }


class RateLimiter:
    """Atomically reserve RPM and TPM together using Redis's clock and EVALSHA."""

    def __init__(
        self, redis: Redis, requests_per_minute: int, tokens_per_minute: int = 60000
    ) -> None:
        self._redis = redis
        self._limits = TenantRateLimits(
            requests_per_minute=requests_per_minute, tokens_per_minute=tokens_per_minute
        )

    async def _run(
        self, tenant: str, limits: TenantRateLimits, cost: int, reservation: str, operation: str
    ) -> list[int]:
        tenant_hash = hashlib.sha256(tenant.encode("utf-8")).hexdigest()
        args = (
            _BUCKET_SHA, 1, f"ratelimit:bucket:{{{tenant_hash}}}",
            limits.requests_per_minute, limits.tokens_per_minute, cost, reservation, operation,
        )
        try:
            try:
                return await self._redis.evalsha(*args)
            except NoScriptError:
                await self._redis.script_load(_BUCKET_SCRIPT)
                return await self._redis.evalsha(*args)
        except RedisError as exc:
            logger.error("rate_limiter_unavailable", error_type=type(exc).__name__)
            raise HTTPException(
                status_code=503, detail="Rate limiter unavailable", headers={"Retry-After": "1"}
            ) from exc

    async def check(
        self, tenant: str, token_cost: int = 0, limits: TenantRateLimits | None = None
    ) -> RateLimitReservation:
        if (
            not tenant or isinstance(token_cost, bool) or not isinstance(token_cost, int)
            or not 0 <= token_cost <= 2**53 - 1
        ):
            raise ValueError("A tenant and non-negative integer token cost are required")
        policy = limits or self._limits
        reservation_id = uuid.uuid4().hex
        allowed, requests, tokens, retry_after = await self._run(
            tenant, policy, token_cost, reservation_id, "reserve"
        )
        reservation = RateLimitReservation(
            tenant, reservation_id, token_cost, policy, requests, tokens
        )
        if not allowed:
            headers = reservation.headers()
            headers["Retry-After"] = str(max(1, retry_after))
            oversized = token_cost > policy.tokens_per_minute
            logger.warning("rate_limit_exceeded", tenant=tenant, oversized=oversized)
            raise HTTPException(
                status_code=429,
                detail=(
                    "Request token budget exceeds tenant capacity; reduce input or max tokens"
                    if oversized else "Tenant RPM or TPM budget exhausted"
                ),
                headers=headers,
            )
        return reservation

    async def settle(
        self, reservation: RateLimitReservation, tokens_used: int | None
    ) -> dict[str, str]:
        cost = reservation.reserved_tokens if tokens_used is None else tokens_used
        if isinstance(cost, bool) or not isinstance(cost, int) or not 0 <= cost <= 2**53 - 1:
            raise ValueError("Token usage must be a non-negative integer or unknown")
        _, requests, tokens, _ = await self._run(
            reservation.tenant, reservation.limits, cost, reservation.id, "settle"
        )
        return RateLimitReservation(
            reservation.tenant, reservation.id, cost, reservation.limits, requests, tokens
        ).headers()

    async def extend(
        self, reservation: RateLimitReservation, additional_tokens: int
    ) -> RateLimitReservation:
        if not 0 <= additional_tokens <= 2**53 - 1:
            raise ValueError("Additional tokens must be non-negative and exactly representable")
        allowed, requests, tokens, retry_after = await self._run(
            reservation.tenant, reservation.limits, additional_tokens, reservation.id, "extend"
        )
        if allowed == -1:
            logger.error("rate_limit_reservation_expired")
            raise HTTPException(status_code=503, detail="Rate limit reservation expired")
        updated = RateLimitReservation(
            reservation.tenant, reservation.id, reservation.reserved_tokens + additional_tokens,
            reservation.limits, requests, tokens,
        )
        if not allowed:
            headers = updated.headers()
            headers["Retry-After"] = str(max(1, retry_after))
            logger.warning("rag_token_budget_exhausted", tenant=reservation.tenant)
            raise HTTPException(status_code=429, detail="RAG context exceeds token budget", headers=headers)
        return updated
