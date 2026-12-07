from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class TenantRequest:
    tenant_id: str
    tokens_used: int | None = 0


tenant_request: ContextVar[TenantRequest | None] = ContextVar("strata_tenant", default=None)
