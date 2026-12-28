"""ADR 0029 Decision 9: the tenant's plan must include `ai_assistant` for any assistant call.

The SIS tenant registry (sis-services `docs/TENANT_REGISTRY.md`) keeps the tenant's `entitlements`;
an empty or missing list is every module. Answers are cached for at most 60 s (Decision 10). A
suspended, archived or unknown tenant is entitled to nothing. The tenant always comes from the
caller's authenticated context (Learning `/context`, the Student context, the Admin session),
never from the request body; only Learning's internal essay call names it, behind its token.
"""

import re
import time
from typing import Optional

import httpx
from fastapi import HTTPException

from app.config import Settings
from app.learning_client import learning_data

MODULE = "ai_assistant"
TTL_SECONDS = 60.0
# The tenant that predates ADR 0029; without a registry only it may be served.
LEGACY_TENANT = "TENANT-001"
TENANT_ID = re.compile(r"[A-Z0-9-]{3,64}\Z")

# tenant -> (fetched at, entitlements or None when not served)
_cache: dict[str, tuple[float, Optional[list[str]]]] = {}


class ModuleDisabled(HTTPException):
    """403 `{"error":{"code":"module_disabled","module":...}}`, the body every service answers."""

    def __init__(self, module: str = MODULE, *, fresh: bool = False) -> None:
        super().__init__(403, {"code": "module_disabled", "module": module})
        self.module = module


async def _lookup(settings: Settings, tenant: str, *, fresh: bool = False) -> Optional[list[str]]:
    cached = _cache.get(tenant)
    if not fresh and cached and time.monotonic() - cached[0] < TTL_SECONDS:
        return cached[1]
    if TENANT_ID.fullmatch(tenant) is None:
        answer = None
    else:
        try:
            async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as client:
                response = await client.get(
                    f"{settings.tenant_registry_url}/api/v1/sis-service/internal/tenants/{tenant}",
                    headers={"X-Internal-Token": settings.tenant_registry_read_token or ""},
                )
            if response.status_code == 404:
                answer = None
            elif response.status_code != 200:
                raise ValueError(response.status_code)
            else:
                body = response.json()
                if fresh:
                    modules = body.get("entitlements", [])
                    if not isinstance(modules, list) or any(
                        not isinstance(m, str) or not m.strip() for m in modules
                    ):
                        raise ValueError("Malformed module list")
                answer = (
                    [m for m in body.get("entitlements") or [] if isinstance(m, str)]
                    if body.get("status") in {"trial", "active"}
                    else None
                )
        except Exception as exc:
            # Fail closed, not cached, like the other services.
            raise HTTPException(503, "Tenant registry unavailable") from exc
    if fresh:
        return answer
    if len(_cache) > 1000:
        now = time.monotonic()
        for key in [k for k, (at, _) in _cache.items() if now - at >= TTL_SECONDS]:
            del _cache[key]
    _cache[tenant] = (time.monotonic(), answer)
    return answer


async def require_module(
    settings: Settings, tenant: str, module: str = MODULE, *, fresh: bool = False
) -> None:
    """Raises `ModuleDisabled` unless `tenant`'s plan includes `module`."""
    if not settings.tenant_registry_url:
        if not fresh and tenant == LEGACY_TENANT:
            return
        raise HTTPException(503, "Tenant registry unavailable")
    entitlements = (
        await _lookup(settings, tenant, fresh=True) if fresh else await _lookup(settings, tenant)
    )
    if entitlements is None or (entitlements and module not in entitlements):
        raise ModuleDisabled(module)


async def require_for_learning_caller(
    settings: Settings, authorization: Optional[str], school: Optional[str] = None
) -> None:
    """Teacher routes: the tenant of the caller's Learning context, as Learning resolves it."""
    data = await learning_data(
        settings, authorization, "/api/v1/learning/context", subject="Teacher", school=school
    )
    tenant = data.get("tenant_id")
    if not isinstance(tenant, str) or not tenant:
        raise HTTPException(503, "Teacher context unavailable")
    await require_module(settings, tenant)
