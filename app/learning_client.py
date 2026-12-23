"""Bounded reads through Learning's current Auth/SIS authorization boundary."""

import json
import ssl
from functools import lru_cache
from typing import Optional

import httpx
from fastapi import HTTPException

from app.config import Settings


@lru_cache(maxsize=1)
def _tls() -> ssl.SSLContext:
    """One verify context per process (httpx's own rules, SSL_CERT_FILE included). Building it
    loads the CA bundle and took ~0.7 s per read under the pod's 100m CPU limit."""
    return httpx.create_ssl_context()


async def learning_data(
    settings: Settings,
    authorization: Optional[str],
    path: str,
    params: Optional[dict[str, str]] = None,
    subject: str = "Student",
    base: Optional[str] = None,
    *,
    max_bytes: int = 1048576,
    school: Optional[str] = None,
) -> dict:
    """One bounded JSON read from Learning (or `base`, an owner with the same origin rules) as
    the caller; `subject` names the role in errors."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, f"{subject} session required")
    token = authorization[7:]
    if not token.strip() or len(token) > 16384 or any(c.isspace() for c in token):
        raise HTTPException(401, f"{subject} session required")
    try:
        async with httpx.AsyncClient(
            timeout=settings.request_timeout_seconds, follow_redirects=False, verify=_tls()
        ) as client:
            async with client.stream(
                "GET",
                (base or settings.learning_service_url).rstrip("/") + path,
                headers={
                    "Authorization": authorization,
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                    **({"X-Learning-School": school} if school and not base else {}),
                },
                params=params,
            ) as response:
                if response.status_code in {401, 403, 404}:
                    raise HTTPException(response.status_code, f"{subject} source access denied")
                if response.status_code != 200:
                    raise HTTPException(503, f"{subject} source unavailable")
                if (
                    response.headers.get("content-encoding", "identity").strip().casefold()
                    != "identity"
                ):
                    raise HTTPException(503, f"{subject} source unavailable")
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=16384):
                    if len(body) + len(chunk) > max_bytes:
                        raise HTTPException(503, f"{subject} source unavailable")
                    body.extend(chunk)
                payload = json.loads(body)
                if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
                    raise HTTPException(503, f"{subject} source unavailable")
                return payload["data"]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"{subject} source unavailable") from exc
