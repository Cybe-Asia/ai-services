"""Fresh managed authorization for device-side counts. No media endpoint or model proxy."""

import asyncio
import json
import secrets
import time
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app import entitlements
from app.config import Settings, get_settings

MAX_BYTES = 4096
ROUTE_DEADLINE = 2.0


class RoutingUnavailable(Exception):
    """A fresh device policy is mandatory for every exam decision."""


def unique_object(pairs: list) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate key")
    return data


async def _read(port: int, token: str) -> bytes:
    path = "exam-face-presence/device-policy"
    url = f"http://127.0.0.1:{port}/api/ai/v1/digital-schools/features/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "x-ai-data-tier": "sovereign",
        "Accept-Encoding": "identity",
    }
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=httpx.Timeout(ROUTE_DEADLINE, connect=1)
    ) as client:
        async with client.stream("GET", url, headers=headers) as response:
            if (
                response.status_code != 200
                or response.headers.get("content-type", "").split(";")[0] != "application/json"
                or response.headers.get("content-encoding", "identity") != "identity"
                or int(response.headers.get("content-length", "0")) > MAX_BYTES
            ):
                raise RoutingUnavailable
            data = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=MAX_BYTES):
                if len(data) + len(chunk) > MAX_BYTES:
                    raise RoutingUnavailable
                data.extend(chunk)
            return bytes(data)


router = APIRouter()
Alias = Literal["blazeface-short-range", "mlkit-face", "apple-vision"]


class DevicePolicy(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    product_id: Literal["digital-schools"]
    feature_id: Literal["exam-face-presence"]
    scope: Literal["device-camera", "synthetic-images"]
    valid_until: int
    version: int = Field(gt=0)
    models: list[Alias] = Field(min_length=1, max_length=3)


async def policy(settings: Settings) -> DevicePolicy:
    port = settings.ai_platform_routing_port
    credential = settings.ai_platform_routing_token
    if not port or not credential:
        raise RoutingUnavailable
    try:
        raw = await asyncio.wait_for(
            _read(port, credential.get_secret_value()),
            timeout=ROUTE_DEADLINE,
        )
        current = DevicePolicy.model_validate(
            json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
        )
    except (httpx.HTTPError, ValueError, RecursionError, asyncio.TimeoutError):
        raise RoutingUnavailable from None
    if len(set(current.models)) != len(current.models) or current.valid_until <= time.time():
        raise RoutingUnavailable
    return current


@router.get("/api/ai/v1/internal/exam-device-policy", include_in_schema=False)
async def exam_policy(request: Request, settings: Annotated[Settings, Depends(get_settings)]):
    token = settings.exam_policy_internal_token
    if not token:
        raise HTTPException(404)
    authorization = request.headers.getlist("authorization")
    if len(authorization) != 1 or not secrets.compare_digest(
        authorization[0].encode(), ("Bearer " + token.get_secret_value()).encode()
    ):
        raise HTTPException(401)
    tenants = request.headers.getlist("x-learning-tenant")
    if (
        request.url.query
        or "origin" in request.headers
        or len(tenants) != 1
        or not entitlements.TENANT_ID.fullmatch(tenants[0])
        or "transfer-encoding" in request.headers
        or request.headers.get("content-length", "0") != "0"
    ):
        raise HTTPException(400)
    await entitlements.require_module(settings, tenants[0], fresh=True)
    try:
        current = await policy(settings)
    except RoutingUnavailable:
        return JSONResponse({}, status_code=503, headers={"Cache-Control": "no-store"})
    # No synthetic chain ever becomes a credential usable by an exam client.
    if (
        not settings.exam_device_execution
        or current.scope != "device-camera"
        or settings.ai_platform_routing_mode != "exam-device-release"
    ):
        raise HTTPException(403)
    return JSONResponse(
        {"version": current.version, "models": current.models},
        headers={"Cache-Control": "no-store"},
    )
