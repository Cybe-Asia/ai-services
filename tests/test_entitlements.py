"""ADR 0029 Decision 9: `ai_assistant` gates every assistant call, per tenant."""

import asyncio
import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import auth_context, entitlements, main, student_context
from app.config import Settings

pytestmark = pytest.mark.entitlements

REGISTRY = {"tenant_registry_url": "http://127.0.0.1:9", "tenant_registry_read_token": "t"}


def registry(**answers):
    """Settings with a registry whose answers are already cached; its origin answers nothing."""
    now = time.monotonic()
    for tenant, modules in answers.items():
        entitlements._cache[tenant.replace("_", "-")] = (now, modules)
    return Settings(_env_file=None, **REGISTRY)


def gate(settings, tenant):
    return asyncio.run(entitlements.require_module(settings, tenant))


def test_a_tenant_without_ai_assistant_is_refused_and_another_is_not():
    settings = registry(
        TENANT_001=[], TENANT_002=["learning", "live_class"], TENANT_003=["ai_assistant"]
    )
    with pytest.raises(entitlements.ModuleDisabled) as refused:
        gate(settings, "TENANT-002")
    assert refused.value.status_code == 403 and refused.value.module == "ai_assistant"
    # TENANT-002 off changes nothing for TENANT-001 (empty list = every module) or TENANT-003.
    gate(settings, "TENANT-001")
    gate(settings, "TENANT-003")


def test_a_suspended_or_unknown_tenant_is_refused():
    settings = registry(TENANT_OFF=None)
    with pytest.raises(entitlements.ModuleDisabled):
        gate(settings, "TENANT-OFF")
    with pytest.raises(entitlements.ModuleDisabled):
        gate(settings, "tenant-one")  # not a registry id: never asked


def test_an_unreachable_registry_fails_closed_and_is_not_cached():
    settings = Settings(_env_file=None, **REGISTRY)
    with pytest.raises(HTTPException) as failed:
        gate(settings, "TENANT-001")
    assert failed.value.status_code == 503
    assert "TENANT-001" not in entitlements._cache


def test_without_a_registry_only_tenant_001_is_served():
    settings = Settings(_env_file=None)
    gate(settings, "TENANT-001")
    with pytest.raises(HTTPException) as failed:
        gate(settings, "TENANT-002")
    assert failed.value.status_code == 503


@pytest.mark.parametrize(
    "values",
    [
        {"tenant_registry_url": "http://sis-service"},
        {"tenant_registry_read_token": "t"},
        {"tenant_registry_url": "http://sis-service", "tenant_registry_read_token": " "},
        {"tenant_registry_url": "sis-service", "tenant_registry_read_token": "t"},
    ],
)
def test_the_registry_settings_go_together(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_the_student_tenant_comes_from_learning_context(monkeypatch):
    async def context(settings, authorization, path):
        return {
            "role": "student",
            "actor": {"id": "student-one", "role": "student"},
            "school_id": "SCH-BRAEMAR",
            "tenant_id": tenant,
            "classes": [{"id": "class-one", "students": [{"id": "student-one"}]}],
        }

    monkeypatch.setattr(student_context, "learning_data", context)
    settings = registry(TENANT_001=[], TENANT_002=["learning"])
    tenant = "TENANT-002"
    with pytest.raises(entitlements.ModuleDisabled):
        asyncio.run(student_context.resolve_student_context(settings, "Bearer s"))
    tenant = "TENANT-001"
    asyncio.run(student_context.resolve_student_context(settings, "Bearer s"))


def test_the_admin_tenants_come_from_the_session(monkeypatch):
    roles = {"email": "owner@example.test", "isOwner": True}

    async def get_roles(url, authorization):
        return {"data": roles}

    monkeypatch.setattr(auth_context, "_get_roles", get_roles)
    settings = registry(TENANT_001=["ai_assistant"], TENANT_002=["learning"])
    # Today's Admission names no tenant: TENANT-001's session.
    asyncio.run(auth_context.resolve_admin_context(settings, "Bearer staff"))
    roles["tenantIds"] = ["TENANT-002"]
    with pytest.raises(entitlements.ModuleDisabled):
        asyncio.run(auth_context.resolve_admin_context(settings, "Bearer staff"))


def test_teacher_routes_answer_the_module_disabled_contract(monkeypatch):
    async def context(settings, authorization, path, subject, school=None):
        assert path == "/api/v1/learning/context"
        return {"role": "teacher", "tenant_id": "TENANT-002"}

    monkeypatch.setattr(entitlements, "learning_data", context)
    settings = registry(TENANT_002=["learning"])
    main.app.dependency_overrides[main.get_settings] = lambda: settings
    try:
        response = TestClient(main.app).post(
            "/api/ai/v1/teacher/chapter-summary",
            json={"course": "c", "chapter": "ch", "class_id": "all"},
            headers={"Authorization": "Bearer teacher"},
        )
    finally:
        main.app.dependency_overrides.clear()
    if response.status_code == 422:
        pytest.fail(f"payload no longer valid: {response.text}")
    assert response.status_code == 403
    assert response.json() == {"error": {"code": "module_disabled", "module": "ai_assistant"}}


def test_learnings_internal_call_is_checked_when_it_names_a_tenant(monkeypatch):
    async def review(settings, payload):
        return {"questions": []}

    monkeypatch.setattr(main, "review_internal", review)
    settings = registry(TENANT_001=[], TENANT_002=["learning"])
    settings = settings.model_copy(update={"essay_internal_token": "learning-token"})
    main.app.dependency_overrides[main.get_settings] = lambda: settings
    body = {
        "questions": [
            {
                "question_id": "q",
                "prompt": "p",
                "rubric": "r",
                "points": 1,
                "criteria": [{"id": "c1", "description": "d", "points": 1}],
                "answer": "a",
            }
        ]
    }
    headers = {"Authorization": "Bearer learning-token"}
    client = TestClient(main.app)
    try:
        refused = client.post(
            "/api/ai/v1/internal/essay-review",
            json={**body, "tenant_id": "TENANT-002"},
            headers=headers,
        )
        allowed = client.post(
            "/api/ai/v1/internal/essay-review",
            json={**body, "tenant_id": "TENANT-001"},
            headers=headers,
        )
        unnamed = client.post("/api/ai/v1/internal/essay-review", json=body, headers=headers)
    finally:
        main.app.dependency_overrides.clear()
    assert refused.status_code == 403, refused.text
    assert refused.json()["error"]["code"] == "module_disabled"
    assert allowed.status_code == 200, allowed.text
    assert unnamed.status_code == 200, unnamed.text


def test_exam_checks_never_use_legacy_or_cached_assistant_grants():
    for settings in (Settings(_env_file=None), registry(TENANT_001=["ai_assistant"])):
        with pytest.raises(HTTPException) as failed:
            asyncio.run(entitlements.require_module(settings, "TENANT-001", fresh=True))
        assert failed.value.status_code == 503


@pytest.mark.parametrize("modules", [[None], [""], ["  "], False, {}, None, ["ai_assistant", 3]])
def test_exam_malformed_module_list_never_grants_all(monkeypatch, modules):
    import httpx

    async def get(*args, **kwargs):
        return httpx.Response(200, json={"status": "active", "entitlements": modules})

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    settings = Settings(_env_file=None, **REGISTRY)
    with pytest.raises(HTTPException) as failed:
        asyncio.run(entitlements.require_module(settings, "TENANT-001", fresh=True))
    assert failed.value.status_code == 503
    assert not entitlements._cache
