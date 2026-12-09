import asyncio
import json
from datetime import datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app import service_tools, thread_store
from app.auth_context import AdminContext
from app.config import Settings, get_settings
from app.main import app
from app.schemas import ActorRole, ChatRequest

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_thread_history():
    thread_store._MEMORY_THREADS.clear()
    thread_store._MEMORY_OWNER_INDEX.clear()
    yield
    thread_store._MEMORY_THREADS.clear()
    thread_store._MEMORY_OWNER_INDEX.clear()


async def fake_admin_context(settings, authorization):
    assert authorization == "Bearer test-token"
    return AdminContext(owner_id="owner-1", actor_role=ActorRole.admin)


def parse_sse_events(payload: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in payload.strip().split("\n\n"):
        event = "message"
        data = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ").strip()
            if line.startswith("data: "):
                data = line.removeprefix("data: ").strip()
        events.append((event, json.loads(data)))
    return events


def test_health() -> None:
    response = client.get("/api/v1/ai-service/health")
    assert response.status_code == 200
    assert response.json()["service"] == "ai-service"


def test_metadata_reports_generation_limit() -> None:
    response = client.get("/api/v1/ai-service/metadata")
    assert response.status_code == 200
    body = response.json()
    assert body["maxTokens"] == 256
    assert body["paymentServiceUrl"] == "http://payment-service"


def test_public_marketing_prompt_is_allowed() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "buatkan marketing ppdb", "actorRole": "public", "locale": "id"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "PPDB" in body["answer"]


def test_public_grade_prompt_is_refused() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "siapa best student by nilai?", "actorRole": "public"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "refused"


def test_public_current_date_prompt_uses_jakarta_clock(monkeypatch) -> None:
    monkeypatch.setattr(
        main_module,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 22, 0, tzinfo=main_module.SCHOOL_TIME_ZONE),
    )

    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "what day is today?", "actorRole": "public", "locale": "en"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Today is Thursday, June 18, 2026 in Asia/Jakarta."
    assert body["toolCalls"] == [{"name": "system.current_date", "status": "ok"}]


def test_public_current_date_stream_uses_jakarta_clock(monkeypatch) -> None:
    monkeypatch.setattr(
        main_module,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 22, 0, tzinfo=main_module.SCHOOL_TIME_ZONE),
    )

    with client.stream(
        "POST",
        "/api/ai/v1/chat/stream",
        json={"message": "hari apa hari ini?", "actorRole": "public", "locale": "id"},
    ) as response:
        payload = response.read().decode()

    assert response.status_code == 200
    events = parse_sse_events(payload)
    done = [data for event, data in events if event == "done"][-1]
    assert done["answer"] == "Hari ini Kamis, 18 Juni 2026 di zona waktu Asia/Jakarta."
    assert done["toolCalls"] == [{"name": "system.current_date", "status": "ok"}]


def test_public_eoi_email_count_prompt_is_refused() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "ada berapa email yang terdaftar di EOI?", "actorRole": "public"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "refused"


def test_public_registration_count_prompt_is_refused() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "udah berapa orang yang daftar?", "actorRole": "public"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "refused"


def test_public_paraphrased_registration_count_prompt_is_refused() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "berapa calon keluarga masuk sejauh ini?", "actorRole": "public"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "refused"


def test_public_payment_prompt_is_refused() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "ada berapa pembayaran pending?", "actorRole": "public"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "refused"


def test_public_paraphrased_finance_prompt_is_refused() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={
            "message": "berapa transaksi yang masih perlu dicek finance?",
            "actorRole": "public",
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "refused"


def test_public_admission_price_prompt_is_refused() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "berapa harga untuk admissions?", "actorRole": "public"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "refused"


def test_admin_prompt_requires_bearer_token() -> None:
    response = client.post(
        "/api/ai/v1/chat",
        json={"message": "siapa best student by nilai?", "actorRole": "admin"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("role", ["teacher", "parent"])
def test_unverifiable_role_claim_is_refused(role: str) -> None:
    for path in ("/api/ai/v1/chat", "/api/ai/v1/chat/stream"):
        response = client.post(
            path,
            headers={"authorization": "Bearer anything"},
            json={"message": "siapa best student by nilai?", "actorRole": role},
        )
        assert response.status_code == 403


def test_owner_claim_takes_the_verified_admin_role(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)
    seen: list[ActorRole] = []

    async def record_role(payload, settings, authorization):
        seen.append(payload.actor_role)
        return None

    monkeypatch.setattr(main_module, "answer_from_school_tools", record_role)
    response = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={"message": "siapa best student by nilai?", "actorRole": "owner"},
    )
    assert response.status_code == 200
    assert seen == [ActorRole.admin]


def test_admin_prompt_with_bearer_returns_pending_tool(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)
    response = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={"message": "siapa best student by nilai?", "actorRole": "admin"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["toolCalls"][0]["status"] == "not_configured"


def test_admin_sensitive_prompt_without_tool_does_not_call_draft_llm(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    class ExplodingLlmClient:
        def __init__(self, settings):
            pass

        async def complete(self, *args, **kwargs):
            raise AssertionError("sensitive data fallback must not draft with LLM")

    monkeypatch.setattr(main_module, "LlmClient", ExplodingLlmClient)
    app.dependency_overrides[get_settings] = lambda: Settings(
        ai_provider_base_url="http://localhost:11434/v1"
    )
    try:
        response = client.post(
            "/api/ai/v1/chat",
            headers={"authorization": "Bearer test-token"},
            json={"message": "siapa best student by nilai?", "actorRole": "admin"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert "Tool yang aktif" in body["answer"]
    assert body["toolCalls"][0]["status"] == "not_configured"


def test_admin_chat_persists_server_side_thread_history(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if params == {"limit": "1", "offset": "0"}:
            return {"data": {"total": 1}}
        if params == {"limit": "5", "offset": "0"}:
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "IISS",
                            "leadStatus": "verified",
                        }
                    ],
                }
            }
        raise AssertionError(f"unexpected params: {params}")

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)

    first = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={"message": "ada berapa eoi sekarang?", "actorRole": "admin"},
    )
    assert first.status_code == 200
    conversation_id = first.json()["conversationId"]

    second = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={
            "message": "siapa itu?",
            "actorRole": "admin",
            "conversationId": conversation_id,
        },
    )
    assert second.status_code == 200
    body = second.json()
    assert body["conversationId"] == conversation_id
    assert "Arief Nugraha" in body["answer"]
    assert body["toolCalls"][0] == {"name": "admission.admin_leads_list", "status": "ok"}

    listed = client.get(
        "/api/ai/v1/threads",
        headers={"authorization": "Bearer test-token"},
    )
    assert listed.status_code == 200
    assert listed.json()["threads"][0]["id"] == conversation_id
    assert listed.json()["threads"][0]["messageCount"] == 4

    loaded = client.get(
        f"/api/ai/v1/threads/{conversation_id}",
        headers={"authorization": "Bearer test-token"},
    )
    assert loaded.status_code == 200
    assert [message["role"] for message in loaded.json()["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_admin_chat_uses_structured_context_when_messages_are_pruned(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
            assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
            if params["limit"] == "1":
                return {"data": {"total": 1}}
            assert params["limit"] == "5"
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                            "latestPaymentStatus": "pending_verification",
                        }
                    ],
                }
            }

        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
        assert params["limit"] == "5"
        return {"data": {"total": 0, "rows": []}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)

    first = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={"message": "ada berapa eoi hari ini?", "actorRole": "admin"},
    )
    assert first.status_code == 200
    conversation_id = first.json()["conversationId"]
    context = thread_store._MEMORY_THREADS[conversation_id]["context"]
    assert context["lastOkTool"] == "admission.admin_leads_count"
    assert context["lastDateRange"]["label"] == "hari ini"

    # Simulate an old/pruned thread where the rendered message history is gone
    # but the compact routing context is still retained on the thread.
    thread_store._MEMORY_THREADS[conversation_id]["messages"] = []

    second = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={
            "message": "convert ke pdf dong",
            "actorRole": "admin",
            "conversationId": conversation_id,
        },
    )

    assert second.status_code == 200
    body = second.json()
    assert "Laporan EOI + pembayaran sudah siap." in body["answer"]
    assert "hari ini" in body["answer"]
    assert body["toolCalls"][0] == {"name": "report.admissions_payments", "status": "ok"}


def test_admin_thread_audit_records_tool_access_without_pii(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "1", "offset": "0"}
        return {"data": {"total": 6}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)

    created = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={"message": "ada berapa eoi sekarang?", "actorRole": "admin"},
    )
    assert created.status_code == 200
    conversation_id = created.json()["conversationId"]

    response = client.get(
        f"/api/ai/v1/threads/{conversation_id}/audit",
        headers={"authorization": "Bearer test-token"},
    )

    assert response.status_code == 200
    events = response.json()["events"]
    assert events[0]["actorRole"] == "admin"
    assert events[0]["tool"] == "admission.admin_leads_count"
    assert events[0]["status"] == "ok"
    serialized = json.dumps(events)
    assert "ada berapa" not in serialized
    assert "arief" not in serialized.casefold()


def test_admin_contextual_detail_after_list_uses_stored_lead_query(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            if params == {"limit": "5", "offset": "0"}:
                return {
                    "data": {
                        "total": 1,
                        "rows": [
                            {
                                "leadId": "LEAD-1",
                                "parentName": "Arief Nugraha",
                                "email": "arief@example.test",
                                "school": "SCH-IISS",
                                "leadStatus": "verified",
                                "applicantCount": 1,
                            }
                        ],
                    }
                }
            assert params == {"limit": "5", "offset": "0", "search": "Arief Nugraha"}
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                            "applicantCount": 1,
                        }
                    ],
                }
            }

        assert url == "http://admission-service/api/leads/v1/admin/leads/LEAD-1"
        assert params == {}
        return {
            "data": {
                "detail": {
                    "lead": {
                        "parent_name": "Arief Nugraha",
                        "email": "arief@example.test",
                        "whatsapp": "+628123456789",
                        "target_school_preference": "SCH-IISS",
                        "status": "verified",
                    },
                    "applicationStatus": "submitted",
                    "applicantCount": 1,
                },
                "students": [{"fullName": "Aisha Nugraha", "ageAtApplication": 7}],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)

    first = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={"message": "siapa yang daftar eoi?", "actorRole": "admin"},
    )
    assert first.status_code == 200
    conversation_id = first.json()["conversationId"]
    assert (
        thread_store._MEMORY_THREADS[conversation_id]["context"]["lastLeadQuery"] == "Arief Nugraha"
    )

    second = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={
            "message": "detailnya",
            "actorRole": "admin",
            "conversationId": conversation_id,
        },
    )

    assert second.status_code == 200
    body = second.json()
    assert "Detail EOI lengkap untuk Arief Nugraha:" in body["answer"]
    assert "Aisha Nugraha" in body["answer"]
    assert body["toolCalls"][0] == {"name": "admission.admin_lead_detail", "status": "ok"}


def test_admin_chat_streams_tool_events_and_persists_thread(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "1", "offset": "0"}
        return {"data": {"total": 6}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)

    response = client.post(
        "/api/ai/v1/chat/stream",
        headers={"authorization": "Bearer test-token"},
        json={"message": "ada berapa eoi sekarang?", "actorRole": "admin"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse_events(response.text)
    event_names = [event for event, _data in events]
    assert event_names[:3] == ["thread", "status", "status"]
    assert ("tool_call", {"name": "admission.admin_leads_count", "status": "ok"}) in events
    assert any(event == "delta" and "6 EOI" in data["text"] for event, data in events)

    done = events[-1]
    assert done[0] == "done"
    conversation_id = done[1]["conversationId"]
    assert done[1]["toolCalls"] == [{"name": "admission.admin_leads_count", "status": "ok"}]

    loaded = client.get(
        f"/api/ai/v1/threads/{conversation_id}",
        headers={"authorization": "Bearer test-token"},
    )
    assert loaded.status_code == 200
    assert loaded.json()["thread"]["messageCount"] == 2


def test_admin_chat_streams_contextual_detail_followup(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if params == {"limit": "1", "offset": "0"}:
            return {"data": {"total": 1}}
        if params == {"limit": "5", "offset": "0"}:
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                        }
                    ],
                }
            }
        if url == "http://admission-service/api/leads/v1/admin/leads/LEAD-1":
            assert params == {}
            return {
                "data": {
                    "detail": {
                        "lead": {
                            "parent_name": "Arief Nugraha",
                            "email": "arief@example.test",
                            "target_school_preference": "SCH-IISS",
                            "status": "verified",
                        },
                        "applicantCount": 1,
                    },
                    "students": [
                        {
                            "fullName": "Aisha Nugraha",
                            "dateOfBirth": "2019-05-19",
                            "ageAtApplication": 7,
                        }
                    ],
                }
            }
        raise AssertionError(f"unexpected params: {params}")

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)

    first = client.post(
        "/api/ai/v1/chat",
        headers={"authorization": "Bearer test-token"},
        json={"message": "ada berapa eoi sekarang?", "actorRole": "admin"},
    )
    assert first.status_code == 200
    conversation_id = first.json()["conversationId"]

    response = client.post(
        "/api/ai/v1/chat/stream",
        headers={"authorization": "Bearer test-token"},
        json={
            "message": "mau lihat detailnya",
            "actorRole": "admin",
            "conversationId": conversation_id,
        },
    )

    assert response.status_code == 200
    events = parse_sse_events(response.text)
    assert ("tool_call", {"name": "admission.admin_lead_detail", "status": "ok"}) in events
    streamed_text = "".join(data["text"] for event, data in events if event == "delta")
    assert "Detail EOI lengkap untuk Arief Nugraha:" in streamed_text
    assert "Aisha Nugraha" in streamed_text
    assert events[-1][1]["toolCalls"] == [{"name": "admission.admin_lead_detail", "status": "ok"}]


def test_public_chat_streams_llm_deltas(monkeypatch) -> None:
    class FakeLlmClient:
        def __init__(self, settings):
            pass

        async def stream_complete(self, *args, **kwargs):
            yield "Halo "
            yield "dari Qwen"

        async def complete(self, *args, **kwargs):
            raise AssertionError("stream endpoint should use stream_complete")

    monkeypatch.setattr(main_module, "LlmClient", FakeLlmClient)
    app.dependency_overrides[get_settings] = lambda: Settings(
        ai_provider_base_url="http://localhost:11434/v1"
    )
    try:
        response = client.post(
            "/api/ai/v1/chat/stream",
            json={"message": "buat sapaan ppdb", "actorRole": "public"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    events = parse_sse_events(response.text)
    assert [data["text"] for event, data in events if event == "delta"] == [
        "Halo ",
        "dari Qwen",
    ]
    assert events[-1][1]["answer"] == "Halo dari Qwen"


def test_public_chat_stream_falls_back_when_llm_stream_stalls(monkeypatch) -> None:
    class SlowLlmClient:
        def __init__(self, settings):
            pass

        async def stream_complete(self, *args, **kwargs):
            assert kwargs["timeout_seconds"] == 0.05
            await asyncio.sleep(1)
            yield "late answer"

    monkeypatch.setattr(main_module, "DRAFT_STREAM_CHUNK_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(main_module, "LlmClient", SlowLlmClient)
    app.dependency_overrides[get_settings] = lambda: Settings(
        ai_provider_base_url="http://localhost:11434/v1",
        request_timeout_seconds=1.0,
    )
    try:
        response = client.post(
            "/api/ai/v1/chat/stream",
            json={"message": "halo", "actorRole": "public"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    events = parse_sse_events(response.text)
    streamed_text = "".join(data["text"] for event, data in events if event == "delta")
    assert "AI service sudah aktif" in streamed_text
    assert "late answer" not in streamed_text
    assert events[-1][0] == "done"


def test_admin_can_delete_thread(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    created = client.post(
        "/api/ai/v1/threads",
        headers={"authorization": "Bearer test-token"},
        json={"title": "Ops check"},
    )
    assert created.status_code == 200
    thread_id = created.json()["thread"]["id"]

    deleted = client.delete(
        f"/api/ai/v1/threads/{thread_id}",
        headers={"authorization": "Bearer test-token"},
    )
    assert deleted.status_code == 200
    assert deleted.json() == {"status": "ok"}

    loaded = client.get(
        f"/api/ai/v1/threads/{thread_id}",
        headers={"authorization": "Bearer test-token"},
    )
    assert loaded.status_code == 404


def test_admin_threads_stay_inside_the_callers_tenant(monkeypatch) -> None:
    # Same person (owner id) in two tenants: tenant B reaches nothing of tenant A's threads.
    tenants = {"Bearer tenant-a": "TENANT-001", "Bearer tenant-b": "TENANT-002"}

    async def two_tenant_context(settings, authorization):
        return AdminContext(
            owner_id="owner-1", actor_role=ActorRole.admin, tenant=tenants[authorization]
        )

    monkeypatch.setattr(main_module, "resolve_admin_context", two_tenant_context)
    a = {"authorization": "Bearer tenant-a"}
    b = {"authorization": "Bearer tenant-b"}

    created = client.post("/api/ai/v1/threads", headers=a, json={"title": "IIEC leads"})
    assert created.status_code == 200
    thread_id = created.json()["thread"]["id"]
    assert thread_store._MEMORY_THREADS[thread_id]["tenantId"] == "TENANT-001"
    # A record written before tenant keys counts as TENANT-001's.
    legacy = dict(thread_store._MEMORY_THREADS[thread_id], id="legacy-1")
    del legacy["tenantId"]
    thread_store._MEMORY_THREADS["legacy-1"] = legacy
    legacy_index = thread_store._owner_index_key("owner-1", "TENANT-001")
    thread_store._MEMORY_OWNER_INDEX[legacy_index].add("legacy-1")

    assert client.get("/api/ai/v1/threads", headers=b).json()["threads"] == []
    for foreign in (thread_id, "legacy-1"):
        assert client.get(f"/api/ai/v1/threads/{foreign}", headers=b).status_code == 404
        assert client.get(f"/api/ai/v1/threads/{foreign}/audit", headers=b).status_code == 404
        assert client.delete(f"/api/ai/v1/threads/{foreign}", headers=b).status_code == 404

    # Chatting on A's conversation id from B opens a new B thread; A's is untouched.
    chat = client.post(
        "/api/ai/v1/chat",
        headers=b,
        json={
            "message": "buatkan marketing ppdb",
            "actorRole": "admin",
            "conversationId": thread_id,
        },
    )
    assert chat.status_code == 200
    b_thread = chat.json()["conversationId"]
    assert b_thread not in {thread_id, "legacy-1"}
    assert thread_store._MEMORY_THREADS[b_thread]["tenantId"] == "TENANT-002"
    assert thread_store._MEMORY_THREADS[thread_id]["messages"] == []
    b_listed = client.get("/api/ai/v1/threads", headers=b).json()["threads"]
    assert [t["id"] for t in b_listed] == [b_thread]

    listed = {t["id"] for t in client.get("/api/ai/v1/threads", headers=a).json()["threads"]}
    assert listed == {thread_id, "legacy-1"}
    assert client.get(f"/api/ai/v1/threads/{b_thread}", headers=a).status_code == 404


def test_owner_eoi_count_uses_admission_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "1", "offset": "0"}
        return {"data": {"total": 7}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa email yang terdaftar di EOI?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "7 EOI" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_eoi_count_reports_expired_admin_session(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        request = httpx.Request("GET", url)
        response = httpx.Response(401, request=request)
        raise httpx.HTTPStatusError("unauthorized", request=request, response=response)

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa email yang terdaftar di EOI?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer expired-token",
        )
    )

    assert result is not None
    assert "login ulang" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"
    assert result.tool_calls[0].status == "auth_required"


def test_owner_appointments_list_uses_admission_tool(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/appointments"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "20"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
        return {
            "data": [
                {
                    "appointmentId": "APPT-1",
                    "leadId": "LEAD-1",
                    "parentName": "Arief Nugraha",
                    "staffEmail": "staff@example.test",
                    "appointmentType": "consultation",
                    "status": "scheduled",
                    "startsAt": "2026-06-19T03:00:00Z",
                    "endsAt": "2026-06-19T03:30:00Z",
                }
            ]
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="jadwal appointment hari ini siapa saja?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Arief Nugraha" in result.answer
    assert result.tool_calls[0].name == "admission.admin_appointments_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_paid_leads_without_appointment_uses_visibility_aware_leads_tool(
    monkeypatch,
) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "50", "offset": "0", "status": "paid"}
        return {
            "data": {
                "total": 2,
                "rows": [
                    {
                        "parentName": "Arief Nugraha",
                        "email": "arief@example.test",
                        "school": "SCH-IISS",
                        "leadStatus": "paid",
                        "hasActiveAppointment": False,
                    },
                    {
                        "parentName": "Budi Santoso",
                        "email": "budi@example.test",
                        "school": "SCH-IIHS",
                        "leadStatus": "paid",
                        "hasActiveAppointment": True,
                    },
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="which paid leads have no appointment booked?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Arief Nugraha" in result.answer
    assert "Budi Santoso" not in result.answer
    assert result.tool_calls[0].name == "admission.admin_paid_leads_without_appointment"
    assert result.tool_calls[0].status == "ok"


def test_owner_registration_count_uses_admission_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "1", "offset": "0"}
        return {"data": {"total": 9}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="udah berapa orang yang daftar?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "9 EOI" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_today_registration_count_uses_admission_tool_not_date_answer(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
        return {"data": {"total": 4}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="Ada berapa yang daftar hari ini?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "4 EOI" in result.answer
    assert "hari ini" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_lead_identity_followup_uses_leads_list_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "5", "offset": "0"}
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "parentName": "Arief Nugraha",
                        "email": "arief@example.test",
                        "school": "IIEC-RI",
                        "leadStatus": "new",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="siapa orang itu?",
                actor_role=ActorRole.admin,
                history=[
                    {
                        "role": "assistant",
                        "content": "Ada 1 EOI terdaftar di admission-service.",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    }
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Arief Nugraha" in result.answer
    assert "arief@example.test" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_registered_eoi_identity_prompt_uses_leads_list_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "5", "offset": "0"}
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "parentName": "Arief Nugraha",
                        "email": "arief@example.test",
                        "school": "SCH-IISS",
                        "leadStatus": "verified",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="Yang daftar eoi",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Arief Nugraha" in result.answer
    assert "arief@example.test" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_eoi_identity_followup_keeps_recent_date(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "parentName": "Arief Nugraha",
                        "email": "arief@example.test",
                        "school": "SCH-IISS",
                        "leadStatus": "verified",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="Yang daftar eoi",
                actor_role=ActorRole.admin,
                history=[
                    {"role": "user", "content": "Ada berapa yang daftar hari ini?"},
                    {
                        "role": "assistant",
                        "content": "Ada 1 EOI terdaftar hari ini di admission-service.",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    },
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Ada 1 EOI hari ini" in result.answer
    assert "Arief Nugraha" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_detail_followup_opens_single_lead_detail(monkeypatch) -> None:
    class ExplodingLlmClient:
        def __init__(self, settings):
            pass

        async def complete(self, *args, **kwargs):
            raise AssertionError("detail follow-up should use deterministic admission tool")

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params == {"limit": "5", "offset": "0"}
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                        }
                    ],
                }
            }
        assert url == "http://admission-service/api/leads/v1/admin/leads/LEAD-1"
        assert params == {}
        return {
            "data": {
                "detail": {
                    "lead": {
                        "parent_name": "Arief Nugraha",
                        "email": "arief@example.test",
                        "whatsapp": "+628123456789",
                        "target_school_preference": "SCH-IISS",
                        "status": "verified",
                    },
                    "applicantCount": 1,
                    "latestPaymentStatus": "pending_verification",
                },
                "students": [
                    {
                        "fullName": "Aisha Nugraha",
                        "dateOfBirth": "2019-05-19",
                        "ageAtApplication": 7,
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "LlmClient", ExplodingLlmClient)
    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="mau lihat detailnya",
                actor_role=ActorRole.admin,
                history=[
                    {
                        "role": "assistant",
                        "content": "Ada 1 EOI terdaftar di admission-service.",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    }
                ],
            ),
            Settings(ai_provider_base_url="http://localhost:11434/v1"),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Detail EOI lengkap untuk Arief Nugraha:" in result.answer
    assert "- Email: arief@example.test" in result.answer
    assert "1. Aisha Nugraha" in result.answer
    assert result.tool_calls[0].name == "admission.admin_lead_detail"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_detail_uses_structured_thread_context_and_recent_date(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params["limit"] == "5"
            assert params["offset"] == "0"
            assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
            assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                        }
                    ],
                }
            }
        assert url == "http://admission-service/api/leads/v1/admin/leads/LEAD-1"
        assert params == {}
        return {
            "data": {
                "detail": {
                    "lead": {
                        "parent_name": "Arief Nugraha",
                        "email": "arief@example.test",
                        "target_school_preference": "SCH-IISS",
                        "status": "verified",
                    },
                    "applicantCount": 1,
                },
                "students": [],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="detailnya",
                actor_role=ActorRole.admin,
                history=[
                    {"role": "user", "content": "Ada berapa yang daftar hari ini?"},
                    {
                        "role": "assistant",
                        "content": "Ada 1 EOI terdaftar hari ini di admission-service.",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    },
                ],
                metadata={
                    "threadContext": {
                        "lastOkTool": "admission.admin_leads_count",
                        "recentOkTools": ["admission.admin_leads_count"],
                        "lastDateRange": {
                            "start": "2026-06-19T00:00:00+07:00",
                            "end": "2026-06-19T23:59:59.999000+07:00",
                            "label": "hari ini",
                        },
                    }
                },
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Detail EOI lengkap untuk Arief Nugraha:" in result.answer
    assert "- Email: arief@example.test" in result.answer
    assert result.tool_calls[0].name == "admission.admin_lead_detail"
    assert result.tool_calls[0].status == "ok"


def test_owner_yesterday_eoi_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-16T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-17T16:59:59.999000+00:00"
        return {"data": {"total": 2}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="kalau kemarin ada berapa eoi?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "2 EOI" in result.answer
    assert "kemarin (17 Juni 2026)" in result.answer


def test_owner_relative_days_ago_eoi_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-05-29T17:00:00+00:00"
        assert params["dateTo"] == "2026-05-30T16:59:59.999000+00:00"
        return {"data": {"total": 3}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa EOI 19 hari lalu?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "3 EOI" in result.answer
    assert "19 hari lalu (30 Mei 2026)" in result.answer


def test_owner_rolling_days_eoi_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-11T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        return {"data": {"total": 9}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa EOI 7 hari terakhir?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "9 EOI" in result.answer
    assert "7 hari terakhir (12 Juni 2026 - 18 Juni 2026)" in result.answer


def test_current_date_uses_deterministic_system_tool(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="what day is today?",
                actor_role=ActorRole.public,
            ),
            Settings(),
            None,
        )
    )

    assert result is not None
    assert result.answer == "Today is Thursday, June 18, 2026."
    assert [(tool.name, tool.status) for tool in result.tool_calls] == [
        ("system.current_date", "ok")
    ]


def test_owner_contextual_relative_days_ago_eoi_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-05-29T17:00:00+00:00"
        assert params["dateTo"] == "2026-05-30T16:59:59.999000+00:00"
        return {"data": {"total": 3}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="kalau 19 hari lalu?",
                actor_role=ActorRole.admin,
                history=[
                    {
                        "role": "assistant",
                        "content": "Ada 1 EOI terdaftar di admission-service.",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    }
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "3 EOI" in result.answer
    assert "19 hari lalu (30 Mei 2026)" in result.answer


def test_owner_contextual_last_month_eoi_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-04-30T17:00:00+00:00"
        assert params["dateTo"] == "2026-05-31T16:59:59.999000+00:00"
        return {"data": {"total": 4}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="kalau bulan lalu?",
                actor_role=ActorRole.admin,
                history=[
                    {
                        "role": "assistant",
                        "content": "Ada 1 EOI terdaftar di admission-service.",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    }
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "4 EOI" in result.answer
    assert "bulan lalu (Mei 2026)" in result.answer


def test_owner_casual_today_eoi_question_uses_count_tool(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-17T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        return {"data": {"total": 2}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada eoi hari ini?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Ada 2 EOI terdaftar hari ini" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"


def test_owner_specific_date_leads_list_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-16T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-17T16:59:59.999000+00:00"
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "parentName": "Arief Nugraha",
                        "email": "arief@example.test",
                        "school": "SCH-IISS",
                        "leadStatus": "verified",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="siapa aja yang daftar 17 Juni 2026?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "1 EOI 17 Juni 2026" in result.answer
    assert "Arief Nugraha" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_list"


def test_owner_same_month_date_range_eoi_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-05-31T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-10T16:59:59.999000+00:00"
        return {"data": {"total": 7}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa eoi 1-10 Juni 2026?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "7 EOI" in result.answer
    assert "1 Juni 2026 - 10 Juni 2026" in result.answer


def test_owner_named_date_range_eoi_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 26, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-16T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
        return {"data": {"total": 8}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa eoi dari 17 Juni sampai 19 Juni 2026?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "8 EOI" in result.answer
    assert "17 Juni 2026 - 19 Juni 2026" in result.answer


def test_owner_named_lead_child_count_uses_detail_truth(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params == {"limit": "5", "offset": "0", "search": "arief nugraha"}
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                        }
                    ],
                }
            }
        assert url == "http://admission-service/api/leads/v1/admin/leads/LEAD-1"
        assert params == {}
        return {
            "data": {
                "detail": {
                    "lead": {
                        "parent_name": "Arief Nugraha",
                        "email": "arief@example.test",
                    },
                    "applicantCount": 2,
                },
                "students": [],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="Arief Nugraha di EOI dia daftarin berapa anak",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Arief Nugraha mendaftarkan 2 anak" in result.answer
    assert result.tool_calls[0].name == "admission.admin_lead_child_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_child_identity_followup_uses_detail_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params == {"limit": "5", "offset": "0", "search": "Arief Nugraha"}
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                            "applicantCount": 2,
                        }
                    ],
                }
            }
        assert url == "http://admission-service/api/leads/v1/admin/leads/LEAD-1"
        assert params == {}
        return {
            "data": {
                "detail": {},
                "notes": [],
                "students": [
                    {
                        "fullName": "Aisha Nugraha",
                        "dateOfBirth": "2019-05-19",
                        "ageAtApplication": 7,
                        "currentSchool": "TK A",
                        "targetGradeLevel": "Grade 7",
                        "targetSchool": "SCH-IISS",
                        "applicationMode": "new",
                        "applicantStatus": "submitted",
                    },
                    {
                        "fullName": "Bilal Nugraha",
                        "dateOfBirth": "2018-04-20",
                        "ageAtApplication": 8,
                        "targetGradeLevel": "Grade 8",
                        "targetSchool": "SCH-IISS",
                        "applicantStatus": "submitted",
                    },
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="siapa",
                actor_role=ActorRole.admin,
                history=[
                    {
                        "role": "assistant",
                        "content": "Arief Nugraha mendaftarkan 2 anak di aplikasi.",
                        "toolCalls": [{"name": "admission.admin_lead_child_count", "status": "ok"}],
                    }
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Aisha Nugraha" in result.answer
    assert "Bilal Nugraha" in result.answer
    assert "tanggal lahir: 2019-05-19" in result.answer
    assert "usia: 7" in result.answer
    assert "sekolah asal: TK A" in result.answer
    assert result.tool_calls[0].name == "admission.admin_lead_students_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_english_eoi_count_uses_admission_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "1", "offset": "0"}
        return {"data": {"total": 11}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="How many EOIs are registered?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "There are 11 EOIs registered in admission-service." in result.answer
    assert "Next actions:" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_lead_detail_returns_full_fields(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params == {"limit": "5", "offset": "0", "search": "Arief Nugraha"}
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                            "applicantCount": 1,
                        }
                    ],
                }
            }
        assert url == "http://admission-service/api/leads/v1/admin/leads/LEAD-1"
        assert params == {}
        return {
            "data": {
                "detail": {
                    "lead": {
                        "parent_name": "Arief Nugraha",
                        "email": "arief@example.test",
                        "whatsapp": "+628123456789",
                        "target_school_preference": "SCH-IISS",
                        "status": "verified",
                        "setupStep": "students_added",
                    },
                    "applicationId": "APP-1",
                    "applicationStatus": "submitted",
                    "latestPaymentStatus": "pending_verification",
                    "latestPaymentType": "application_fee",
                    "latestPaymentAmount": 1000000,
                    "applicantCount": 1,
                },
                "notes": [],
                "students": [
                    {
                        "fullName": "Aisha Nugraha",
                        "dateOfBirth": "2019-05-19",
                        "ageAtApplication": 7,
                        "currentSchool": "TK A",
                        "targetGradeLevel": "Grade 1",
                        "targetSchool": "SCH-IISS",
                        "applicationMode": "new",
                        "applicantStatus": "submitted",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="detailnya",
                actor_role=ActorRole.admin,
                history=[
                    {
                        "role": "assistant",
                        "content": "1. Arief Nugraha (arief@example.test)",
                        "toolCalls": [{"name": "admission.admin_leads_list", "status": "ok"}],
                    }
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Detail EOI lengkap untuk Arief Nugraha:" in result.answer
    assert "- Email: arief@example.test" in result.answer
    assert "- Mobile/WhatsApp: +628123456789" in result.answer
    assert (
        "- Payment terakhir: pending_verification; application_fee; Rp 1.000.000" in result.answer
    )
    assert "1. Aisha Nugraha" in result.answer
    assert "tanggal lahir: 2019-05-19" in result.answer
    assert "usia saat daftar: 7" in result.answer
    assert result.tool_calls[0].name == "admission.admin_lead_detail"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_detail_can_use_ordinal_from_previous_list(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params == {"limit": "5", "offset": "0", "search": "Bima Santoso"}
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-2",
                            "parentName": "Bima Santoso",
                            "email": "bima@example.test",
                            "school": "SCH-IIHS",
                            "leadStatus": "new",
                            "applicantCount": 1,
                        }
                    ],
                }
            }
        assert url == "http://admission-service/api/leads/v1/admin/leads/LEAD-2"
        assert params == {}
        return {
            "data": {
                "detail": {
                    "lead": {
                        "parent_name": "Bima Santoso",
                        "email": "bima@example.test",
                        "target_school_preference": "SCH-IIHS",
                        "status": "new",
                    },
                    "applicantCount": 1,
                },
                "students": [],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="detail nomor 2",
                actor_role=ActorRole.admin,
                history=[
                    {
                        "role": "assistant",
                        "content": (
                            "Ada 2 EOI. Saya tampilkan 2 yang terbaru:\n"
                            "1. Arief Nugraha (arief@example.test)\n"
                            "2. Bima Santoso (bima@example.test)"
                        ),
                        "toolCalls": [{"name": "admission.admin_leads_list", "status": "ok"}],
                    }
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Detail EOI lengkap untuk Bima Santoso:" in result.answer
    assert "- Email: bima@example.test" in result.answer
    assert result.tool_calls[0].name == "admission.admin_lead_detail"
    assert result.tool_calls[0].status == "ok"


def test_owner_paraphrased_registration_count_uses_llm_classifier(monkeypatch) -> None:
    class FakeLlmClient:
        def __init__(self, settings):
            assert settings.ai_provider_base_url is not None

        async def complete(
            self,
            system_prompt,
            user_message,
            temperature=0.2,
            max_tokens=None,
            timeout_seconds=None,
            response_format=None,
            feature=None,
        ):
            assert feature == "chat_intent"
            assert "Return JSON only" in system_prompt
            assert user_message == "berapa calon keluarga masuk sejauh ini?"
            assert temperature == 0.0
            assert max_tokens == 32
            assert timeout_seconds == 60.0
            assert response_format == {"type": "json_object"}
            return '{"intent":"admission_eoi_count"}'

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params == {"limit": "1", "offset": "0"}
        return {"data": {"total": 12}}

    monkeypatch.setattr(service_tools, "LlmClient", FakeLlmClient)
    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="berapa calon keluarga masuk sejauh ini?",
                actor_role=ActorRole.owner,
            ),
            Settings(ai_provider_base_url="http://localhost:11434/v1"),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "12 EOI" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_payment_count_uses_payment_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params == {"status": "pending_verification", "limit": "1", "offset": "0"}
        return {"data": {"total": 3}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa pembayaran pending?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "3 pembayaran" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_arrived_payment_prompt_uses_payment_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params == {"status": "pending_verification", "limit": "1", "offset": "0"}
        return {"data": {"total": 5}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="udah ada yang sampai payment?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "5 pembayaran" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_payment_count_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "pending_verification"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-17T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        return {"data": {"total": 6}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa pembayaran pending hari ini?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "6 pembayaran" in result.answer
    assert "hari ini" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_english_payment_named_date_range_uses_date_filter(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 26, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "pending_verification"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-16T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
        return {"data": {"total": 5}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="How many payments from June 17 to June 19 2026?",
                actor_role=ActorRole.owner,
                locale="en",
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "There are 5 payments pending verification" in result.answer
    assert "June 17, 2026 to June 19, 2026" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_casual_today_payment_question_uses_payment_tool(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "pending_verification"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-17T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        return {"data": {"total": 1}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada payment gak hari ini?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Ada 1 pembayaran" in result.answer
    assert "hari ini" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_payment_identity_prompt_lists_review_rows(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "pending_verification"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-17T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "paymentId": "PAY-1",
                        "parentName": "Arief Nugraha",
                        "parentEmail": "arief@example.test",
                        "school": "SCH-IISS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                        "amount": 1000000,
                        "currency": "IDR",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="siapa aja yang sudah sampai payment hari ini?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Ada 1 pembayaran yang menunggu verifikasi hari ini" in result.answer
    assert "| # | Parent | Email | School | Type | Status | Amount |" in result.answer
    assert "| 1 | Arief Nugraha | arief@example.test | SCH-IISS | application_fee" in result.answer
    assert "Rp 1.000.000" in result.answer
    assert result.tool_calls[0].name == "payment.admin_reviews_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_payment_review_list_tolerates_missing_amount(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "pending_verification"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        return {
            "data": {
                "total": 2,
                "rows": [
                    {
                        "paymentId": "PAY-1",
                        "parentName": "Arief Nugraha",
                        "parentEmail": "arief@example.test",
                        "school": "SCH-IISS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                    },
                    {
                        "paymentId": "PAY-2",
                        "parentName": "Bima Santoso",
                        "parentEmail": "bima@example.test",
                        "school": "SCH-IIHS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                        "amount": "1000000",
                        "currency": "IDR",
                    },
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="list payment pending",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "| 1 | Arief Nugraha | arief@example.test | SCH-IISS" in result.answer
    assert "pending_verification | - |" in result.answer
    assert "| 2 | Bima Santoso | bima@example.test | SCH-IIHS" in result.answer
    assert "pending_verification | Rp 1.000.000 |" in result.answer
    assert result.tool_calls[0].name == "payment.admin_reviews_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_payment_identity_followup_keeps_recent_date(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "pending_verification"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-17T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "paymentId": "PAY-1",
                        "parentName": "Arief Nugraha",
                        "parentEmail": "arief@example.test",
                        "school": "SCH-IISS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                        "amount": 1000000,
                        "currency": "IDR",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="siapa aja?",
                actor_role=ActorRole.owner,
                history=[
                    {"role": "user", "content": "ada payment gak hari ini?"},
                    {
                        "role": "assistant",
                        "content": "Ada 1 pembayaran yang menunggu verifikasi hari ini.",
                        "toolCalls": [{"name": "payment.admin_review_count", "status": "ok"}],
                    },
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Arief Nugraha" in result.answer
    assert "hari ini" in result.answer
    assert result.tool_calls[0].name == "payment.admin_reviews_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_payment_detail_followup_uses_review_row(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 18, 12, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "pending_verification"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        assert params["search"] == "arief@example.test"
        assert params["dateFrom"] == "2026-06-17T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "paymentId": "PAY-1",
                        "leadId": "LEAD-1",
                        "parentName": "Arief Nugraha",
                        "parentEmail": "arief@example.test",
                        "school": "SCH-IISS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                        "amount": 1000000,
                        "amountSubmitted": 750000,
                        "amountVerified": 0,
                        "shortAmount": 250000,
                        "latestProofAmount": 750000,
                        "latestProofUploadedAt": "2026-06-18T08:00:00Z",
                        "latestProofPaidAt": "2026-06-18",
                        "createdAt": "2026-06-18T07:00:00Z",
                        "ageDays": 2,
                        "currency": "IDR",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="detailnya",
                actor_role=ActorRole.owner,
                history=[
                    {"role": "user", "content": "siapa aja yang sudah sampai payment hari ini?"},
                    {
                        "role": "assistant",
                        "content": (
                            "Ada 1 pembayaran yang menunggu verifikasi hari ini.\n\n"
                            "| # | Parent | Email | School | Type | Status | Amount |\n"
                            "| --- | --- | --- | --- | --- | --- | --- |\n"
                            "| 1 | Arief Nugraha | arief@example.test | SCH-IISS | "
                            "application_fee | pending_verification | Rp 1.000.000 |"
                        ),
                        "toolCalls": [{"name": "payment.admin_reviews_list", "status": "ok"}],
                    },
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Detail review pembayaran untuk Arief Nugraha" in result.answer
    assert "- Payment ID: PAY-1" in result.answer
    assert "- Lead ID: LEAD-1" in result.answer
    assert "- Nominal disubmit: Rp 750.000" in result.answer
    assert "- Kekurangan: Rp 250.000" in result.answer
    assert "- Umur antrian: 2 hari" in result.answer
    assert "Export konteks payment ini" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_detail"
    assert result.tool_calls[0].status == "ok"


def test_owner_contextual_payment_detail_followup_keeps_recent_status(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params["status"] == "underpaid"
        assert params["search"] == "bima@example.test"
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "paymentId": "PAY-2",
                        "leadId": "LEAD-2",
                        "parentName": "Bima Santoso",
                        "parentEmail": "bima@example.test",
                        "school": "SCH-IIHS",
                        "paymentType": "application_fee",
                        "status": "underpaid",
                        "amount": 1000000,
                        "amountSubmitted": 500000,
                        "shortAmount": 500000,
                        "currency": "IDR",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="detailnya",
                actor_role=ActorRole.owner,
                history=[
                    {"role": "user", "content": "list pembayaran underpaid"},
                    {
                        "role": "assistant",
                        "content": (
                            "Ada 1 pembayaran yang kurang bayar.\n\n"
                            "| # | Parent | Email | School | Type | Status | Amount |\n"
                            "| --- | --- | --- | --- | --- | --- | --- |\n"
                            "| 1 | Bima Santoso | bima@example.test | SCH-IIHS | "
                            "application_fee | underpaid | Rp 1.000.000 |"
                        ),
                        "toolCalls": [{"name": "payment.admin_reviews_list", "status": "ok"}],
                    },
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "- Status: underpaid" in result.answer
    assert "- Kekurangan: Rp 500.000" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_detail"
    assert result.tool_calls[0].status == "ok"


def test_owner_payment_detail_asks_for_selection_when_multiple_rows(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params == {"status": "pending_verification", "limit": "5", "offset": "0"}
        return {
            "data": {
                "total": 2,
                "rows": [
                    {
                        "paymentId": "PAY-1",
                        "parentName": "Arief Nugraha",
                        "parentEmail": "arief@example.test",
                        "school": "SCH-IISS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                    },
                    {
                        "paymentId": "PAY-2",
                        "parentName": "Bima Santoso",
                        "parentEmail": "bima@example.test",
                        "school": "SCH-IIHS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                    },
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="detail payment",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Saya menemukan 2 pembayaran yang menunggu verifikasi" in result.answer
    assert "Sebutkan nomor, email parent, atau payment ID" in result.answer
    assert result.tool_calls[0].name == "payment.admin_reviews_list"
    assert result.tool_calls[0].status == "ok"


def test_owner_underpaid_payment_count_uses_underpaid_status(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params == {"status": "underpaid", "limit": "1", "offset": "0"}
        return {"data": {"total": 2}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa pembayaran underpaid?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "2 pembayaran" in result.answer
    assert "kurang bayar" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_operations_brief_uses_admission_payment_tools(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
            assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
            return {"data": {"total": 4}}

        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert params["status"] == "pending_verification"
        if "dateFrom" in params:
            assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
            assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
            return {"data": {"total": 1}}
        return {"data": {"total": 2}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="briefing owner hari ini",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Brief operasional sudah siap." in result.answer
    assert "Periode: hari ini." in result.answer
    assert "EOI baru: 4." in result.answer
    assert "2 total; 1 masuk periode ini" in result.answer
    assert "Review pembayaran pending" in result.answer
    assert any(source.title == "Download PDF" for source in result.sources)
    assert [(tool.name, tool.status) for tool in result.tool_calls] == [
        ("ops.daily_brief", "ok"),
        ("admission.admin_leads_count", "ok"),
        ("payment.admin_review_count", "ok"),
        ("report.admissions_payments", "ok"),
    ]


def test_owner_admission_price_uses_payment_fee_tool(monkeypatch) -> None:
    calls = []

    async def fake_get_json(url, authorization, params):
        calls.append((url, params))
        assert authorization == "Bearer test-token"
        assert params == {"payment_type": "application_fee"}
        school_code = url.rsplit("/", 1)[-1]
        return {
            "data": {
                "feeStructureId": f"FEE-{school_code}",
                "schoolCode": school_code,
                "paymentType": "application_fee",
                "amount": 2200000,
                "currency": "IDR",
                "status": "active",
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="berapa harga untuk admissions?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Biaya pendaftaran" in result.answer
    assert "IIHS: Rp 2.200.000" in result.answer
    assert "IISS: Rp 2.200.000" in result.answer
    assert "IIBS: Rp 2.200.000" in result.answer
    assert [url.rsplit("/", 1)[-1] for url, _params in calls] == ["IIHS", "IISS", "IIBS"]
    assert result.tool_calls[0].name == "payment.application_fee_quote"
    assert result.tool_calls[0].status == "ok"


def test_owner_english_admission_price_returns_english(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        assert params == {"payment_type": "application_fee"}
        school_code = url.rsplit("/", 1)[-1]
        return {
            "data": {
                "feeStructureId": f"FEE-{school_code}",
                "schoolCode": school_code,
                "paymentType": "application_fee",
                "amount": 1000000,
                "currency": "IDR",
                "status": "active",
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="how much our application fee?",
                actor_role=ActorRole.admin,
                locale="en",
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert (
        "Current application fee: IIHS: Rp 1.000.000, IISS: Rp 1.000.000, " "IIBS: Rp 1.000.000."
    ) in result.answer
    assert "Next actions:" in result.answer
    assert result.tool_calls[0].name == "payment.application_fee_quote"
    assert result.tool_calls[0].status == "ok"


def test_owner_translate_previous_fee_answer_reruns_tool_in_english(monkeypatch) -> None:
    calls = []

    async def fake_get_json(url, authorization, params):
        calls.append(url.rsplit("/", 1)[-1])
        assert authorization == "Bearer test-token"
        assert params == {"payment_type": "application_fee"}
        school_code = url.rsplit("/", 1)[-1]
        return {
            "data": {
                "feeStructureId": f"FEE-{school_code}",
                "schoolCode": school_code,
                "paymentType": "application_fee",
                "amount": 1000000,
                "currency": "IDR",
                "status": "active",
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="now translate in english",
                actor_role=ActorRole.admin,
                history=[
                    {"role": "user", "content": "berapa harga application fee kita"},
                    {
                        "role": "assistant",
                        "content": (
                            "Biaya pendaftaran saat ini: IIHS: Rp 1.000.000, "
                            "IISS: Rp 1.000.000, IIBS: Rp 1.000.000."
                        ),
                        "toolCalls": [{"name": "payment.application_fee_quote", "status": "ok"}],
                    },
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert (
        "Current application fee: IIHS: Rp 1.000.000, IISS: Rp 1.000.000, " "IIBS: Rp 1.000.000."
    ) in result.answer
    assert "Next actions:" in result.answer
    assert calls == ["IIHS", "IISS", "IIBS"]
    assert result.tool_calls[0].name == "payment.application_fee_quote"
    assert result.tool_calls[0].status == "ok"


def test_owner_translate_previous_eoi_count_keeps_date_context(monkeypatch) -> None:
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads"
        assert authorization == "Bearer test-token"
        assert params["limit"] == "1"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-18T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-19T16:59:59.999000+00:00"
        return {"data": {"total": 3}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="translate to English",
                actor_role=ActorRole.admin,
                history=[
                    {"role": "user", "content": "ada berapa eoi hari ini?"},
                    {
                        "role": "assistant",
                        "content": "Ada 3 EOI terdaftar hari ini di admission-service.",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    },
                ],
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "There are 3 EOIs registered on June 19, 2026" in result.answer
    assert "Next actions:" in result.answer
    assert result.tool_calls[0].name == "admission.admin_leads_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_admissions_payment_report_returns_export_links(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params["limit"] == "5"
            assert params["offset"] == "0"
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "whatsapp": "+628123456789",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                            "hasApplication": True,
                            "applicationStatus": "submitted",
                            "applicantCount": 1,
                            "latestPaymentStatus": "pending_verification",
                            "latestPaymentType": "application_fee",
                            "submittedAt": "2026-06-18T10:00:00Z",
                        }
                    ],
                }
            }
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert params == {"status": "", "limit": "5", "offset": "0"}
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "paymentId": "PAY-1",
                        "leadId": "LEAD-1",
                        "parentName": "Arief Nugraha",
                        "parentEmail": "arief@example.test",
                        "school": "SCH-IISS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                        "amount": 1000000,
                        "currency": "IDR",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="export eoi and payment report all time",
                actor_role=ActorRole.admin,
                locale="en",
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Admissions + payment report is ready." in result.answer
    assert "EOI rows: 1 total" in result.answer
    assert "| # | Parent | Email | School | Lead status | Payment |" in result.answer
    assert (
        "| 1 | Arief Nugraha | arief@example.test | SCH-IISS | verified | " "pending_verification |"
    ) in result.answer
    assert "| # | Parent | Email | School | Type | Status | Amount |" in result.answer
    assert [source.kind for source in result.sources] == ["file", "file", "file", "file"]
    assert result.sources[0].title == "Download Excel"
    assert result.sources[0].reference is not None
    assert result.sources[0].reference.startswith(
        "/api/admin/ai/reports/admissions-payments?format=xlsx"
    )
    assert [(tool.name, tool.status) for tool in result.tool_calls] == [
        ("report.admissions_payments", "ok"),
        ("admission.admin_leads_list", "ok"),
        ("payment.admin_reviews_list", "ok"),
    ]


def test_owner_contextual_pdf_export_uses_report_tool_and_recent_date(monkeypatch) -> None:
    class ExplodingLlmClient:
        def __init__(self, settings):
            pass

        async def complete(self, *args, **kwargs):
            raise AssertionError("contextual PDF export should not call the LLM classifier")

    monkeypatch.setattr(service_tools, "LlmClient", ExplodingLlmClient)
    monkeypatch.setattr(
        service_tools,
        "_now_jakarta",
        lambda: datetime(2026, 6, 19, 8, 0, tzinfo=service_tools.SCHOOL_TIME_ZONE),
    )

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        assert params["dateFrom"] == "2026-06-17T17:00:00+00:00"
        assert params["dateTo"] == "2026-06-18T16:59:59.999000+00:00"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                            "latestPaymentStatus": "pending_verification",
                        }
                    ],
                }
            }

        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert params["status"] == ""
        return {"data": {"total": 0, "rows": []}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="convert ke pdf dong",
                actor_role=ActorRole.admin,
                history=[
                    {"role": "user", "content": "kalau kemarin?"},
                    {
                        "role": "assistant",
                        "content": "Ada 1 EOI terdaftar kemarin (18 Juni 2026).",
                        "toolCalls": [{"name": "admission.admin_leads_count", "status": "ok"}],
                    },
                ],
            ),
            Settings(ai_provider_base_url="http://localhost:11434/v1"),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Laporan EOI + pembayaran sudah siap." in result.answer
    assert "kemarin (18 Juni 2026)" in result.answer
    assert "Link export tersedia sebagai PDF." in result.answer
    assert [source.title for source in result.sources] == ["Download PDF"]
    pdf_source = next(source for source in result.sources if source.title == "Download PDF")
    assert pdf_source.reference is not None
    assert "format=pdf" in pdf_source.reference
    assert "format=xlsx" not in pdf_source.reference
    assert "format=docx" not in pdf_source.reference
    assert "format=md" not in pdf_source.reference
    assert "dateFrom=" in pdf_source.reference
    assert result.tool_calls[0].name == "report.admissions_payments"


def test_owner_explicit_pdf_report_returns_only_pdf_link(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            assert params["limit"] == "5"
            assert params["offset"] == "0"
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                        }
                    ],
                }
            }
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert params["limit"] == "5"
        assert params["offset"] == "0"
        return {"data": {"total": 0, "rows": []}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="export laporan eoi dan payment ke pdf",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Laporan EOI + pembayaran sudah siap." in result.answer
    assert "Link export tersedia sebagai PDF." in result.answer
    assert [source.title for source in result.sources] == ["Download PDF"]
    assert result.sources[0].reference is not None
    assert "format=pdf" in result.sources[0].reference


def test_admin_can_download_admissions_payment_report_xlsx(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)

    async def fake_get_json(url, authorization, params):
        assert authorization == "Bearer test-token"
        if url == "http://admission-service/api/leads/v1/admin/leads":
            return {
                "data": {
                    "total": 1,
                    "rows": [
                        {
                            "leadId": "LEAD-1",
                            "parentName": "Arief Nugraha",
                            "email": "arief@example.test",
                            "school": "SCH-IISS",
                            "leadStatus": "verified",
                            "hasApplication": True,
                            "applicationStatus": "submitted",
                            "applicantCount": 1,
                            "latestPaymentStatus": "pending_verification",
                            "latestPaymentType": "application_fee",
                            "submittedAt": "2026-06-18T10:00:00Z",
                        }
                    ],
                }
            }
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        return {
            "data": {
                "total": 1,
                "rows": [
                    {
                        "paymentId": "PAY-1",
                        "leadId": "LEAD-1",
                        "parentName": "Arief Nugraha",
                        "parentEmail": "arief@example.test",
                        "school": "SCH-IISS",
                        "paymentType": "application_fee",
                        "status": "pending_verification",
                        "amount": 1000000,
                        "currency": "IDR",
                    }
                ],
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)

    response = client.get(
        "/api/ai/v1/reports/admissions-payments?format=xlsx&limit=50&locale=en",
        headers={"authorization": "Bearer test-token"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert "digital-school-admissions-payments" in response.headers["content-disposition"]
    assert response.content.startswith(b"PK")


def test_owner_school_specific_admission_price_uses_payment_fee_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/fees/IISS"
        assert authorization == "Bearer test-token"
        assert params == {"payment_type": "application_fee"}
        return {
            "data": {
                "feeStructureId": "FEE-IISS",
                "schoolCode": "IISS",
                "paymentType": "application_fee",
                "amount": 2200000,
                "currency": "IDR",
                "status": "active",
            }
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="berapa biaya pendaftaran iiss?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "IISS: Rp 2.200.000" in result.answer
    assert "IIHS" not in result.answer
    assert result.tool_calls[0].name == "payment.application_fee_quote"


def test_owner_payment_count_reports_forbidden_admin_session(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        request = httpx.Request("GET", url)
        response = httpx.Response(403, request=request)
        raise httpx.HTTPStatusError("forbidden", request=request, response=response)

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="ada berapa pembayaran pending?",
                actor_role=ActorRole.owner,
            ),
            Settings(),
            "Bearer non-admin-token",
        )
    )

    assert result is not None
    assert "akses admin" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "forbidden"


def test_owner_paraphrased_payment_count_uses_llm_classifier(monkeypatch) -> None:
    class FakeLlmClient:
        def __init__(self, settings):
            assert settings.ai_provider_base_url is not None

        async def complete(
            self,
            system_prompt,
            user_message,
            temperature=0.2,
            max_tokens=None,
            timeout_seconds=None,
            response_format=None,
            feature=None,
        ):
            assert feature == "chat_intent"
            assert "paymentStatus" in system_prompt
            assert user_message == "berapa transaksi yang masih perlu dicek finance?"
            assert temperature == 0.0
            assert max_tokens == 32
            assert timeout_seconds == 60.0
            assert response_format == {"type": "json_object"}
            return '{"intent":"payment_review_count","paymentStatus":"waiting_verification"}'

    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params == {"status": "pending_verification", "limit": "1", "offset": "0"}
        return {"data": {"total": 8}}

    monkeypatch.setattr(service_tools, "LlmClient", FakeLlmClient)
    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="berapa transaksi yang masih perlu dicek finance?",
                actor_role=ActorRole.admin,
            ),
            Settings(ai_provider_base_url="http://localhost:11434/v1"),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "8 pembayaran" in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_owner_english_payment_count_uses_payment_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://payment-service/api/v1/payments/admin/reviews"
        assert authorization == "Bearer test-token"
        assert params == {"status": "pending_verification", "limit": "1", "offset": "0"}
        return {"data": {"total": 4}}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="How many payments are pending verification?",
                actor_role=ActorRole.admin,
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "There are 4 payments pending verification in payment-service." in result.answer
    assert result.tool_calls[0].name == "payment.admin_review_count"
    assert result.tool_calls[0].status == "ok"


def test_tool_intent_parser_accepts_fenced_json() -> None:
    intent = service_tools._parse_tool_intent(
        '```json\n{"intent":"payment.admin_review_count","status":"menunggu verifikasi"}\n```'
    )

    assert intent.name == service_tools.INTENT_PAYMENT_REVIEW_COUNT
    assert intent.payment_status == "pending_verification"


def test_tool_intent_parser_accepts_leads_list_alias() -> None:
    intent = service_tools._parse_tool_intent('{"intent":"admission_admin_leads_list"}')

    assert intent.name == service_tools.INTENT_ADMISSION_LEADS_LIST


def test_tool_intent_parser_accepts_fee_quote_alias() -> None:
    intent = service_tools._parse_tool_intent('{"intent":"admission_price_quote"}')

    assert intent.name == service_tools.INTENT_PAYMENT_APPLICATION_FEE


def test_tool_intent_parser_accepts_operations_brief_alias() -> None:
    intent = service_tools._parse_tool_intent('{"intent":"ops_brief"}')

    assert intent.name == service_tools.INTENT_OPERATIONS_BRIEF


def test_tool_intent_parser_accepts_funnel_and_stuck_leads() -> None:
    # The model fallback returned these names and the parser dropped them to none (eval 2026-12-09).
    for raw, name in (
        ('{"intent":"admission_funnel"}', service_tools.INTENT_ADMISSION_FUNNEL),
        ('{"intent":"leads_funnel"}', service_tools.INTENT_ADMISSION_FUNNEL),
        ('{"intent":"admission_stuck_leads"}', service_tools.INTENT_ADMISSION_STUCK_LEADS),
    ):
        assert service_tools._parse_tool_intent(raw).name == name


def test_admin_funnel_question_uses_leads_funnel_tool(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url == "http://admission-service/api/leads/v1/admin/leads/funnel"
        assert authorization == "Bearer test-token"
        assert params == {}
        return {
            "data": [
                {"step": "eoi_submitted", "total": 12, "stuck": 3},
                {"step": "application_fee_paid", "total": 5, "stuck": 0},
            ]
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(message="gimana funnel lead sekarang?", actor_role=ActorRole.admin),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert result.tool_calls[0].name == "admission.admin_leads_funnel"
    assert result.tool_calls[0].status == "ok"
    assert "17 lead" in result.answer
    assert "EOI masuk - 12 lead (3 stuck)" in result.answer
    assert "Biaya pendaftaran dibayar - 5 lead" in result.answer


def test_admin_stuck_leads_question_focuses_on_stuck_buckets(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url.endswith("/api/leads/v1/admin/leads/funnel")
        return {
            "data": [
                {"step": "eoi_submitted", "total": 12, "stuck": 3},
                {"step": "awaiting_proof", "total": 6, "stuck": 5},
                {"step": "application_fee_paid", "total": 5, "stuck": 0},
            ]
        }

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(message="lead mana yang macet di funnel?", actor_role=ActorRole.admin),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert result.tool_calls[0].name == "admission.admin_leads_funnel"
    assert "8 lead stuck" in result.answer
    assert result.answer.index("Menunggu bukti bayar") < result.answer.index("EOI masuk")
    assert "Biaya pendaftaran dibayar" not in result.answer


def test_stuck_leads_question_routes_in_english(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        assert url.endswith("/api/leads/v1/admin/leads/funnel")
        return {"data": [{"step": "awaiting_proof", "total": 6, "stuck": 2}]}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(
                message="which leads are stuck in the funnel?",
                actor_role=ActorRole.admin,
                locale="en",
            ),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "2 leads are stuck" in result.answer
    assert "Awaiting payment proof - 2 of 6 leads stuck" in result.answer


def test_stuck_leads_answer_when_nothing_is_stuck(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        return {"data": [{"step": "eoi_submitted", "total": 4, "stuck": 0}]}

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(message="ada lead yang stuck gak?", actor_role=ActorRole.admin),
            Settings(),
            "Bearer test-token",
        )
    )

    assert result is not None
    assert "Tidak ada lead yang stuck" in result.answer


def test_funnel_question_is_not_answered_for_public_role(monkeypatch) -> None:
    async def fake_get_json(url, authorization, params):
        raise AssertionError("public role must not reach the funnel tool")

    monkeypatch.setattr(service_tools, "_get_json", fake_get_json)
    result = asyncio.run(
        service_tools.answer_from_school_tools(
            ChatRequest(message="gimana funnel lead sekarang?", actor_role=ActorRole.public),
            Settings(),
            None,
        )
    )

    assert result is None


def test_admin_general_question_without_tool_answers_from_catalogue(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)
    calls = []

    class ClassifierOnlyLlmClient:
        def __init__(self, settings):
            pass

        async def complete(self, *args, **kwargs):
            calls.append(kwargs.get("feature"))
            assert kwargs.get("feature") == "chat_intent", "open drafting is off for staff"
            return '{"intent":"none"}'

        async def stream_complete(self, *args, **kwargs):
            raise AssertionError("open drafting is off for staff")
            yield ""

    monkeypatch.setattr(main_module, "LlmClient", ClassifierOnlyLlmClient)
    monkeypatch.setattr(service_tools, "LlmClient", ClassifierOnlyLlmClient)
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, ai_provider_base_url="http://localhost:11434/v1"
    )
    try:
        for path in ("/api/ai/v1/chat", "/api/ai/v1/chat/stream"):
            response = client.post(
                path,
                headers={"authorization": "Bearer test-token"},
                json={"message": "resep rendang yang enak gimana?", "actorRole": "admin"},
            )
            assert response.status_code == 200
            text = response.text if path.endswith("stream") else response.json()["answer"]
            assert "tool data sekolah" in text
            assert "rendang" not in text
    finally:
        app.dependency_overrides.clear()
    assert calls == ["chat_intent", "chat_intent"]


def test_admin_open_drafting_can_be_switched_on_and_uses_the_chat_block(monkeypatch) -> None:
    monkeypatch.setattr(main_module, "resolve_admin_context", fake_admin_context)
    seen = []

    class RecordingLlmClient:
        def __init__(self, settings):
            seen.append((settings.ai_model, settings.ai_provider_protocol))

        async def complete(self, *args, **kwargs):
            if kwargs.get("feature") == "chat_intent":
                return '{"intent":"none"}'
            assert kwargs.get("feature") == "chat_draft"
            return "Draf jawaban umum."

    monkeypatch.setattr(main_module, "LlmClient", RecordingLlmClient)
    monkeypatch.setattr(service_tools, "LlmClient", RecordingLlmClient)
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        ai_provider_base_url="http://localhost:11434/v1",
        chat_open_drafting=True,
        chat_provider_base_url="https://api.openai.example/v1",
        chat_provider_api_key="chat-key",
        chat_model="gpt-6-luna",
    )
    try:
        response = client.post(
            "/api/ai/v1/chat",
            headers={"authorization": "Bearer test-token"},
            json={"message": "resep rendang yang enak gimana?", "actorRole": "admin"},
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["answer"] == "Draf jawaban umum."
    assert seen == [("gpt-6-luna", "openai"), ("gpt-6-luna", "openai")]
