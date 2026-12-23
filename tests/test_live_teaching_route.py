"""Exercise the shipped FastAPI app through the configured HTTP clients, entirely in process."""

import json
import ssl

import certifi
import httpx
import pytest
from fastapi.testclient import TestClient

from app import entitlements
from app.config import get_settings
from app.live_teaching import _interventions
from app.main import app

pytestmark = pytest.mark.entitlements

ROUTE = "/api/ai/v1/teacher/live-teaching"
SCOPE = {"class_id": "class-test", "course_id": "course-test", "session_id": "session-test"}


@pytest.fixture
def configured_client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "AI_PROVIDER_BASE_URL": "https://gateway.test/v1",
        "AI_PROVIDER_API_KEY": "provider-test",
        "AI_PROVIDER_PROTOCOL": "openai_compatible",
        "AI_MODEL": "qwen3:4b",
        "AI_PROVIDER_MESSAGE_MAX_CHARS": "16000",
        "LEARNING_SERVICE_URL": "https://learning.test",
        "SSL_CERT_FILE": certifi.where(),
        "TENANT_REGISTRY_URL": "https://registry.test",
        "TENANT_REGISTRY_READ_TOKEN": "registry-test",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    entitlements._cache.clear()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        get_settings.cache_clear()
        entitlements._cache.clear()


@pytest.mark.parametrize(
    "origin,model",
    [
        ("https://gateway.test/v1", "qwen3:4b"),
        ("http://ai-gateway.ai-platform:8080/v1", "cybe-fast"),
    ],
)
def test_gateway_and_learning_are_separate_and_rechecked(
    configured_client, monkeypatch, origin, model
):
    monkeypatch.setenv("AI_PROVIDER_BASE_URL", origin)
    monkeypatch.setenv("AI_DATA_TIER", "standard")
    get_settings.cache_clear()
    calls = []
    trusted_files = []
    original = ssl.create_default_context

    def verified_context(*args, **kwargs):
        context = original(*args, **kwargs)
        assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
        trusted_files.append(kwargs.get("cafile"))
        return context

    monkeypatch.setattr(ssl, "create_default_context", verified_context)
    pupil = "student:pupil-test:class-test"
    teacher = "teacher:host-test:class-test"

    async def downstream(self, request):
        calls.append(request.url.path)
        if request.url.host == "registry.test":
            assert request.method == "GET"
            assert request.url.path == "/api/v1/sis-service/internal/tenants/TENANT-TEST"
            assert request.headers["x-internal-token"] == "registry-test"
            assert "authorization" not in request.headers
            return httpx.Response(200, json={"status": "active", "entitlements": ["ai_assistant"]})
        assert "x-internal-token" not in request.headers
        assert request.headers["accept-encoding"] == "identity"
        if request.url.host == "learning.test":
            assert request.method == "GET"
            assert request.headers["authorization"] == "Bearer school-test"
            assert request.headers["x-learning-school"] == "selected"
            if request.url.path == "/api/v1/learning/context":
                data = {
                    "tenant_id": "TENANT-TEST",
                    "actor": {"id": "host-test", "role": "teacher"},
                    "role": "teacher",
                    "classes": [{"id": "class-test", "students": [{"id": "pupil-test"}]}],
                }
            else:
                assert request.url.path == "/api/v1/learning/live/classes/class-test/session"
                assert request.url.params["session_id"] == "session-test"
                data = {
                    "id": "session-test",
                    "classId": "class-test",
                    "courseId": "course-test",
                    "status": "active",
                    "closing": False,
                    "participants": [
                        {"participantId": teacher, "role": "teacher"},
                        {"participantId": pupil, "role": "student", "displayName": "Private"},
                    ],
                    "teaching": {
                        "revision": 3,
                        "progress": [{"participantId": pupil, "revision": 3, "state": "help"}],
                    },
                    "quizRounds": [],
                }
            return httpx.Response(200, json={"data": data})

        assert "x-learning-school" not in request.headers
        assert str(request.url) == origin + "/chat/completions"
        assert request.method == "POST"
        assert request.headers["authorization"] == "Bearer provider-test"
        payload = json.loads(request.content)
        assert payload["model"] == model
        assert payload["response_format"] == {"type": "json_object"}
        message = payload["messages"][1]["content"]
        if model == "qwen3:4b":
            assert payload["think"] is False
            assert message.endswith(" /no_think")
            message = message.removesuffix(" /no_think")
        else:
            assert request.headers["x-ai-data-tier"] == "sovereign"
            assert get_settings().ai_model == "qwen3:4b"
            assert get_settings().ai_data_tier == "standard"
        assert message == "p0: check_in answers=none count=1 choose ask_where or pair_example"
        assert payload["messages"][0]["content"].endswith('Required format: {"p0":"action"}')
        assert b"Private" not in request.content and b"-test" not in request.content
        content = '<think>hidden</think>\n```json\n{"p0":"ask_where"}\n```'
        choice = {"finish_reason": "stop", "message": {"content": content}}
        return httpx.Response(200, json={"choices": [choice]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", downstream)
    response = configured_client.post(
        ROUTE, json=SCOPE,
        headers={"Authorization": "Bearer school-test", "X-Learning-School": "selected"},
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    assert response.json()["students"] == [
        {
            "participantId": pupil,
            "kind": "check_in",
            "action": "ask_where",
            "rounds": [],
            "responded": 0,
            "missed": 0,
        }
    ]
    assert b"hidden" not in response.content
    context = "/api/v1/learning/context"
    session = "/api/v1/learning/live/classes/class-test/session"
    registry = "/api/v1/sis-service/internal/tenants/TENANT-TEST"
    assert calls == [context, registry, context, session, "/v1/chat/completions", context, session]
    assert certifi.where() in trusted_files


@pytest.mark.parametrize(
    "registry_status,plan,expected",
    [
        (200, {"status": "active", "entitlements": ["live_class"]}, 403),
        (200, {"status": "suspended", "entitlements": ["ai_assistant"]}, 403),
        (503, {}, 503),
    ],
)
def test_tenant_gate_precedes_session_and_model(
    configured_client, monkeypatch, registry_status, plan, expected
):
    async def downstream(self, request):
        if str(request.url) == "https://learning.test/api/v1/learning/context":
            return httpx.Response(200, json={"data": {"tenant_id": "TENANT-TEST"}})
        if request.url.host == "registry.test":
            return httpx.Response(registry_status, json=plan)
        pytest.fail("tenant without AI access reached a protected resource")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", downstream)
    response = configured_client.post(
        ROUTE, json=SCOPE, headers={"Authorization": "Bearer school-test"}
    )
    assert response.status_code == expected
    if expected == 403:
        assert response.json() == {"error": {"code": "module_disabled", "module": "ai_assistant"}}
        assert response.headers["cache-control"] == "no-store"


def test_only_bounded_session_scope_is_accepted(configured_client, monkeypatch):
    async def forbidden(*args):
        pytest.fail("invalid request reached a downstream service")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    assert configured_client.post(ROUTE, json=SCOPE).status_code == 401
    assert configured_client.post(ROUTE, json={**SCOPE, "prompt": "any"}).status_code == 400
    assert configured_client.post(ROUTE, content=b"x" * 1025).status_code == 413


@pytest.mark.parametrize(
    "raw",
    [
        '{"p0":"ask_where","p0":"pair_example"}',
        '```json\n{"p0":"ask_where"}\n```\nMore text',
        '```json\n{"p0":"ask_where"}',
        '```json\n{"p0":"invented"}\n```',
        '```json\n{"p0":"ask_where","new":"ask_where"}\n```',
    ],
)
def test_only_one_complete_approved_choice_per_key(raw):
    with pytest.raises(ValueError):
        _interventions(raw, {"p0": ["ask_where", "pair_example"]})
