import json
import secrets
import time

from fastapi.testclient import TestClient

from app import exam_device_policy
from app.config import Settings, get_settings
from app.main import app


def test_only_approved_device_policy_and_fresh_revocation(monkeypatch):
    token = secrets.token_urlsafe()
    settings = Settings(
        _env_file=None,
        ai_platform_routing_mode="exam-device-release",
        ai_platform_routing_port=4800,
        ai_platform_routing_token=secrets.token_urlsafe(),
        exam_policy_internal_token=token,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    route = dict(
        product_id="digital-schools",
        feature_id="exam-face-presence",
        version=8,
        models=["blazeface-short-range", "apple-vision"],
        valid_until=int(time.time()) + 180,
        scope="synthetic-images",
    )
    calls = []

    async def read(port, _):
        assert port == 4800
        calls.append(1)
        return json.dumps(route).encode()

    monkeypatch.setattr(exam_device_policy, "_read", read)
    client = TestClient(app)
    path = "/api/ai/v1/internal/exam-device-policy"
    headers = {"Authorization": f"Bearer {token}", "x-learning-tenant": "TENANT-001"}
    assert client.get(path).status_code == 401
    assert client.get(path + "?image=x", headers=headers).status_code == 400
    assert not calls
    assert client.get(path, headers=headers).status_code == 403
    route["scope"] = "device-camera"
    assert client.get(path, headers=headers).status_code == 403
    settings.exam_device_execution = True
    response = client.get(path, headers=headers)
    assert response.status_code == 200
    assert response.json() == {"version": 8, "models": route["models"]}
    route["models"] = ["external"]
    assert client.get(path, headers=headers).status_code == 503
    route["models"] = ["apple-vision"]
    route["valid_until"] = 1
    assert client.get(path, headers=headers).status_code == 503
    assert len(calls) == 5


def test_credentials_are_isolated():
    import pytest
    from pydantic import ValidationError

    shared = secrets.token_urlsafe()
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            ai_platform_routing_port=4800,
            ai_platform_routing_token=shared,
            exam_policy_internal_token=shared,
        )


def test_unconfigured_access_denied(monkeypatch):
    settings = Settings(_env_file=None)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    response = TestClient(app).get("/api/ai/v1/internal/exam-device-policy")
    assert response.status_code == 404
