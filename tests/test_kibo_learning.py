import json

from fastapi.testclient import TestClient

from app import main
from app.config import Settings, get_settings
from app.kibo_learning import Round, practice_variations

TOKEN = "a" * 40
PATH = "/api/ai/v1/internal/kibo"
BODY = {"tenant_id": "TENANT-001", "locale": "id", "kind": "live", "teacher_notes": ["Sel."]}


def test_cloze_must_be_exact_and_unique():
    source = Round(
        question="Apa?",
        correct_answer="air",
        explanation="Air mengalir dari tempat tinggi ke tempat rendah.",
    )
    items = [
        {"index": i, "phrase": phrase}
        for i, phrase in ((0, "danau"), (0, "tempat"), (-1, "tinggi"), (0, "tinggi"), (0, "rendah"))
    ]
    assert practice_variations([source], items) == [{"index": 0, "phrase": "tinggi"}]


def test_job_credentials_and_output(monkeypatch):
    async def answer(*args, **kwargs):
        return json.dumps({"summary": "Sel.", "key_points": ["Sel."], "next_step": "Baca."})

    monkeypatch.setattr("app.kibo_learning.LlmClient.complete", answer)
    monkeypatch.setattr(Settings, "feature_configured", lambda *_: True)
    monkeypatch.setattr(Settings, "for_discovery", lambda self: self)
    monkeypatch.setitem(
        main.app.dependency_overrides,
        get_settings,
        lambda: Settings(
            kibo_internal_token=TOKEN,
            ai_provider_protocol="openai_compatible",
            ai_model="cybe-fast",
            ai_provider_base_url="http://ai-gateway.ai-platform/v1",
        ),
    )
    headers = {"Authorization": "Bearer " + TOKEN}
    with TestClient(main.app) as client:
        assert client.post(PATH, json=BODY).status_code == 401
        assert client.post(PATH, headers=headers, json=dict(BODY, chat="secret")).status_code == 422
        for kwargs in [
            {},
            {"kind": "oral", "rubric": "Bukti", "excerpt": "Sel"},
            {"kind": "weekly", "subjects": [{"title": "IPA", "metrics": {"pages": 3}}]},
        ]:
            result = client.post(PATH, headers=headers, json=dict(BODY, **kwargs))
            assert result.status_code == 200, result.text
            assert result.json()["nextStep"] == "Baca."


def test_oral_requires_sovereign_gateway(monkeypatch):
    settings = Settings(
        kibo_internal_token=TOKEN,
        ai_provider_protocol="openai_compatible",
        ai_model="cybe-fast",
        ai_provider_base_url="https://ai-gateway.ai-platform.example.org/v1",
    )
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    with TestClient(main.app) as client:
        reply = client.post(
            PATH,
            headers={"Authorization": "Bearer " + TOKEN},
            json=dict(BODY, kind="oral", rubric="Bukti", excerpt="Sel"),
        )
        assert reply.status_code == 503
        assert reply.json()["detail"] == "Private provider unavailable"
