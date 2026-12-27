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


def test_only_standalone_fraction_equations_are_normalized():
    from app.kibo_learning import fraction_claim

    for snippet in [
        "two quarters of an hour",
        "one and one half equals two quarters",
        "not two quarters equal one half",
        "one half equals two quarters?",
    ]:
        assert fraction_claim(snippet) is None
    assert fraction_claim("three quarters equal one half.")["kesimpulan"].endswith("keliru.")
    assert fraction_claim("Two-thirds are equivalent to four sixths.")["kesimpulan"].endswith(
        "benar."
    )


def test_indonesian_fraction_verdict_uses_exact_arithmetic(monkeypatch):
    import asyncio

    import pytest

    from app.kibo_learning import Job, infer

    step = "Bagaimana kamu membandingkan kedua pecahan dengan gambar?"

    async def answer(*args, **kwargs):
        assert "2/4 = 1/2" in kwargs["system_prompt"]
        assert "quarters" not in kwargs["system_prompt"]
        return json.dumps({"summary": "kuadran", "key_points": ["1/2 = 0"], "next_step": step})

    monkeypatch.setattr("app.kibo_learning.LlmClient.complete", answer)
    monkeypatch.setattr(Settings, "internal_live_gateway", lambda self: True)
    job = Job(
        **dict(BODY, kind="oral", rubric="Bandingkan", excerpt="2 quarters are equal to 1 half,")
    )
    result = asyncio.run(infer(Settings(), job))
    assert result["summary"] == "Pernyataan 2/4 = 1/2 benar."
    assert result["keyPoints"] == ["Hasil kali silang 2 × 2 = 4 sama dengan 4 × 1 = 4."]
    assert result["nextStep"] == step
    assert job.excerpt.endswith("half,")
    step = "Mengapa satu setengah?"
    with pytest.raises(ValueError):
        asyncio.run(infer(Settings(), job))


def test_submission_counts_are_distinct_and_never_a_denominator():
    from app.kibo_learning import Subject, weekly_copy

    subject = Subject(title="IPA", metrics={"assignments": 2, "tasks_submitted": 1, "pages": 4})
    summary, points = weekly_copy([subject], "id")
    assert "Anak mengumpulkan 2 tugas persiapan dan 1 tugas kelas." in summary
    assert "4 halaman PDF berbeda" in points[0]
    summary, _ = weekly_copy([subject], "en")
    assert "Prework submitted: 2. Class assignments submitted: 1." in summary
    _, points = weekly_copy([Subject(title="IPA", metrics={"tasks_submitted": 3})], "id")
    assert "Anak mengumpulkan 3 tugas kelas." in points[0]
    assert "persiapan" not in points[0]
