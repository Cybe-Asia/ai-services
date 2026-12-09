import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import main
from app import student_live_recap as recap
from app.config import Settings

PAYLOAD = {"class_id": "SEC-7A", "session_id": "live-1", "locale": "id"}
REPLY = {
    "summary": "Hari ini kamu belajar ciri makhluk hidup.",
    "key_points": ["Makhluk hidup bernapas.", "Sel adalah satuan terkecil."],
    "next_step": "Baca ulang bagian sel sebelum kelas berikutnya.",
}


def session(**over):
    return {
        "id": "live-1",
        "status": "ended",
        "meetingId": "meet-1",
        "startedAt": 1_765_000_000_000,
        "chat": [{"name": "Bima", "text": "rahasia chat"}],
        "transcript": [{"speaker": "Bu Rina", "text": "Ingat: sel itu satuan terkecil."}],
        "quizRounds": [
            {
                "prompt": "Satuan terkecil makhluk hidup?",
                "options": ["Atom", "Sel"],
                "correct": 1,
                "explanation": "Sel adalah satuan struktural terkecil.",
                "closed": True,
                "cleared": True,
                "answers": [
                    {"displayName": "Aisha", "option": 1},
                    {"displayName": "Bima", "option": 0},
                ],
            },
            {"prompt": "Masih terbuka", "options": ["a", "b"], "correct": None, "closed": False},
        ],
        **over,
    }


ITEM = {
    "id": "meet-1",
    "course_title": {"en": "Science 7", "id": "IPA 7"},
    "material": {
        "chapter_title": {"en": "Living things", "id": "Makhluk hidup"},
        "lesson_title": {"en": "Cells", "id": "Sel"},
        "overview": {"en": "Cells...", "id": "Semua makhluk hidup tersusun atas sel."},
    },
}


@pytest.fixture
def setup(monkeypatch):
    recap._cache.clear()
    state = {"session": session(), "items": [ITEM], "reply": json.dumps(REPLY), "prompts": []}
    state["reads"] = []

    async def data(settings, authorization, path, params=None, subject="Student"):
        if authorization != "Bearer student":
            raise HTTPException(401, "Student session required")
        state["reads"].append(path)
        if path.endswith("/session"):
            return {"data": state["session"]}
        return {"data": {"items": state["items"]}}

    async def context(settings, authorization, class_id=None):
        if class_id != "SEC-7A":
            raise HTTPException(403, "Current Student class required")

    async def complete(self, **kwargs):
        state["prompts"].append(kwargs)
        return state["reply"]

    monkeypatch.setattr(recap, "learning_data", data)
    monkeypatch.setattr(recap, "resolve_student_context", context)
    monkeypatch.setattr(recap.LlmClient, "complete", complete)
    settings = Settings(
        discovery_provider_base_url="https://llm.example.test",
        discovery_provider_api_key="k",
        discovery_model="gpt-test",
    )
    main.app.dependency_overrides[main.get_settings] = lambda: settings
    yield state
    main.app.dependency_overrides.clear()


def post(payload=PAYLOAD, token="Bearer student"):
    return TestClient(main.app).post(
        "/api/ai/v1/student/live-recap",
        json=payload,
        headers={"Authorization": token} if token else {},
    )


def test_recaps_material_notes_and_closed_quiz_without_chat_or_names(setup):
    response = post()
    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == REPLY["summary"] and body["keyPoints"] == REPLY["key_points"]
    assert body["nextStep"] == REPLY["next_step"]
    prompt = setup["prompts"][0]["system_prompt"]
    for fact in ("Makhluk hidup", "Semua makhluk hidup tersusun atas sel.", "Sel adalah satuan"):
        assert fact in prompt
    assert '"class_correct_pct": 50' in prompt and "Indonesian" in prompt
    for secret in ("rahasia chat", "Bima", "Aisha", "Bu Rina", "Masih terbuka"):
        assert secret not in prompt


def test_the_same_class_and_language_costs_one_model_call(setup):
    assert post().status_code == 200 and post().status_code == 200
    assert len(setup["prompts"]) == 1
    # Every request still reads the session as the Student before the cache answers.
    assert setup["reads"].count("/api/v1/learning/live/classes/SEC-7A/session") == 2


def test_a_running_class_or_one_with_nothing_to_recap_asks_nothing(setup):
    setup["session"] = session(status="active")
    assert post().status_code == 409
    setup["session"] = session(transcript=[], quizRounds=[])
    setup["items"] = []
    assert post().status_code == 409
    assert setup["prompts"] == []


def test_a_provider_failure_or_bad_reply_is_503_and_not_cached(setup):
    setup["reply"] = None
    assert post().status_code == 503
    setup["reply"] = json.dumps({**REPLY, "key_points": []})
    assert post().status_code == 503
    setup["reply"] = json.dumps(REPLY)
    assert post().status_code == 200


def test_no_session_another_class_or_bad_ids_are_refused(setup):
    assert post(token=None).status_code == 401
    assert post({**PAYLOAD, "class_id": "SEC-8A"}).status_code == 403
    assert post({**PAYLOAD, "session_id": "../x"}).status_code == 422
