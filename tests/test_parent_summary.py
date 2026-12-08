import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import main
from app import parent_summary as summary
from app.config import Settings

T = lambda en, id_=None: {"en": en, "id": id_ or en}  # noqa: E731


def profile(scored=2, live_attended=2):
    return {
        "student": {"id": "STU-1", "name": "Aisha Rahma", "class_id": "7A"},
        "period": {"days": 120, "semester": True},
        "activity_available": True,
        "subjects": [
            {
                "course_id": "sci",
                "title": T("Science", "IPA"),
                "quadrant": "needs_attention",
                "basis": "class",
                "first_try_pct": 62.5,
                "scored_first_tries": scored,
                "achievement_rank": 12,
                "interest_events": 30,
                "interest_minutes": 45,
                "interest_rank": 80,
                "growth_pts": 15.0,
                "live": {
                    "held": 3,
                    "attended": live_attended,
                    "quiz_answered": 4,
                    "quiz_correct": 3,
                },
            },
            {
                "course_id": "art",
                "title": T("Art", "Seni"),
                "quadrant": None,
                "basis": "defaults",
                "first_try_pct": None,
                "scored_first_tries": 0,
                "achievement_rank": None,
                "interest_events": 0,
                "interest_minutes": 0,
                "interest_rank": None,
                "growth_pts": None,
                "live": None,
            },
        ],
    }


@pytest.fixture
def setup(monkeypatch):
    summary._cache.clear()
    state = {"data": profile(), "reply": None, "prompts": [], "reads": []}

    async def data(settings, authorization, path, params=None, subject="Student"):
        if authorization != "Bearer teacher":
            raise HTTPException(401, "Teacher session required")
        state["reads"].append((path, dict(params or {})))
        return state["data"]

    async def complete(self, **kwargs):
        state["prompts"].append(kwargs)
        return state["reply"]

    async def entitled(settings, authorization):
        return None

    monkeypatch.setattr(summary, "learning_data", data)
    monkeypatch.setattr(summary.LlmClient, "complete", complete)
    monkeypatch.setattr(main.entitlements, "require_for_learning_caller", entitled)
    settings = Settings(
        selection_provider_base_url="https://llm.example.test",
        selection_provider_api_key="k",
        selection_model="gpt-test",
    )
    main.app.dependency_overrides[main.get_settings] = lambda: settings
    yield state
    main.app.dependency_overrides.clear()


def post(payload, token="Bearer teacher"):
    return TestClient(main.app).post(
        "/api/ai/v1/teacher/parent-summary-draft", json=payload, headers={"Authorization": token}
    )


REQ = {"class_id": "7A", "student": "STU-1", "locale": "id"}
DRAFT = (
    "Bapak/Ibu, semester ini Ananda rajin mengikuti kelas live IPA.\n\n"
    "Latihan berikutnya: kuis bab IPA.\n\nDi rumah, ajak Ananda menceritakan satu percobaan."
)


def test_the_draft_reads_the_homeroom_profile_without_names_ranks_or_labels(setup):
    setup["reply"] = json.dumps({"draft": DRAFT})
    r = post(REQ)
    assert r.status_code == 200, r.text
    body = r.json()
    assert setup["reads"] == [
        ("/api/v1/learning/insight/classes/7A/students/STU-1/profile", {"days": "semester"})
    ]
    prompt = setup["prompts"][0]["system_prompt"]
    for hidden in ("Aisha", "STU-1", "needs_attention", "rank", "80", "Seni"):
        assert hidden not in prompt.split("Facts (JSON):")[1], hidden
    assert '"subject": "IPA"' in prompt and '"live_classes_attended": 2' in prompt
    assert body["draft"] == DRAFT and body["facts_read"] == 1 and body["cached"] is False
    assert post(REQ).json()["cached"] is True and len(setup["prompts"]) == 1


def test_too_little_evidence_gets_no_draft(setup):
    setup["data"] = profile(scored=0, live_attended=0)
    setup["data"]["subjects"][0]["interest_minutes"] = 0
    assert post(REQ).status_code == 409
    assert setup["prompts"] == []


def test_a_bad_answer_is_503_and_bad_input_422(setup):
    setup["reply"] = json.dumps({"draft": "too short"})
    assert post(REQ).status_code == 503
    assert post(REQ, token="").status_code == 401
    assert post({**REQ, "days": 7}).status_code == 422
    assert post({**REQ, "student": "../x"}).status_code == 422
