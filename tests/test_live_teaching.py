import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import live_teaching as live


def run(monkeypatch, *, role="teacher", revoked=False, stale=False, invalid=False):
    context = {
        "actor": {"id": "host_id", "role": role},
        "role": role,
        "classes": [
            {
                "id": "group_id",
                "students": [{"id": s} for s in ["first", "second", "third", "absent"]],
            }
        ],
    }

    def member(s):
        return f"student:{s}:group_id"

    session = {
        "classId": "group_id",
        "courseId": "course_id",
        "id": "session_id",
        "status": "active",
        "closing": False,
        "participants": [{"role": "teacher", "participantId": "teacher:host_id:group_id"}]
        + [
            {"participantId": member(s), "role": "student", "displayName": "Private Name"}
            for s in ["first", "second", "third", "unlisted"]
        ],
        "hands": [member("third"), member("unlisted")],
        "teaching": {"revision": 7, "progress": []},
        "quizRounds": [
            {
                "id": "round_id",
                "prompt": "Private Question",
                "correct": 1,
                "options": ["A", "B"],
                "closed": False,
                "answers": [
                    {"participantId": member("first"), "option": 0},
                    {"participantId": member("second"), "option": 1},
                ],
            }
        ],
    }

    async def read(settings, auth, path, params=None, **kwargs):
        if path.endswith("/context"):
            return context
        assert params == {"session_id": "session_id"}
        assert path.endswith("/classes/group_id/session")
        return session

    async def complete(self, system, message, **kwargs):
        assert role == "teacher"
        for token in ["Private", "_id", "first", "second", "third", "unlisted", "absent"]:
            assert token not in message
        facts = json.loads(message)
        assert len(facts["response_patterns"]) == 3
        assert facts["recent_class_checks"] == [{"answered": 2, "matched": 1, "closed": False}]
        if revoked:
            context["classes"].clear()
        if stale:
            session["teaching"]["revision"] += 1
        if invalid:
            return '{"group_probe":"invented"}'
        return json.dumps({k: v[0] for k, v in facts["choices"].items()})

    monkeypatch.setattr(live, "learning_data", read)
    monkeypatch.setattr(live.LlmClient, "complete", complete)
    return asyncio.run(
        live.advise(
            SimpleNamespace(ai_provider_base_url="test"),
            "Bearer test",
            live.LiveRequest(class_id="group_id", course_id="course_id", session_id="session_id"),
        )
    )


def test_advice_only_from_current_participants_and_anonymous_patterns(monkeypatch):
    result = run(monkeypatch)
    assert [s["missed"] for s in result["students"]] == [1, 0, 0]
    assert result["students"][-1]["kind"] == "check_in"
    assert result["action"] == "ask_reason"
    assert all("code" not in s for s in result["students"])


@pytest.mark.parametrize(
    "opts,status",
    [
        ({"role": "student"}, 403),
        ({"revoked": True}, 403),
        ({"stale": True}, 409),
        ({"invalid": True}, 503),
    ],
)
def test_fails_closed(monkeypatch, opts, status):
    with pytest.raises(HTTPException) as error:
        run(monkeypatch, **opts)
    assert error.value.status_code == status
