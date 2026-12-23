import asyncio
import json
from itertools import product

import pytest
from fastapi import HTTPException

from app import live_teaching as live
from app.config import Settings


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
        assert message.splitlines() == [
            "p0: probe answers=- count=1 choose ask_reason or contrast or recheck",
            "p1: probe answers=+ count=1 choose ask_reason or contrast or recheck",
            "p2: check_in answers=none count=1 choose ask_where or pair_example",
            "group_probe: 1/2 choose ask_reason or recheck or pair_example",
        ]
        assert 0 < kwargs["timeout_seconds"] <= 18
        assert kwargs["require_complete"]
        if revoked:
            context["classes"].clear()
        if stale:
            session["teaching"]["revision"] += 1
        if invalid:
            return '{"group_probe":"invented"}'
        return json.dumps({
            "p0": "recheck", "p1": "contrast", "p2": "pair_example", "group_probe": "pair_example"
        })

    monkeypatch.setattr(live, "learning_data", read)
    monkeypatch.setattr(live.LlmClient, "complete", complete)
    return asyncio.run(
        live.advise(
            Settings(_env_file=None, ai_provider_base_url="https://gateway.test/v1"),
            "Bearer test",
            live.LiveRequest(class_id="group_id", course_id="course_id", session_id="session_id"),
        )
    )


def test_advice_only_from_current_participants_and_anonymous_patterns(monkeypatch):
    result = run(monkeypatch)
    assert [s["missed"] for s in result["students"]] == [1, 0, 0]
    assert result["students"][-1]["kind"] == "check_in"
    assert result["action"] == "pair_example"
    assert result["students"][0]["action"] == "recheck"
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


def test_large_class_limits_inference_without_losing_individual_evidence():
    trajectories = list(product([False, True], repeat=5))
    answers = {
        str(i): [(f"r{j}", hit) for j, hit in enumerate(row)]
        for i, row in enumerate(trajectories)
    }
    answers.update({"help1": [("r0", True)], "help2": [("r0", False)]})
    source = {"answers": answers, "help": ["help0", "help1", "help2"]}
    patterns, items = live.profiles(source)
    assert len(patterns) == 8
    assert len(items) == sum(v["count"] for v in patterns.values()) == 35
    for item in items:
        rows = answers.get(item["participantId"], [])
        assert item["missed"] == sum(not hit for _, hit in rows)
        assert item["responded"] == len(rows)
        last = ("+" if rows[-1][1] else "-") if rows else ""
        assert item["code"] == patterns[(item["kind"], last)]["code"]


@pytest.mark.parametrize(
    "url,model,protocol",
    [
        ("https://ai-gateway.ai-platform.other.test/v1", "qwen3:4b", "openai_compatible"),
        ("https://ai-gateway.ai-platform/v1", "other", "openai_compatible"),
        ("https://ai-gateway.ai-platform/v1", "qwen3:4b", "ollama_native"),
        ("https://ai-gateway.ai-platform/custom", "qwen3:4b", "openai_compatible"),
    ],
)
def test_unrelated_provider_settings_are_unchanged(url, model, protocol):
    settings = Settings(
        _env_file=None, ai_provider_base_url=url, ai_provider_protocol=protocol, ai_model=model
    )
    assert settings.for_live_teaching() is settings


@pytest.mark.parametrize(
    "kind,signal,group",
    [
        ("check_in", "none", None),
        ("check_in", "+", "1/1"),
        ("probe", "-", "0/1"),
    ],
)
def test_short_live_prompts_and_one_strict_retry(monkeypatch, kind, signal, group):
    facts = {"p0": f"{kind} answers={signal} count=1"}
    choices = {"p0": live.ALLOWED[kind]}
    if group:
        facts["group_probe"] = group
        choices["group_probe"] = live.ALLOWED["group_probe"]
    result = {key: options[-1] for key, options in choices.items()}
    calls = []

    async def complete(self, instruction, message, **kwargs):
        calls.append(kwargs["timeout_seconds"])
        assert message.splitlines()[0] == f"p0: {facts['p0']} choose {' or '.join(choices['p0'])}"
        if group:
            assert message.splitlines()[1].startswith(f"group_probe: {group} choose ")
        assert "[" not in message
        if len(calls) == 1:
            template = instruction.split("Required format: ")[1]
            assert json.loads(template) == dict.fromkeys(choices, "action")
            return json.dumps({"p0": [kind, signal, 1, choices["p0"]]})
        assert "Required format" not in instruction
        return json.dumps(result)

    monkeypatch.setattr(live.LlmClient, "complete", complete)
    client = live.LlmClient(Settings(_env_file=None))
    assert asyncio.run(live._select(client, facts, choices)) == result
    assert len(calls) == 2 and 0 < calls[1] <= calls[0] <= 18
