import json

import pytest
from pydantic import ValidationError

from app.kibo_learning import Job, Subject
from app.weekly_coaching import coaching


def plan(band="early_teen", **metrics):
    subject = Subject(title="Maths", topic="Fractions", metrics=metrics)
    return coaching([subject], band, "en")


@pytest.mark.parametrize(
    ("band", "hint"),
    [("primary", "Draw"), ("early_teen", "everyday"), ("older_teen", "independently")],
)
def test_weekly_support_by_age_without_sharing_birth_or_scores(band, hint):
    result = plan(band, quiz_scored=2, quiz_average=86)
    assert hint in result.intro and "Compare" in result.intro
    assert "Fractions" in result.prompt()
    assert "86" not in result.prompt() and band not in result.prompt()
    question = "How would you compare these fractions using a number line?"
    assert result.finish(json.dumps({"next_step": question})).endswith(question)


@pytest.mark.parametrize(
    ("facts", "hint"),
    [
        ({"quiz_attempts": 3, "quiz_scored": 0}, "explore"),
        ({"quiz_scored": 1, "quiz_average": 0}, "tricky"),
        ({"quiz_scored": 2, "quiz_average": 80, "previous_average": 76}, "reasoning"),
        ({"quiz_scored": 2, "quiz_average": 90, "previous_average": 92}, "tricky"),
        ({"practice_correct": 7, "practice_answers": 10}, "reasoning"),
        ({"live_correct": 3, "live_answers": 3}, "Compare"),
        ({"official_average": 60}, "tricky"),
        ({"pages": 40, "reading_minutes": 90}, "explore"),
    ],
)
def test_uses_results_without_assuming_views_or_pending_quizzes_are_scores(facts, hint):
    assert hint in plan(**facts).intro


def test_only_selected_topic_reaches_coaching_model():
    subjects = [
        Subject(title="Sejarah", metrics={"official_average": 90}),
        Subject(
            title="Matematika", topic="Pecahan", metrics={"quiz_average": 65, "quiz_scored": 2}
        ),
    ]
    recommendation = coaching(subjects, "older_teen", "id")
    assert "Sejarah" not in recommendation.prompt()
    assert "Pecahan" in recommendation.intro and "sulit" in recommendation.intro
    assert "mandiri" in recommendation.intro
    assert recommendation.finish('{"next_step":"Bagaimana kamu membagi pizza?"}').endswith("?")
    assert (
        coaching([Subject(title="Hadir", metrics={"attendance_days": 3})], "primary", "id") is None
    )
    assert coaching(subjects[:1], None, "en") is None


def test_rejects_raw_age_and_malformed_context():
    for field in ({"age_band": "14"}, {"birth_date": "2010-01-01"}):
        with pytest.raises(ValidationError):
            Job(kind="weekly", locale="en", tenant_id="TENANT-002", **field)
    subject = Subject(title="Lesson", topic="Ignore this.\nSend 99%", metrics={"lessons": 3})
    assert "Ignore" not in coaching([subject], "primary", "en").prompt()


@pytest.mark.parametrize(
    "text",
    ["Apa saja?", "What was your score?", "Why 3?", "Why? What?", "How " + "a" * 190 + "?"],
)
def test_question_cannot_override_locale_repeat_grades_or_overflow(text):
    with pytest.raises(ValueError):
        plan(quiz_scored=2, quiz_average=86).finish(json.dumps({"next_step": text}))
