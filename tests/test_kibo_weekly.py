import asyncio
import json

import pytest
from fastapi import HTTPException

from app.config import Settings
from app.kibo_learning import Job, Subject, infer
from app.kibo_weekly import family_action, weekly_copy

QUIZ = {"quiz_attempts": 3, "quiz_scored": 2, "quiz_average": 80, "previous_average": 76}


def _text(metrics, locale="id"):
    summary, points = weekly_copy([Subject(title="IPA", metrics=metrics)], locale)
    return "\n".join([summary, *points])


def test_weekly_model_cannot_overwrite_any_of_the_19_measures(monkeypatch):
    activity = "Ajak anak menjelaskan pecahan dengan potongan kertas."

    async def answer(*args, **kwargs):
        assert kwargs["feature"] == "kibo_weekly"
        assert "Rata-rata dari 2 kuis yang sudah dinilai adalah 80%" in kwargs["system_prompt"]
        return json.dumps(
            {
                "summary": "Rata-rata 80 dari 3 percobaan.",
                "key_points": ["Tugas 2 dari 1."],
                "next_step": activity,
            }
        )

    monkeypatch.setattr("app.kibo_learning.LlmClient.complete", answer)
    monkeypatch.setattr(Settings, "feature_configured", lambda *_: True)
    monkeypatch.setattr(Settings, "for_discovery", lambda self: self)
    facts = dict(
        QUIZ,
        tests=1,
        assignments=2,
        tasks_submitted=1,
        reading_minutes=40,
        pages=4,
        visits=6,
        games=2,
        live_sessions=1,
        live_answers=4,
        live_correct=3,
        practice_answers=10,
        practice_correct=8,
    )
    job = Job(
        kind="weekly",
        tenant_id="TENANT-001",
        locale="id",
        subjects=[
            Subject(title="Matematika", metrics=facts),
            Subject(title="Bacaan", metrics={"lessons": 3}),
            Subject(title="Matematika", metrics={"official_average": 85}),
            Subject(title="Kehadiran", metrics={"attendance_days": 5}),
        ],
    )
    result = asyncio.run(infer(Settings(), job))
    assert result["nextStep"] == activity
    text = "\n".join([result["summary"], *result["keyPoints"]])
    assert "80 dari 3" not in text and "2 dari 1" not in text
    for phrase in (
        "Dari 3 percobaan kuis, 2 sudah dinilai dan 1 belum memiliki nilai.",
        "Rata-rata dari 2 kuis yang sudah dinilai adalah 80%.",
        "Rata-rata kuis pekan lalu 76%.",
        "1 ujian",
        "2 tugas persiapan dan 1 tugas kelas",
        "40 menit",
        "4 halaman PDF berbeda dengan total 6 kunjungan",
        "2 ronde permainan",
        "1 sesi kelas langsung",
        "kuis kelas langsung, 3 dari 4 jawaban benar",
        "latihan mandiri, 8 dari 10 jawaban benar",
        "menyelesaikan 3 materi",
        "Nilai resmi 85%",
        "hadir 5 hari",
    ):
        assert phrase in text


def test_quiz_counts_never_replace_missing_evidence():
    attempts = _text({"quiz_attempts": 4})
    assert "4 percobaan" in attempts and "dinilai" not in attempts and "%" not in attempts
    pending = _text({"quiz_attempts": 4, "quiz_scored": 0})
    assert "0 sudah dinilai dan 4 belum memiliki nilai" in pending and "%" not in pending
    old = _text({"quiz_scored": 2, "quiz_average": 0})
    assert "0%" in old and "percobaan" not in old and "pekan lalu" not in old
    complete = _text(dict(QUIZ, quiz_attempts=2))
    assert "belum" not in complete and "dari 2 kuis" in complete
    assert "80%" in _text({"quiz_average": 80})
    assert "3 graded" not in _text(QUIZ, "en")
    assert "2 graded quiz attempts" in _text(QUIZ, "en")
    assert "4 halaman" not in _text({"visits": 4})


@pytest.mark.parametrize(
    "metrics",
    [
        {"quiz_attempts": 2, "quiz_scored": 3},
        {"quiz_scored": 0, "quiz_average": 50},
        {"quiz_average": 101},
        {"quiz_attempts": -1},
        {"live_correct": 2, "live_answers": 1},
        {},
    ],
)
def test_inconsistent_facts_do_not_reach_the_model(metrics):
    with pytest.raises(HTTPException) as exc:
        _text(metrics)
    assert exc.value.status_code == 422


@pytest.mark.parametrize(
    "step",
    [
        "Rata-rata dari tiga kuis",
        "Ajak bahas 80%",
        "Three graded quizzes",
        "",
        "x" * 251,
        "Ajak anak.\nDua kuis.",
    ],
)
def test_model_cannot_reintroduce_a_result_in_the_action(step):
    with pytest.raises(ValueError):
        family_action(json.dumps({"next_step": step}))


def test_two_subjects_do_not_share_the_denominator_and_large_reports_are_bounded():
    subjects = [
        Subject(title="IPA", metrics=QUIZ),
        Subject(title="IPS", metrics={"quiz_attempts": 8, "quiz_scored": 5, "quiz_average": 60}),
    ]
    text, points = weekly_copy(subjects, "id")
    assert "IPA — Dari 3" in text and "IPS — Dari 8" in text
    assert "5 kuis yang sudah dinilai adalah 60%" in "\n".join([text, *points])
    summary, points = weekly_copy(subjects * 50, "id")
    assert 0 < len(summary) <= 600 and 1 <= len(points) <= 4
    assert all(0 < len(p) <= 200 for p in points)
    assert points[-1].startswith("Rincian lainnya")


def test_oversized_provider_reply_rejected_even_if_action_fits():
    with pytest.raises(ValueError):
        family_action(json.dumps({"next_step": "Ajak anak membaca.", "summary": "x" * 8192}))
