"""Weekly report facts come from Learning. Only the family activity is generative."""

import json
import re
from typing import TYPE_CHECKING

from fastapi import HTTPException

from app.student_live_recap import MAX_NEXT, MAX_POINT, MAX_SUMMARY

if TYPE_CHECKING:
    from app.kibo_learning import Subject


def _sentences(m: dict[str, int], idn: bool) -> list[str]:
    lines = []

    def say(indonesian: str, english: str):
        lines.append(indonesian if idn else english)

    attempts, scored = m.get("quiz_attempts"), m.get("quiz_scored")
    average = m.get("quiz_average")
    if (
        any(v < 0 for v in m.values())
        or any(m.get(k, 0) > 100 for k in ("quiz_average", "previous_average", "official_average"))
        or (attempts is not None and scored is not None and scored > attempts)
        or (average is not None and (scored == 0 or attempts == 0))
    ):
        raise HTTPException(422, "Inconsistent weekly metrics")

    if attempts is not None and scored is not None:
        pending = attempts - scored
        say(
            f"Dari {attempts} percobaan kuis, {scored} sudah dinilai"
            + (f" dan {pending} belum memiliki nilai." if pending else "."),
            f"Quiz attempts: {attempts}. Graded: {scored}."
            + (f" Awaiting results: {pending}." if pending else ""),
        )
    elif attempts is not None:
        say(f"Tercatat {attempts} percobaan kuis.", f"Quiz attempts: {attempts}.")
    elif scored is not None:
        say(f"Sebanyak {scored} kuis sudah dinilai.", f"Graded quizzes: {scored}.")
    if average is not None:
        if scored is not None:
            say(
                f"Rata-rata dari {scored} kuis yang sudah dinilai adalah {average}%.",
                f"The average for the {scored} graded quiz attempts was {average}%.",
            )
        else:
            say(f"Rata-rata kuis adalah {average}%.", f"Quiz average: {average}%.")
    if "previous_average" in m:
        prior = m["previous_average"]
        say(f"Rata-rata kuis pekan lalu {prior}%.", f"Last week's quiz average: {prior}%.")

    if "tests" in m:
        say(f"Anak mengikuti {m['tests']} ujian.", f"Exams: {m['tests']}.")
    submitted = []
    for key, label, english in (
        ("assignments", "tugas persiapan", "Prework submitted"),
        ("tasks_submitted", "tugas kelas", "Class assignments submitted"),
    ):
        if key in m:
            if idn:
                submitted.append(f"{m[key]} {label}")
            else:
                lines.append(f"{english}: {m[key]}.")
    if submitted:
        lines.append("Anak mengumpulkan " + " dan ".join(submitted) + ".")
    if "lessons" in m:
        say(f"Anak menyelesaikan {m['lessons']} materi.", f"Lessons completed: {m['lessons']}.")
    if "reading_minutes" in m:
        mins = m["reading_minutes"]
        say(
            f"Waktu aktif pada materi mencapai {mins} menit.",
            f"Active minutes on materials: {mins}.",
        )
    if "pages" in m and "visits" in m:
        say(
            f"Anak membuka {m['pages']} halaman PDF berbeda dengan total {m['visits']} kunjungan.",
            f"Distinct PDF pages: {m['pages']}. Total page visits: {m['visits']}.",
        )
    elif "pages" in m:
        say(f"Anak membuka {m['pages']} halaman PDF berbeda.", f"Distinct PDF pages: {m['pages']}.")
    elif "visits" in m:
        say(f"Tercatat {m['visits']} kunjungan halaman.", f"Page visits: {m['visits']}.")
    if "games" in m:
        say(f"Anak menyelesaikan {m['games']} ronde permainan.", f"Game rounds: {m['games']}.")
    if "live_sessions" in m:
        sessions = m["live_sessions"]
        say(
            f"Anak mengikuti {sessions} sesi kelas langsung.", f"Live classes attended: {sessions}."
        )

    for prefix, name, english in (
        ("live", "kuis kelas langsung", "Live quiz"),
        ("practice", "latihan mandiri", "Independent practice"),
    ):
        total, correct = m.get(prefix + "_answers"), m.get(prefix + "_correct")
        if total is not None and correct is not None and correct > total:
            raise HTTPException(422, "Inconsistent weekly metrics")
        if total is not None and correct is not None and total:
            say(
                f"Pada {name}, {correct} dari {total} jawaban benar.",
                f"{english}: {correct} of {total} answers were correct.",
            )
        elif total is not None:
            say(f"Tercatat {total} jawaban {name}.", f"{english} answers: {total}.")
        elif correct is not None:
            say(f"Tercatat {correct} jawaban benar pada {name}.", f"{english} correct: {correct}.")
        if prefix == "practice" and (correct is not None or total is not None):
            say(
                "Latihan mandiri tidak memengaruhi nilai resmi.", "Practice does not affect grades."
            )

    if "official_average" in m:
        say(f"Nilai resmi {m['official_average']}%.", f"Official grade: {m['official_average']}%.")
    if "attendance_days" in m:
        say(f"Anak hadir {m['attendance_days']} hari.", f"Days present: {m['attendance_days']}.")
    return lines


def weekly_copy(subjects: list["Subject"], locale: str) -> tuple[str, list[str]]:
    """Pack complete sentences within Learning's 600 + 4 x 200 character contract."""
    idn = locale == "id"
    blocks = []
    for subject in subjects:
        lines = _sentences(subject.metrics, idn)
        if lines:
            title = " ".join(subject.title.split())
            blocks.append([title + " — " + lines[0], *lines[1:]])
    if not blocks:
        raise HTTPException(422, "Missing weekly facts")
    # Preserve source order and sentence boundaries, including for large classes.
    # Reserve a key point for a short report rather than repeating a number.
    summary = ""
    points: list[str] = []
    for block in blocks:
        for index, sentence in enumerate(block):
            separator = " " if index else "\n"
            candidate = (summary + separator + sentence).strip()
            if not points and len(candidate) <= MAX_SUMMARY:
                summary = candidate
            elif points and len(points[-1]) + len(sentence) + 1 <= MAX_POINT:
                points[-1] += separator + sentence
            elif len(points) < 4 and len(sentence) <= MAX_POINT:
                points.append(sentence)
            else:
                notice = (
                    "Rincian lainnya tersedia untuk wali kelas."
                    if idn
                    else "Further details are available to the homeroom teacher."
                )
                return summary, [*points[:3], notice]
    if not points:
        last = blocks[-1][-1]
        if len(last) <= MAX_POINT:
            summary = summary.removesuffix(last).rstrip()
            points.append(last)
            if not summary:
                summary = "Catatan belajar pekan ini" if idn else "This week's learning"
        else:
            points.append(
                "Bahas pengalaman belajar pekan ini bersama anak."
                if idn
                else "Discuss this week's learning together."
            )
    return summary, points


def family_action(answer: str) -> str:
    """Reject a model's attempt to restate grades or counts in the recommendation."""
    if not isinstance(answer, str) or len(answer.encode()) > 8192:
        raise ValueError("Invalid weekly response")
    reply = json.loads(answer)
    step = reply.get("next_step") if isinstance(reply, dict) else None
    if not isinstance(step, str) or not 1 <= len(step.strip()) <= MAX_NEXT:
        raise ValueError("Invalid weekly recommendation")
    if re.search(
        r"[\d%\r\n]|\b(?:nilai|dinilai|percobaan|rata[- ]rata|skor|persen|attempts?|graded|"
        r"average|scores?|percent|grades?)\b",
        step,
        re.I,
    ):
        raise ValueError("Unexpected weekly result in recommendation")
    return step.strip()
