"""Teaching prompts from the current class. Only anonymous response patterns reach inference."""

import asyncio
import json
import time
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.learning_client import learning_data
from app.llm_client import LlmClient
from app.metrics import registry

ID = r"^[A-Za-z0-9_-][A-Za-z0-9_.:-]{0,127}$"
CAPACITY = asyncio.Semaphore(2)


class LiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    class_id: str = Field(pattern=ID)
    course_id: str = Field(pattern=ID)
    session_id: str = Field(pattern=ID)


# The model selects a grounded teaching intervention. The client owns the translated wording.
ALLOWED = {
    "check_in": ["ask_where", "pair_example"],
    "retry": ["contrast", "walkthrough", "pair_example"],
    "probe": ["ask_reason", "contrast", "recheck"],
    "extend": ["transfer", "ask_reason"],
    "group_retry": ["walkthrough", "contrast", "pair_example"],
    "group_probe": ["ask_reason", "recheck", "pair_example"],
    "group_extend": ["transfer", "ask_reason"],
}


def snapshot(context: dict, session: dict, body: LiveRequest) -> dict:
    role = context["role"]
    actor = context["actor"]
    if role not in {"owner", "teacher"} or actor["role"] != role:
        raise HTTPException(403, "Staff required")
    roster = next((c for c in context["classes"] if c["id"] == body.class_id), None)
    if not roster:
        raise HTTPException(403, "Class unavailable")
    who = f"{role}:{actor['id']}:{body.class_id}"
    members = {p["participantId"]: p["role"] for p in session["participants"]}
    if (
        session["id"] != body.session_id
        or session["classId"] != body.class_id
        or session["courseId"] != body.course_id
        or members.get(who) != role
    ):
        raise HTTPException(403, "Session unavailable")
    if session["status"] != "active" or session["closing"]:
        raise HTTPException(409, "Session closed")
    students = {f"student:{s['id']}:{body.class_id}" for s in roster["students"]}
    joined = {p for p in students if members.get(p) == "student"}
    teaching = session["teaching"]
    help_ids = set(session.get("hands", [])) | {
        p["participantId"]
        for p in teaching["progress"]
        if p["state"] == "help" and p["revision"] == teaching["revision"]
    }
    rounds = session["quizRounds"][-5:]
    answers: dict[str, list] = {}
    totals = []
    for row in rounds:
        correct = row["correct"]
        if type(correct) is not int or correct not in range(len(row["options"])):
            raise HTTPException(409, "Incomplete key")
        valid = {
            a["participantId"]: a["option"] == correct
            for a in row["answers"]
            if a["participantId"] in joined and a["option"] in range(len(row["options"]))
        }
        for student, matched in valid.items():
            answers.setdefault(student, []).append((row["id"], matched))
        if valid:
            totals.append((row["id"], len(valid), sum(valid.values()), row["closed"]))
    return {
        "revision": teaching["revision"],
        "help": sorted(joined & help_ids),
        "answers": answers,
        "totals": totals,
    }


async def evidence(
    settings: Settings, auth: Optional[str], body: LiveRequest, school: Optional[str] = None
) -> dict:
    context = await learning_data(
        settings, auth, "/api/v1/learning/context", subject="Teacher", school=school
    )
    if context.get("role") not in {"teacher", "owner"}:
        raise HTTPException(403, "Staff required")
    session = await learning_data(
        settings,
        auth,
        f"/api/v1/learning/live/classes/{body.class_id}/session",
        {"session_id": body.session_id},
        subject="Teacher", school=school,
        max_bytes=4194304,
    )
    try:
        return snapshot(context, session, body)
    except (TypeError, KeyError, ValueError) as exc:
        raise HTTPException(503, "Source unavailable") from exc


def profiles(source: dict) -> tuple[dict, list]:
    """Group by response patterns, including nonresponses only for explicit help."""
    items = []
    patterns = {}
    for student in sorted(set(source["answers"]) | set(source["help"])):
        rows = source["answers"].get(student, [])
        misses = [qid for qid, hit in rows if not hit]
        if student in source["help"]:
            kind = "check_in"
        elif len(misses) >= 2:
            kind = "retry"
        elif not misses and len(rows) >= 2:
            kind = "extend"
        else:
            kind = "probe"
        pattern = "".join("+" if hit else "-" for _, hit in rows)
        # Never send a pseudonym, name or prompt. Students with the same evidence
        # receive the same intervention, without conflating opposite trajectories.
        bucket = (kind, pattern)
        if bucket not in patterns:
            patterns[bucket] = {"code": f"p{len(patterns)}", "count": 0}
        patterns[bucket]["count"] += 1
        items.append(
            {
                "code": patterns[bucket]["code"],
                "participantId": student,
                "kind": kind,
                "rounds": misses or [qid for qid, _ in rows],
                "responded": len(rows),
                "missed": len(misses),
            }
        )
    if len(patterns) <= 8:
        return patterns, items

    # Bound inference by eight profiles even with a different trajectory for
    # every student. Keep the full evidence in the teacher's response. For the
    # model retain the signal (derived from all answers) and latest result.
    compact = {}
    remap = {}
    for (kind, pattern), value in patterns.items():
        key = (kind, pattern[-1:])
        if key not in compact:
            compact[key] = {"code": f"p{len(compact)}", "count": 0}
        compact[key]["count"] += value["count"]
        remap[value["code"]] = compact[key]["code"]
    for item in items:
        item["code"] = remap[item["code"]]
    return compact, items


def _unique_keys(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Conflicting interventions")
    return result


def _interventions(raw: Optional[str], choices: dict) -> dict:
    """Local gateway models can fence JSON even when JSON mode is requested."""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[0].lower() not in {"```json", "```"} or lines[-1] != "```":
            raise ValueError("Invalid intervention format")
        text = "\n".join(lines[1:-1])
    selected = json.loads(text, object_pairs_hook=_unique_keys)
    if not isinstance(selected, dict) or selected.keys() != choices.keys():
        raise ValueError("Incomplete interventions")
    if any(selected[k] not in choices[k] for k in choices):
        raise ValueError("Unsupported intervention")
    return selected


async def _select(client: LlmClient, facts: dict, choices: dict) -> dict:
    # Input arrays encourage small models to echo the evidence rather than select
    # one intervention. Keep the only JSON in the prompt an exact key template.
    message = "\n".join(
        f"{key}: {signal} choose {' or '.join(choices[key])}" for key, signal in facts.items()
    )
    template = json.dumps(dict.fromkeys(choices, "action"), separators=(",", ":"))
    prompt = (
        "Coach a teacher. + correct, - missed, oldest first. check_in means requested help. "
        "Class shows correct/answered. Choose ONE action per row from its options. "
        "Return only JSON mapping each row ID to your chosen action string. "
        "No lists or explanations."
    )
    deadline = time.monotonic() + 18
    for instruction in (prompt + " Required format: " + template, prompt):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        raw = await client.complete(
            instruction,
            message,
            temperature=0,
            max_tokens=24 + 12 * len(choices),
            timeout_seconds=remaining,
            response_format={"type": "json_object"},
            require_complete=True,
            feature="live_teaching",
        )
        try:
            return _interventions(raw, choices)
        except (ValueError, RecursionError):
            # One reformulation, sharing the original deadline. Never send a
            # response back to inference or splice partial answers together.
            if not raw or deadline - time.monotonic() < 5:
                break
    registry.count("live_teaching", "validation_failed")
    raise ValueError("Invalid intervention format")


async def advise(
    settings: Settings, auth: Optional[str], body: LiveRequest, school: Optional[str] = None
) -> dict:
    source = await evidence(settings, auth, body, school)
    patterns, items = profiles(source)
    totals = source["totals"]
    if not items:
        raise HTTPException(409, "No learning evidence")
    group = None
    if totals:
        _, count, correct, _ = totals[-1]
        if count >= 3 and correct * 2 < count:
            group = "group_retry"
        elif count >= 3 and correct == count:
            group = "group_extend"
        else:
            group = "group_probe"
    if settings.ai_provider_base_url is None or CAPACITY.locked():
        raise HTTPException(503, "Advice unavailable")
    facts = {
        value["code"]: f"{kind} answers={pattern or 'none'} count={value['count']}"
        for (kind, pattern), value in patterns.items()
    }
    choices = {value["code"]: ALLOWED[kind] for (kind, _), value in patterns.items()}
    if group:
        facts[group] = " ".join(f"{hits}/{n}" for _, n, hits, _ in totals)
        choices[group] = ALLOWED[group]
    try:
        async with CAPACITY:
            client = LlmClient(settings.for_live_teaching())
            selected = await asyncio.wait_for(_select(client, facts, choices), 18)
    except Exception as exc:
        raise HTTPException(503, "Advice unavailable") from exc
    if await evidence(settings, auth, body, school) != source:
        registry.count("live_teaching", "evidence_changed")
        raise HTTPException(409, "Evidence changed")
    registry.count("live_teaching", "ok")
    for item in items:
        item["action"] = selected[item.pop("code")]
    return {
        "sessionId": body.session_id,
        "classId": body.class_id,
        "revision": source["revision"],
        "generatedAt": int(time.time() * 1000),
        "action": selected[group] if group else None,
        "students": items,
        "rounds": [
            {"id": qid, "responded": n, "matched": hit, "closed": done}
            for qid, n, hit, done in totals
        ],
    }
