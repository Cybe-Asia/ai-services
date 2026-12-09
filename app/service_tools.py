import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Any, Optional
from urllib.parse import urlencode
from uuid import uuid4
from xml.sax.saxutils import escape as xml_escape
from zipfile import ZIP_DEFLATED, ZipFile
from zoneinfo import ZoneInfo

import httpx

from app.config import Settings
from app.llm_client import LlmClient
from app.schemas import ActorRole, ChatRequest, SourceRef, ToolCallRef

INTENT_NONE = "none"
INTENT_ADMISSION_EOI_COUNT = "admission_eoi_count"
INTENT_ADMISSION_LEADS_LIST = "admission_leads_list"
INTENT_ADMISSION_LEAD_DETAIL = "admission_lead_detail"
INTENT_ADMISSION_LEAD_CHILD_COUNT = "admission_lead_child_count"
INTENT_ADMISSION_LEAD_STUDENTS_LIST = "admission_lead_students_list"
INTENT_ADMISSION_APPOINTMENTS_LIST = "admission_appointments_list"
INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT = "admission_paid_leads_without_appointment"
INTENT_ADMISSION_FUNNEL = "admission_funnel"
INTENT_ADMISSION_STUCK_LEADS = "admission_stuck_leads"
INTENT_PAYMENT_REVIEW_COUNT = "payment_review_count"
INTENT_PAYMENT_REVIEW_LIST = "payment_review_list"
INTENT_PAYMENT_REVIEW_DETAIL = "payment_review_detail"
INTENT_PAYMENT_APPLICATION_FEE = "payment_application_fee_quote"
INTENT_ADMISSIONS_PAYMENTS_REPORT = "admissions_payments_report"
INTENT_OPERATIONS_BRIEF = "operations_brief"
INTENT_CURRENT_DATE = "current_date"
PAYMENT_STATUSES = {"pending_verification", "paid", "rejected", "underpaid"}
DEFAULT_SCHOOL_CODES = ("IIHS", "IISS", "IIBS")
REPORT_EXPORT_FORMATS = {"xlsx", "pdf", "docx", "md"}
DEFAULT_REPORT_EXPORT_FORMATS = ("xlsx", "pdf", "docx", "md")
REPORT_EXPORT_LIMIT = 500
REPORT_PREVIEW_LIMIT = 5
OPENXML_CONTENT_TYPES_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
OPENXML_PACKAGE_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
OPENXML_OFFICE_RELS_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
OPENXML_RELS_CONTENT_TYPE = "application/vnd.openxmlformats-package.relationships+xml"
XLSX_WORKBOOK_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
)
XLSX_WORKSHEET_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
)
DOCX_DOCUMENT_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)
SCHOOL_TIME_ZONE = ZoneInfo("Asia/Jakarta")
THREAD_CONTEXT_METADATA_KEY = "threadContext"
THREAD_CONTEXT_VERSION = 1
THREAD_CONTEXT_MAX_TOOLS = 10
THREAD_CONTEXT_MAX_AUDIT_EVENTS = 50
ID_MONTH_NAMES = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}
ID_WEEKDAY_NAMES = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}
EN_WEEKDAY_NAMES = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}
MONTH_ALIASES = {
    "jan": 1,
    "januari": 1,
    "january": 1,
    "feb": 2,
    "februari": 2,
    "february": 2,
    "mar": 3,
    "maret": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "mei": 5,
    "may": 5,
    "jun": 6,
    "juni": 6,
    "june": 6,
    "jul": 7,
    "juli": 7,
    "july": 7,
    "agu": 8,
    "agustus": 8,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "okt": 10,
    "oktober": 10,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "des": 12,
    "desember": 12,
    "dec": 12,
    "december": 12,
}


@dataclass
class ToolAnswer:
    answer: str
    sources: list[SourceRef]
    tool_calls: list[ToolCallRef]


@dataclass(frozen=True)
class ToolIntent:
    name: str
    payment_status: Optional[str] = None


@dataclass(frozen=True)
class DateRange:
    start: datetime
    end: datetime
    label: str


@dataclass(frozen=True)
class ReportRequest:
    date_range: Optional[DateRange]
    language: str = "id"
    payment_status: Optional[str] = None
    school: str = ""
    search: str = ""
    limit: int = REPORT_EXPORT_LIMIT


@dataclass(frozen=True)
class AdmissionsPaymentsReport:
    request: ReportRequest
    lead_rows: list[dict[str, Any]]
    lead_total: int
    payment_rows: list[dict[str, Any]]
    payment_total: int
    generated_at: datetime


@dataclass(frozen=True)
class ReportFile:
    filename: str
    media_type: str
    body: bytes


def build_thread_context(
    payload: ChatRequest,
    response: Any,
    previous_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build compact routing memory for a server-side AI thread.

    The context is deliberately non-authoritative: it only helps choose the
    next safe tool. Admission/payment facts still come from owning services.
    """

    context = dict(previous_context) if isinstance(previous_context, dict) else {}
    context["version"] = THREAD_CONTEXT_VERSION

    ok_tools = [
        tool.name
        for tool in getattr(response, "tool_calls", [])
        if isinstance(getattr(tool, "name", None), str) and getattr(tool, "status", None) == "ok"
    ]
    if ok_tools:
        context["lastOkTool"] = ok_tools[-1]
        context["recentOkTools"] = _dedupe_recent_tools(
            _context_recent_ok_tools(context) + ok_tools,
        )

    lowered = payload.message.casefold()
    date_range = None
    if _asks_for_all_time(lowered):
        context.pop("lastDateRange", None)
    else:
        date_range = _date_range_from_message(lowered)
        if date_range is not None:
            context["lastDateRange"] = _serialize_date_range(date_range)

    payment_status = _explicit_payment_status_from_message(lowered)
    if payment_status is not None:
        context["lastPaymentStatus"] = payment_status

    lead_query = _lead_search_query_from_message(lowered)
    if not lead_query:
        lead_query = _lead_search_query_from_assistant(str(getattr(response, "answer", "") or ""))
    if lead_query:
        context["lastLeadQuery"] = lead_query[:128]

    if any(tool in _reportable_tool_names() for tool in ok_tools):
        context["reportable"] = True

    audit_date_range = date_range
    if (
        audit_date_range is None
        and not _asks_for_all_time(lowered)
        and "report.admissions_payments" in ok_tools
    ):
        audit_date_range = _date_range_from_recent_history(payload)
    audit_events = _audit_events_for_response(payload, response, audit_date_range)
    if audit_events:
        context["auditEvents"] = _compact_audit_events(
            _context_audit_events(context) + audit_events,
        )

    return _compact_thread_context(context)


async def answer_from_school_tools(
    payload: ChatRequest,
    settings: Settings,
    authorization: Optional[str],
) -> Optional[ToolAnswer]:
    lowered = payload.message.casefold()
    language = _answer_language(payload, lowered)
    if (
        payload.actor_role in {ActorRole.owner, ActorRole.admin}
        and payload.metadata.get("skipContextTranslation") is not True
        and _asks_for_context_translation(lowered)
    ):
        translated = await _context_translation_answer(
            payload,
            settings,
            authorization,
            lowered,
        )
        if translated is not None:
            return translated

    if payload.actor_role in {ActorRole.owner, ActorRole.admin} and _asks_for_operations_brief(
        lowered
    ):
        return await _operations_brief_answer(settings, authorization, lowered, language)

    deterministic_intent = _deterministic_tool_intent(lowered)
    if deterministic_intent.name == INTENT_CURRENT_DATE:
        return _current_date_answer(language)

    if payload.actor_role not in {ActorRole.owner, ActorRole.admin}:
        return None

    date_range = _date_range_from_message(lowered)
    intent = deterministic_intent
    if intent.name == INTENT_NONE:
        intent = _contextual_tool_intent(payload, lowered, date_range)
    if intent.name == INTENT_NONE:
        intent = await _classify_tool_intent(payload.message, settings)

    if intent.name == INTENT_OPERATIONS_BRIEF:
        return await _operations_brief_answer(settings, authorization, lowered, language)
    if intent.name == INTENT_ADMISSIONS_PAYMENTS_REPORT:
        return await _admissions_payments_report_answer(
            settings,
            authorization,
            payload,
            lowered,
            language,
        )
    if intent.name == INTENT_ADMISSION_EOI_COUNT:
        return await _admission_eoi_count(settings, authorization, date_range, language)
    if intent.name == INTENT_ADMISSION_LEADS_LIST:
        return await _admission_leads_list(
            settings,
            authorization,
            _lead_list_date_range(payload, lowered, date_range),
            language,
        )
    if intent.name == INTENT_ADMISSION_LEAD_DETAIL:
        return await _admission_lead_detail(settings, authorization, payload, lowered, language)
    if intent.name == INTENT_ADMISSION_LEAD_CHILD_COUNT:
        return await _admission_lead_child_count(
            settings,
            authorization,
            payload,
            lowered,
            language,
        )
    if intent.name == INTENT_ADMISSION_LEAD_STUDENTS_LIST:
        return await _admission_lead_students_list(
            settings,
            authorization,
            payload,
            lowered,
            language,
        )
    if intent.name == INTENT_ADMISSION_APPOINTMENTS_LIST:
        return await _admission_appointments_list(settings, authorization, date_range, language)
    if intent.name == INTENT_ADMISSION_FUNNEL:
        return await _admission_funnel_answer(settings, authorization, language)
    if intent.name == INTENT_ADMISSION_STUCK_LEADS:
        return await _admission_stuck_leads_answer(settings, authorization, language)
    if intent.name == INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT:
        return await _admission_paid_leads_without_appointment(
            settings,
            authorization,
            date_range,
            language,
        )
    if intent.name == INTENT_PAYMENT_REVIEW_COUNT:
        return await _payment_review_count(
            settings,
            authorization,
            lowered,
            date_range,
            intent.payment_status,
            language,
        )
    if intent.name == INTENT_PAYMENT_REVIEW_LIST:
        return await _payment_review_list(
            settings,
            authorization,
            payload,
            lowered,
            date_range,
            intent.payment_status,
            language,
        )
    if intent.name == INTENT_PAYMENT_REVIEW_DETAIL:
        return await _payment_review_detail(
            settings,
            authorization,
            payload,
            lowered,
            date_range,
            intent.payment_status,
            language,
        )
    if intent.name == INTENT_PAYMENT_APPLICATION_FEE:
        return await _payment_application_fee_quote(settings, authorization, lowered, language)
    if intent.name == INTENT_CURRENT_DATE:
        return _current_date_answer(language)
    return None


def _deterministic_tool_intent(message: str) -> ToolIntent:
    if _asks_for_operations_brief(message):
        return ToolIntent(INTENT_OPERATIONS_BRIEF)
    if _asks_for_admissions_payments_report(message):
        return ToolIntent(INTENT_ADMISSIONS_PAYMENTS_REPORT)
    if _asks_for_stuck_leads(message):
        return ToolIntent(INTENT_ADMISSION_STUCK_LEADS)
    if _asks_for_admission_funnel(message):
        return ToolIntent(INTENT_ADMISSION_FUNNEL)
    if _asks_for_lead_child_count(message):
        return ToolIntent(INTENT_ADMISSION_LEAD_CHILD_COUNT)
    if _asks_for_lead_child_identity(message):
        return ToolIntent(INTENT_ADMISSION_LEAD_STUDENTS_LIST)
    if _asks_for_payment_application_fee(message):
        return ToolIntent(INTENT_PAYMENT_APPLICATION_FEE)
    if _asks_for_paid_leads_without_appointment(message):
        return ToolIntent(INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT)
    if _asks_for_appointment_list(message):
        return ToolIntent(INTENT_ADMISSION_APPOINTMENTS_LIST)
    if _asks_for_payment_review_detail(message):
        return ToolIntent(INTENT_PAYMENT_REVIEW_DETAIL, _payment_status_from_message(message))
    if _asks_for_payment_review_list(message):
        return ToolIntent(INTENT_PAYMENT_REVIEW_LIST, _payment_status_from_message(message))
    if _asks_for_eoi_count(message):
        return ToolIntent(INTENT_ADMISSION_EOI_COUNT)
    if _asks_for_admission_lead_identity(message):
        return ToolIntent(INTENT_ADMISSION_LEADS_LIST)
    if _asks_for_payment_review_count(message):
        return ToolIntent(INTENT_PAYMENT_REVIEW_COUNT, _payment_status_from_message(message))
    if _asks_for_current_date(message):
        return ToolIntent(INTENT_CURRENT_DATE)
    return ToolIntent(INTENT_NONE)


def _contextual_tool_intent(
    payload: ChatRequest,
    lowered_message: str,
    date_range: Optional[DateRange],
) -> ToolIntent:
    context = _thread_context(payload)
    if date_range is not None and _asks_for_contextual_period_followup(lowered_message):
        last_tool = _last_ok_tool_call(payload)
        if last_tool == "admission.admin_leads_list":
            return ToolIntent(INTENT_ADMISSION_LEADS_LIST)
        if last_tool == "admission.admin_leads_count":
            return ToolIntent(INTENT_ADMISSION_EOI_COUNT)
        if last_tool == "payment.admin_review_count":
            return ToolIntent(
                INTENT_PAYMENT_REVIEW_COUNT,
                _payment_status_from_message(lowered_message),
            )
        if last_tool == "payment.admin_reviews_list":
            return ToolIntent(
                INTENT_PAYMENT_REVIEW_LIST,
                _payment_status_from_message(lowered_message),
            )

    if _asks_for_contextual_report_export(lowered_message) and _history_has_reportable_tool_call(
        payload
    ):
        return ToolIntent(INTENT_ADMISSIONS_PAYMENTS_REPORT)

    if _asks_for_contextual_payment_review_detail(lowered_message) and (
        _history_has_tool_call(payload, "payment.admin_reviews_list")
        or _history_has_tool_call(payload, "payment.admin_review_detail")
        or _history_has_tool_call(payload, "report.admissions_payments")
    ):
        return ToolIntent(
            INTENT_PAYMENT_REVIEW_DETAIL,
            _contextual_payment_status(payload, lowered_message),
        )

    if _asks_for_contextual_payment_review_list(lowered_message) and (
        _history_has_tool_call(payload, "payment.admin_review_count")
        or _history_has_tool_call(payload, "payment.admin_reviews_list")
        or _history_has_tool_call(payload, "report.admissions_payments")
    ):
        return ToolIntent(
            INTENT_PAYMENT_REVIEW_LIST,
            _contextual_payment_status(payload, lowered_message),
        )

    if _asks_for_contextual_lead_child_identity(lowered_message) and _history_has_tool_call(
        payload,
        "admission.admin_lead_child_count",
    ):
        return ToolIntent(INTENT_ADMISSION_LEAD_STUDENTS_LIST)
    if _asks_for_contextual_lead_detail(lowered_message):
        if isinstance(context.get("lastLeadQuery"), str) and context["lastLeadQuery"].strip():
            return ToolIntent(INTENT_ADMISSION_LEAD_DETAIL)
        if (
            _history_has_tool_call(payload, "admission.admin_leads_list")
            or _history_has_tool_call(payload, "admission.admin_lead_child_count")
            or _history_has_tool_call(payload, "admission.admin_lead_students_list")
            or _history_has_tool_call(payload, "admission.admin_lead_detail")
            or _history_has_tool_call(payload, "admission.admin_leads_count")
        ):
            return ToolIntent(INTENT_ADMISSION_LEAD_DETAIL)

    if _asks_for_contextual_lead_identity(lowered_message) and (
        _history_has_tool_call(payload, "admission.admin_leads_count")
        or _history_has_tool_call(payload, "admission.admin_leads_list")
    ):
        return ToolIntent(INTENT_ADMISSION_LEADS_LIST)
    return ToolIntent(INTENT_NONE)


def tool_intent_system_prompt() -> str:
    """Admin assist intent classification; shared with the offline evaluation runner."""
    return (
        "Return JSON only. Classify Digital Schools admin questions into tool intent. "
        "If user asks count/total/jumlah/berapa of calon keluarga, families, applicants, "
        "registrations, leads, EOI, or registered emails, use admission_eoi_count. "
        "If user asks how many children/students a specific lead or EOI parent registered, "
        "use admission_lead_child_count. "
        "If user asks who/name/list of children/students for a specific lead, "
        "use admission_lead_students_list. "
        "If user asks count of transactions, finance checks, payments, invoices, or manual "
        "transfers, use payment_review_count. "
        "If user asks who/list/detail of transactions, payments, invoices, manual transfers, "
        "or payment proofs, use payment_review_list. "
        "If user asks appointment, schedule, calendar, booking, interview, consultation, "
        "campus tour, or staff availability lists, use admission_appointments_list. "
        "If user asks paid leads or paid EOIs without an appointment/booking/schedule, "
        "use admission_paid_leads_without_appointment. "
        "If user asks the funnel, pipeline, per-step/per-tahap breakdown of leads, or how many "
        "leads sit at each step (tahap) of pendaftaran, use admission_funnel. "
        "If user asks which or how many leads are stuck, stalled, macet, or not moving "
        "between steps, use admission_stuck_leads. "
        "If user asks full details of a specific payment row, use payment_review_detail. "
        "If user asks to report/export/download/show EOI together with payment data, "
        "use admissions_payments_report. "
        "If user asks for daily brief, owner summary, operations summary, priorities, "
        "or what to focus on today, use operations_brief. "
        "If user asks admission/application price, biaya pendaftaran, fee, tariff, or cost, "
        "use payment_application_fee_quote. Otherwise use none. "
        'Example: "berapa calon keluarga masuk?" => {"intent":"admission_eoi_count"}. '
        'Example: "Arief Nugraha di EOI daftarin berapa anak?" => '
        '{"intent":"admission_lead_child_count"}. '
        'Example: "berapa transaksi yang masih perlu dicek finance?" => '
        '{"intent":"payment_review_count","paymentStatus":"pending_verification"}. '
        'Example: "which paid leads have no appointment booked?" => '
        '{"intent":"admission_paid_leads_without_appointment"}. '
        'Example: "gimana funnel lead sekarang?" => {"intent":"admission_funnel"}. '
        'Example: "lead mana yang macet di step pembayaran?" => '
        '{"intent":"admission_stuck_leads"}. '
        'Example: "jadwal appointment hari ini" => {"intent":"admission_appointments_list"}. '
        'Example: "export EOI and payment this month" => '
        '{"intent":"admissions_payments_report"}. '
        'Example: "briefing owner hari ini" => {"intent":"operations_brief"}. '
        'Example: "berapa harga admissions?" => {"intent":"payment_application_fee_quote"}.'
    )


async def _classify_tool_intent(message: str, settings: Settings) -> ToolIntent:
    scoped = settings.for_feature("chat")
    if scoped.ai_provider_base_url is None:
        return ToolIntent(INTENT_NONE)

    try:
        raw_intent = await LlmClient(scoped).complete(
            system_prompt=tool_intent_system_prompt(),
            user_message=message,
            temperature=0.0,
            max_tokens=32,
            timeout_seconds=min(60.0, scoped.request_timeout_seconds * 2),
            response_format={"type": "json_object"},
            feature="chat_intent",
        )
    except Exception:
        return ToolIntent(INTENT_NONE)

    return _parse_tool_intent(raw_intent)


def _parse_tool_intent(raw_intent: Optional[str]) -> ToolIntent:
    if not raw_intent:
        return ToolIntent(INTENT_NONE)

    start = raw_intent.find("{")
    end = raw_intent.rfind("}")
    if start < 0 or end <= start:
        return ToolIntent(INTENT_NONE)

    try:
        body = json.loads(raw_intent[start : end + 1])
    except json.JSONDecodeError:
        return ToolIntent(INTENT_NONE)

    if not isinstance(body, dict):
        return ToolIntent(INTENT_NONE)

    intent = _normalize_intent(body.get("intent"))
    if intent == INTENT_ADMISSION_EOI_COUNT:
        return ToolIntent(INTENT_ADMISSION_EOI_COUNT)
    if intent == INTENT_ADMISSION_LEADS_LIST:
        return ToolIntent(INTENT_ADMISSION_LEADS_LIST)
    if intent == INTENT_ADMISSION_LEAD_DETAIL:
        return ToolIntent(INTENT_ADMISSION_LEAD_DETAIL)
    if intent == INTENT_ADMISSION_LEAD_CHILD_COUNT:
        return ToolIntent(INTENT_ADMISSION_LEAD_CHILD_COUNT)
    if intent == INTENT_ADMISSION_LEAD_STUDENTS_LIST:
        return ToolIntent(INTENT_ADMISSION_LEAD_STUDENTS_LIST)
    if intent == INTENT_ADMISSION_APPOINTMENTS_LIST:
        return ToolIntent(INTENT_ADMISSION_APPOINTMENTS_LIST)
    if intent in (INTENT_ADMISSION_FUNNEL, INTENT_ADMISSION_STUCK_LEADS):
        return ToolIntent(intent)
    if intent == INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT:
        return ToolIntent(INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT)
    if intent == INTENT_PAYMENT_REVIEW_COUNT:
        payment_status = _normalize_payment_status(
            body.get("paymentStatus") or body.get("payment_status") or body.get("status")
        )
        return ToolIntent(INTENT_PAYMENT_REVIEW_COUNT, payment_status)
    if intent == INTENT_PAYMENT_REVIEW_LIST:
        payment_status = _normalize_payment_status(
            body.get("paymentStatus") or body.get("payment_status") or body.get("status")
        )
        return ToolIntent(INTENT_PAYMENT_REVIEW_LIST, payment_status)
    if intent == INTENT_PAYMENT_REVIEW_DETAIL:
        payment_status = _normalize_payment_status(
            body.get("paymentStatus") or body.get("payment_status") or body.get("status")
        )
        return ToolIntent(INTENT_PAYMENT_REVIEW_DETAIL, payment_status)
    if intent == INTENT_PAYMENT_APPLICATION_FEE:
        return ToolIntent(INTENT_PAYMENT_APPLICATION_FEE)
    if intent == INTENT_ADMISSIONS_PAYMENTS_REPORT:
        return ToolIntent(INTENT_ADMISSIONS_PAYMENTS_REPORT)
    if intent == INTENT_OPERATIONS_BRIEF:
        return ToolIntent(INTENT_OPERATIONS_BRIEF)
    if intent == INTENT_CURRENT_DATE:
        return ToolIntent(INTENT_CURRENT_DATE)
    return ToolIntent(INTENT_NONE)


def _normalize_intent(value: Any) -> str:
    if not isinstance(value, str):
        return INTENT_NONE

    normalized = value.casefold().strip().replace("-", "_").replace(".", "_")
    aliases = {
        INTENT_ADMISSION_EOI_COUNT: INTENT_ADMISSION_EOI_COUNT,
        "admission_admin_leads_count": INTENT_ADMISSION_EOI_COUNT,
        "admission_leads_count": INTENT_ADMISSION_EOI_COUNT,
        "eoi_count": INTENT_ADMISSION_EOI_COUNT,
        "lead_count": INTENT_ADMISSION_EOI_COUNT,
        INTENT_ADMISSION_LEADS_LIST: INTENT_ADMISSION_LEADS_LIST,
        "admission_admin_leads_list": INTENT_ADMISSION_LEADS_LIST,
        "lead_list": INTENT_ADMISSION_LEADS_LIST,
        "eoi_list": INTENT_ADMISSION_LEADS_LIST,
        INTENT_ADMISSION_LEAD_DETAIL: INTENT_ADMISSION_LEAD_DETAIL,
        "admission_admin_lead_detail": INTENT_ADMISSION_LEAD_DETAIL,
        "lead_detail": INTENT_ADMISSION_LEAD_DETAIL,
        "eoi_detail": INTENT_ADMISSION_LEAD_DETAIL,
        INTENT_ADMISSION_LEAD_CHILD_COUNT: INTENT_ADMISSION_LEAD_CHILD_COUNT,
        "admission_lead_student_count": INTENT_ADMISSION_LEAD_CHILD_COUNT,
        "lead_child_count": INTENT_ADMISSION_LEAD_CHILD_COUNT,
        "lead_student_count": INTENT_ADMISSION_LEAD_CHILD_COUNT,
        INTENT_ADMISSION_LEAD_STUDENTS_LIST: INTENT_ADMISSION_LEAD_STUDENTS_LIST,
        "admission_lead_child_list": INTENT_ADMISSION_LEAD_STUDENTS_LIST,
        "lead_child_list": INTENT_ADMISSION_LEAD_STUDENTS_LIST,
        "lead_student_list": INTENT_ADMISSION_LEAD_STUDENTS_LIST,
        INTENT_ADMISSION_APPOINTMENTS_LIST: INTENT_ADMISSION_APPOINTMENTS_LIST,
        "admission_admin_appointments_list": INTENT_ADMISSION_APPOINTMENTS_LIST,
        "appointment_list": INTENT_ADMISSION_APPOINTMENTS_LIST,
        "appointments_list": INTENT_ADMISSION_APPOINTMENTS_LIST,
        "calendar_list": INTENT_ADMISSION_APPOINTMENTS_LIST,
        "booking_list": INTENT_ADMISSION_APPOINTMENTS_LIST,
        INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT: (
            INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT
        ),
        "admission_paid_without_appointment": INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT,
        "paid_leads_no_appointment": INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT,
        "paid_leads_without_booking": INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT,
        "paid_eoi_without_appointment": INTENT_ADMISSION_PAID_LEADS_WITHOUT_APPOINTMENT,
        INTENT_ADMISSION_FUNNEL: INTENT_ADMISSION_FUNNEL,
        "admission_leads_funnel": INTENT_ADMISSION_FUNNEL,
        "leads_funnel": INTENT_ADMISSION_FUNNEL,
        "funnel_summary": INTENT_ADMISSION_FUNNEL,
        "pipeline_summary": INTENT_ADMISSION_FUNNEL,
        INTENT_ADMISSION_STUCK_LEADS: INTENT_ADMISSION_STUCK_LEADS,
        "stuck_leads": INTENT_ADMISSION_STUCK_LEADS,
        "leads_stuck": INTENT_ADMISSION_STUCK_LEADS,
        "stuck_lead_count": INTENT_ADMISSION_STUCK_LEADS,
        INTENT_PAYMENT_REVIEW_COUNT: INTENT_PAYMENT_REVIEW_COUNT,
        "payment_admin_review_count": INTENT_PAYMENT_REVIEW_COUNT,
        "payment_count": INTENT_PAYMENT_REVIEW_COUNT,
        "payment_pending_count": INTENT_PAYMENT_REVIEW_COUNT,
        INTENT_PAYMENT_REVIEW_LIST: INTENT_PAYMENT_REVIEW_LIST,
        "payment_admin_reviews_list": INTENT_PAYMENT_REVIEW_LIST,
        "payment_list": INTENT_PAYMENT_REVIEW_LIST,
        "payment_review_list": INTENT_PAYMENT_REVIEW_LIST,
        "payment_queue": INTENT_PAYMENT_REVIEW_LIST,
        INTENT_PAYMENT_REVIEW_DETAIL: INTENT_PAYMENT_REVIEW_DETAIL,
        "payment_admin_review_detail": INTENT_PAYMENT_REVIEW_DETAIL,
        "payment_detail": INTENT_PAYMENT_REVIEW_DETAIL,
        "payment_proof_detail": INTENT_PAYMENT_REVIEW_DETAIL,
        "payment_review_detail": INTENT_PAYMENT_REVIEW_DETAIL,
        INTENT_PAYMENT_APPLICATION_FEE: INTENT_PAYMENT_APPLICATION_FEE,
        "payment_fee_quote": INTENT_PAYMENT_APPLICATION_FEE,
        "application_fee_quote": INTENT_PAYMENT_APPLICATION_FEE,
        "admission_fee_quote": INTENT_PAYMENT_APPLICATION_FEE,
        "admission_price_quote": INTENT_PAYMENT_APPLICATION_FEE,
        INTENT_ADMISSIONS_PAYMENTS_REPORT: INTENT_ADMISSIONS_PAYMENTS_REPORT,
        "admission_payment_report": INTENT_ADMISSIONS_PAYMENTS_REPORT,
        "admissions_payment_report": INTENT_ADMISSIONS_PAYMENTS_REPORT,
        "eoi_payment_report": INTENT_ADMISSIONS_PAYMENTS_REPORT,
        "report_admissions_payments": INTENT_ADMISSIONS_PAYMENTS_REPORT,
        INTENT_OPERATIONS_BRIEF: INTENT_OPERATIONS_BRIEF,
        "daily_brief": INTENT_OPERATIONS_BRIEF,
        "daily_briefing": INTENT_OPERATIONS_BRIEF,
        "owner_summary": INTENT_OPERATIONS_BRIEF,
        "operations_summary": INTENT_OPERATIONS_BRIEF,
        "ops_brief": INTENT_OPERATIONS_BRIEF,
        INTENT_CURRENT_DATE: INTENT_CURRENT_DATE,
        "today": INTENT_CURRENT_DATE,
        "current_day": INTENT_CURRENT_DATE,
        "current_date": INTENT_CURRENT_DATE,
        INTENT_NONE: INTENT_NONE,
    }
    return aliases.get(normalized, INTENT_NONE)


def _normalize_payment_status(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None

    normalized = value.casefold().strip().replace("-", "_").replace(" ", "_")
    aliases = {
        "pending": "pending_verification",
        "pending_review": "pending_verification",
        "pending_verification": "pending_verification",
        "waiting_verification": "pending_verification",
        "needs_verification": "pending_verification",
        "need_verification": "pending_verification",
        "menunggu_verifikasi": "pending_verification",
        "verified": "paid",
        "approved": "paid",
        "lunas": "paid",
        "paid": "paid",
        "rejected": "rejected",
        "ditolak": "rejected",
        "underpaid": "underpaid",
        "kurang_bayar": "underpaid",
    }
    return aliases.get(normalized) if normalized not in PAYMENT_STATUSES else normalized


async def _admission_eoi_count(
    settings: Settings,
    authorization: Optional[str],
    date_range: Optional[DateRange] = None,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_leads_count"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "data EOI")

    url = _join_url(settings.admission_service_url, "/api/leads/v1/admin/leads")
    try:
        body = await _get_json(
            url,
            authorization,
            _lead_list_params(limit=1, offset=0, date_range=date_range),
        )
        total = _extract_total(body)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil total EOI dari admission-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil total EOI dari admission-service.",
        )

    scope = _date_scope(date_range, language)
    answer = (
        f"There are {total} EOIs registered{scope} in admission-service."
        if language == "en"
        else f"Ada {total} EOI terdaftar{scope} di admission-service."
    )
    answer = _with_next_actions(answer, language, _next_actions("eoi_count", language))
    return ToolAnswer(
        answer=answer,
        sources=[SourceRef(kind="service", title="admission-service admin leads", reference=None)],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _admission_leads_list(
    settings: Settings,
    authorization: Optional[str],
    date_range: Optional[DateRange] = None,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_leads_list"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "daftar EOI")

    try:
        rows, total = await _fetch_lead_rows(
            settings,
            authorization,
            limit=5,
            offset=0,
            date_range=date_range,
        )
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil daftar EOI dari admission-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil daftar EOI dari admission-service.",
        )

    answer = _format_leads_list_answer(rows, total, date_range, language)
    answer = _with_next_actions(answer, language, _next_actions("eoi_list", language))
    return ToolAnswer(
        answer=answer,
        sources=[SourceRef(kind="service", title="admission-service admin leads", reference=None)],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _admission_lead_detail(
    settings: Settings,
    authorization: Optional[str],
    payload: ChatRequest,
    lowered_message: str,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_lead_detail"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "detail EOI")

    query = _lead_search_query_from_context(payload, lowered_message)
    try:
        if query:
            row, total = await _find_lead_row(settings, authorization, query)
        else:
            row, total, selection_answer = await _contextual_lead_row_for_detail(
                settings,
                authorization,
                payload,
                lowered_message,
                language,
            )
            if selection_answer is not None:
                return selection_answer
        if row is None:
            query_label = f"'{query}'" if query else "that context"
            return ToolAnswer(
                answer=(
                    f"I could not find an EOI for {query_label} in admission-service."
                    if language == "en"
                    else f"Saya belum menemukan EOI untuk {query_label} di admission-service."
                ),
                sources=[],
                tool_calls=[ToolCallRef(name=tool_name, status="not_found")],
            )
        body = await _fetch_lead_detail_body(settings, authorization, row)
        detail, lead, students = _extract_lead_detail(body)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil detail EOI dari admission-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil detail EOI dari admission-service.",
        )

    answer = _format_lead_detail_answer(row, detail, lead, students, total, language)
    answer = _with_next_actions(answer, language, _next_actions("eoi_detail", language))
    return ToolAnswer(
        answer=answer,
        sources=[
            SourceRef(kind="service", title="admission-service admin lead detail", reference=None)
        ],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _admission_lead_child_count(
    settings: Settings,
    authorization: Optional[str],
    payload: ChatRequest,
    lowered_message: str,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_lead_child_count"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "jumlah anak di EOI")

    query = _lead_search_query_from_context(payload, lowered_message)
    if not query:
        return _tool_failed(
            tool_name,
            "I need the parent name or EOI email to check the child count."
            if language == "en"
            else "Saya perlu nama parent atau email EOI untuk mengecek jumlah anaknya.",
        )

    try:
        row, total = await _find_lead_row(settings, authorization, query)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil detail EOI dari admission-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil detail EOI dari admission-service.",
        )

    if row is None:
        answer = (
            f"I could not find an EOI for '{query}' in admission-service."
            if language == "en"
            else f"Saya belum menemukan EOI untuk '{query}' di admission-service."
        )
    else:
        detail_body = await _fetch_lead_detail_body(settings, authorization, row)
        detail, _lead, students = _extract_lead_detail(detail_body)
        name = _first_text(_lead, row, "parent_name", "parentName") or query
        count = _lead_child_count(row, detail, students)
        school = _clean_text(row.get("school"))
        status = _clean_text(row.get("leadStatus"))
        suffix = []
        if school:
            suffix.append(f"school: {school}" if language == "en" else f"sekolah: {school}")
        if status:
            suffix.append(f"status: {status}")
        if total > 1:
            suffix.append(
                f"{total} results found; using the top result"
                if language == "en"
                else f"ada {total} hasil; saya pakai hasil teratas"
            )
        detail = f" ({'; '.join(suffix)})" if suffix else ""
        if count == 0:
            answer = (
                f"{name} does not have child data saved in the application yet{detail}."
                if language == "en"
                else f"{name} belum punya data anak yang tersimpan di aplikasi{detail}."
            )
        else:
            answer = (
                f"{name} registered {count} children in the application{detail}."
                if language == "en"
                else f"{name} mendaftarkan {count} anak di aplikasi{detail}."
            )

    answer = _with_next_actions(answer, language, _next_actions("eoi_children", language))
    return ToolAnswer(
        answer=answer,
        sources=[
            SourceRef(kind="service", title="admission-service admin lead detail", reference=None)
        ],
        tool_calls=[ToolCallRef(name=tool_name, status="ok" if row is not None else "not_found")],
    )


async def _admission_lead_students_list(
    settings: Settings,
    authorization: Optional[str],
    payload: ChatRequest,
    lowered_message: str,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_lead_students_list"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "daftar anak di EOI")

    query = _lead_search_query_from_context(payload, lowered_message)
    if not query:
        return _tool_failed(
            tool_name,
            "I need the parent name or EOI email to check the child list."
            if language == "en"
            else "Saya perlu nama parent atau email EOI untuk mengecek daftar anaknya.",
        )

    try:
        row, _total = await _find_lead_row(settings, authorization, query)
        if row is None:
            return ToolAnswer(
                answer=(
                    f"I could not find an EOI for '{query}' in admission-service."
                    if language == "en"
                    else f"Saya belum menemukan EOI untuk '{query}' di admission-service."
                ),
                sources=[],
                tool_calls=[ToolCallRef(name=tool_name, status="not_found")],
            )
        body = await _fetch_lead_detail_body(settings, authorization, row)
        students = _extract_student_rows(body)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil daftar anak dari admission-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil daftar anak dari admission-service.",
        )

    parent_name = _clean_text(row.get("parentName")) or query
    if not students:
        answer = (
            f"{parent_name} does not have child data saved in the application yet."
            if language == "en"
            else f"{parent_name} belum punya data anak yang tersimpan di aplikasi."
        )
    else:
        lines = [
            f"{parent_name} has {len(students)} children in the application:"
            if language == "en"
            else f"{parent_name} punya {len(students)} anak di aplikasi:"
        ]
        for index, student in enumerate(students[:5], start=1):
            name = _first_student_text(student, "fullName", "name", "studentName", "childName") or (
                "Name unavailable" if language == "en" else "Nama belum tersedia"
            )
            date_of_birth = _first_student_text(
                student,
                "dateOfBirth",
                "date_of_birth",
                "dob",
                "birthDate",
            )
            age = _first_student_text(student, "ageAtApplication", "age_at_application", "age")
            current_school = _first_student_text(
                student,
                "currentSchool",
                "current_school",
                "previousSchool",
            )
            target_grade = _first_student_text(
                student,
                "targetGradeLevel",
                "target_grade_level",
                "grade",
                "gradeLevel",
            )
            target_school = _first_student_text(student, "targetSchool", "target_school", "school")
            application_mode = _first_student_text(student, "applicationMode", "application_mode")
            student_status = _first_student_text(student, "applicantStatus", "status")
            details = []
            if date_of_birth:
                details.append(
                    f"DOB: {date_of_birth}"
                    if language == "en"
                    else f"tanggal lahir: {date_of_birth}"
                )
            if age:
                details.append(f"age: {age}" if language == "en" else f"usia: {age}")
            if current_school:
                details.append(
                    f"current school: {current_school}"
                    if language == "en"
                    else f"sekolah asal: {current_school}"
                )
            if target_grade:
                details.append(f"grade: {target_grade}")
            if target_school:
                details.append(
                    f"school: {target_school}" if language == "en" else f"sekolah: {target_school}"
                )
            if application_mode:
                details.append(f"mode: {application_mode}")
            if student_status:
                details.append(f"status: {student_status}")
            suffix = f" ({'; '.join(details)})" if details else ""
            lines.append(f"{index}. {name}{suffix}")
        answer = "\n".join(lines)

    answer = _with_next_actions(answer, language, _next_actions("eoi_children", language))
    return ToolAnswer(
        answer=answer,
        sources=[
            SourceRef(kind="service", title="admission-service admin lead detail", reference=None)
        ],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _admission_appointments_list(
    settings: Settings,
    authorization: Optional[str],
    date_range: Optional[DateRange] = None,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_appointments_list"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "jadwal appointment admissions")

    try:
        rows = await _fetch_appointment_rows(
            settings,
            authorization,
            limit=20,
            offset=0,
            date_range=date_range,
        )
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil jadwal appointment dari admission-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil jadwal appointment dari admission-service.",
        )

    answer = _format_appointments_list_answer(rows, date_range, language)
    answer = _with_next_actions(answer, language, _next_actions("appointments", language))
    return ToolAnswer(
        answer=answer,
        sources=[
            SourceRef(kind="service", title="admission-service admin appointments", reference=None)
        ],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _admission_paid_leads_without_appointment(
    settings: Settings,
    authorization: Optional[str],
    date_range: Optional[DateRange] = None,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_paid_leads_without_appointment"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "lead paid tanpa appointment aktif")

    try:
        rows, total = await _fetch_lead_rows(
            settings,
            authorization,
            limit=50,
            offset=0,
            date_range=date_range,
            status="paid",
        )
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengecek lead paid tanpa appointment dari admission-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengecek lead paid tanpa appointment dari admission-service.",
        )

    missing = [row for row in rows if not bool(row.get("hasActiveAppointment"))]
    answer = _format_paid_without_appointment_answer(
        missing,
        total,
        len(rows),
        date_range,
        language,
    )
    answer = _with_next_actions(answer, language, _next_actions("appointments", language))
    return ToolAnswer(
        answer=answer,
        sources=[SourceRef(kind="service", title="admission-service admin leads", reference=None)],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


_FUNNEL_STEP_LABELS = {
    "eoi_submitted": ("EOI submitted", "EOI masuk"),
    "email_verified": ("Email verified", "Email terverifikasi"),
    "sign_in_set": ("Password created", "Password dibuat"),
    "engagement_set": ("Engagement booked", "Engagement terjadwal"),
    "students_added": ("Student details added", "Data siswa terisi"),
    "awaiting_proof": ("Awaiting payment proof", "Menunggu bukti bayar"),
    "application_fee_paid": ("Application fee paid", "Biaya pendaftaran dibayar"),
    "documents_requested": ("Documents requested", "Dokumen diminta"),
    "documents_complete": ("Documents complete", "Dokumen lengkap"),
    "test_booked": ("Test booked", "Tes terjadwal"),
    "offer_pending": ("Offer pending", "Menunggu penawaran"),
    "approved": ("Approved", "Disetujui"),
}

_FUNNEL_FAILED_ID = "Saya belum bisa mengambil funnel lead dari admission-service."


def _funnel_step_label(step: str, language: str) -> str:
    labels = _FUNNEL_STEP_LABELS.get(step)
    if labels is None:
        return step.replace("_", " ")
    return labels[0] if language == "en" else labels[1]


async def _fetch_funnel_buckets(
    settings: Settings,
    authorization: Optional[str],
) -> list[dict[str, Any]]:
    body = await _get_json(
        f"{settings.admission_service_url}/api/leads/v1/admin/leads/funnel",
        authorization,
        {},
    )
    data = body.get("data")
    if not isinstance(data, list):
        raise ValueError("service response missing funnel buckets")

    buckets: list[dict[str, Any]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        step = row.get("step")
        total = row.get("total")
        stuck = row.get("stuck")
        if isinstance(step, str) and isinstance(total, int) and isinstance(stuck, int):
            buckets.append({"step": step, "total": total, "stuck": stuck})
    return buckets


async def _admission_funnel_answer(
    settings: Settings,
    authorization: Optional[str],
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_leads_funnel"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "funnel lead per step")

    try:
        buckets = await _fetch_funnel_buckets(settings, authorization)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(tool_name, _FUNNEL_FAILED_ID)
    except Exception:
        return _tool_failed(tool_name, _FUNNEL_FAILED_ID)

    answer = _format_funnel_answer(buckets, language)
    answer = _with_next_actions(answer, language, _next_actions("funnel", language))
    return ToolAnswer(
        answer=answer,
        sources=[
            SourceRef(kind="service", title="admission-service leads funnel", reference=None)
        ],
        tool_calls=[ToolCallRef(name=tool_name, status="ok" if buckets else "not_found")],
    )


def _format_funnel_answer(buckets: list[dict[str, Any]], language: str) -> str:
    if not buckets:
        return (
            "There are no active leads in the funnel yet."
            if language == "en"
            else "Belum ada lead aktif di funnel."
        )

    total = sum(bucket["total"] for bucket in buckets)
    stuck_total = sum(bucket["stuck"] for bucket in buckets)
    if language == "en":
        lines = [
            f"Active lead funnel: {total} leads, "
            f"{stuck_total} stuck >=3 days in the same step."
        ]
    else:
        lines = [
            f"Funnel lead aktif: {total} lead, "
            f"{stuck_total} stuck >=3 hari di step yang sama."
        ]
    unit = "leads" if language == "en" else "lead"
    for index, bucket in enumerate(buckets, start=1):
        label = _funnel_step_label(bucket["step"], language)
        line = f"{index}. {label} - {bucket['total']} {unit}"
        if bucket["stuck"]:
            line = f"{line} ({bucket['stuck']} stuck)"
        lines.append(line)
    return "\n".join(lines)


async def _admission_stuck_leads_answer(
    settings: Settings,
    authorization: Optional[str],
    language: str = "id",
) -> ToolAnswer:
    tool_name = "admission.admin_leads_funnel"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "lead yang stuck di funnel")

    try:
        buckets = await _fetch_funnel_buckets(settings, authorization)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(tool_name, _FUNNEL_FAILED_ID)
    except Exception:
        return _tool_failed(tool_name, _FUNNEL_FAILED_ID)

    stuck_buckets = sorted(
        (bucket for bucket in buckets if bucket["stuck"] > 0),
        key=lambda bucket: bucket["stuck"],
        reverse=True,
    )
    answer = _format_stuck_leads_answer(stuck_buckets, language)
    answer = _with_next_actions(answer, language, _next_actions("stuck", language))
    return ToolAnswer(
        answer=answer,
        sources=[
            SourceRef(kind="service", title="admission-service leads funnel", reference=None)
        ],
        tool_calls=[ToolCallRef(name=tool_name, status="ok" if buckets else "not_found")],
    )


def _format_stuck_leads_answer(stuck_buckets: list[dict[str, Any]], language: str) -> str:
    if not stuck_buckets:
        return (
            "No leads are stuck >=3 days in any step right now."
            if language == "en"
            else "Tidak ada lead yang stuck >=3 hari di step mana pun saat ini."
        )

    stuck_total = sum(bucket["stuck"] for bucket in stuck_buckets)
    if language == "en":
        lines = [f"{stuck_total} leads are stuck >=3 days in the same step:"]
        for index, bucket in enumerate(stuck_buckets, start=1):
            label = _funnel_step_label(bucket["step"], "en")
            lines.append(
                f"{index}. {label} - {bucket['stuck']} of {bucket['total']} leads stuck"
            )
    else:
        lines = [f"{stuck_total} lead stuck >=3 hari di step yang sama:"]
        for index, bucket in enumerate(stuck_buckets, start=1):
            label = _funnel_step_label(bucket["step"], "id")
            lines.append(
                f"{index}. {label} - {bucket['stuck']} dari {bucket['total']} lead stuck"
            )
    return "\n".join(lines)


async def _contextual_lead_row_for_detail(
    settings: Settings,
    authorization: Optional[str],
    payload: ChatRequest,
    lowered_message: str,
    language: str,
) -> tuple[Optional[dict[str, Any]], int, Optional[ToolAnswer]]:
    date_range = _lead_list_date_range(
        payload,
        lowered_message,
        _date_range_from_message(lowered_message),
    )
    rows, total = await _fetch_lead_rows(
        settings,
        authorization,
        limit=5,
        offset=0,
        date_range=date_range,
    )
    if total == 1 and rows:
        return rows[0], total, None

    answer = _format_leads_list_answer(rows, total, date_range, language)
    if total > 1 and rows:
        answer = (
            f"{answer}\n\nTell me the number, parent name, or email to open the full detail."
            if language == "en"
            else (
                f"{answer}\n\n"
                "Sebutkan nomor, nama parent, atau email untuk membuka detail lengkap."
            )
        )
    answer = _with_next_actions(answer, language, _next_actions("eoi_list", language))
    return (
        None,
        total,
        ToolAnswer(
            answer=answer,
            sources=[
                SourceRef(kind="service", title="admission-service admin leads", reference=None)
            ],
            tool_calls=[
                ToolCallRef(
                    name="admission.admin_leads_list",
                    status="ok" if rows else "not_found",
                )
            ],
        ),
    )


async def _payment_review_count(
    settings: Settings,
    authorization: Optional[str],
    lowered_message: str,
    date_range: Optional[DateRange] = None,
    status_override: Optional[str] = None,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "payment.admin_review_count"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "data pembayaran")

    status = status_override or _payment_status_from_message(lowered_message)
    url = _join_url(settings.payment_service_url, "/api/v1/payments/admin/reviews")
    try:
        body = await _get_json(
            url,
            authorization,
            _payment_review_params(
                status=status,
                limit=1,
                offset=0,
                date_range=date_range,
            ),
        )
        total = _extract_total(body)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil data pembayaran dari payment-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil data pembayaran dari payment-service.",
        )

    label = _payment_status_label(status, language)
    scope = _date_scope(date_range, language)
    answer = (
        f"There are {total} payments {label}{scope} in payment-service."
        if language == "en"
        else f"Ada {total} pembayaran {label}{scope} di payment-service."
    )
    answer = _with_next_actions(answer, language, _next_actions("payment_count", language))
    return ToolAnswer(
        answer=answer,
        sources=[SourceRef(kind="service", title="payment-service admin reviews", reference=None)],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _payment_review_list(
    settings: Settings,
    authorization: Optional[str],
    payload: ChatRequest,
    lowered_message: str,
    date_range: Optional[DateRange] = None,
    status_override: Optional[str] = None,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "payment.admin_reviews_list"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "daftar pembayaran")

    status = _payment_status_for_request(payload, lowered_message, status_override)
    effective_date_range = None if _asks_for_all_time(lowered_message) else date_range
    if effective_date_range is None and not _asks_for_all_time(lowered_message):
        effective_date_range = _date_range_from_recent_history(payload)

    url = _join_url(settings.payment_service_url, "/api/v1/payments/admin/reviews")
    try:
        body = await _get_json(
            url,
            authorization,
            _payment_review_params(
                status=status,
                limit=5,
                offset=0,
                date_range=effective_date_range,
            ),
        )
        rows, total = _extract_payment_review_rows(body)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil daftar pembayaran dari payment-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil daftar pembayaran dari payment-service.",
        )

    label = _payment_status_label(status, language)
    scope = _date_scope(effective_date_range, language)
    if total == 0 or not rows:
        answer = (
            f"No payments are {label}{scope} in payment-service."
            if language == "en"
            else f"Belum ada pembayaran {label}{scope} di payment-service."
        )
    else:
        shown = min(len(rows), 5)
        lines = [
            (
                f"There are {total} payments {label}{scope}. Showing the latest {shown}:"
                if language == "en"
                else f"Ada {total} pembayaran {label}{scope}. Saya tampilkan {shown} yang terbaru:"
            ),
            "",
            *_preview_payment_lines(rows, language),
        ]
        answer = "\n".join(lines)

    answer = _with_next_actions(answer, language, _next_actions("payment_list", language))
    return ToolAnswer(
        answer=answer,
        sources=[SourceRef(kind="service", title="payment-service admin reviews", reference=None)],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _payment_review_detail(
    settings: Settings,
    authorization: Optional[str],
    payload: ChatRequest,
    lowered_message: str,
    date_range: Optional[DateRange] = None,
    status_override: Optional[str] = None,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "payment.admin_review_detail"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "detail pembayaran")

    status = _payment_status_for_request(payload, lowered_message, status_override)
    effective_date_range = None if _asks_for_all_time(lowered_message) else date_range
    if effective_date_range is None and not _asks_for_all_time(lowered_message):
        effective_date_range = _date_range_from_recent_history(payload)

    index = _payment_list_index_from_message(lowered_message)
    search = _payment_search_query_from_context(payload, lowered_message)
    try:
        rows, total = await _fetch_payment_review_rows(
            settings,
            authorization,
            status=status,
            date_range=effective_date_range,
            search=search,
            limit=5,
        )
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil detail pembayaran dari payment-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil detail pembayaran dari payment-service.",
        )

    selected = _select_payment_review_row(rows, index, search)
    if selected is not None and (total == 1 or search or index is not None):
        answer = _format_payment_review_detail_answer(selected, language)
        answer = _with_next_actions(answer, language, _next_actions("payment_detail", language))
        return ToolAnswer(
            answer=answer,
            sources=[
                SourceRef(kind="service", title="payment-service admin reviews", reference=None)
            ],
            tool_calls=[ToolCallRef(name=tool_name, status="ok")],
        )

    if not rows:
        scope = _date_scope(effective_date_range, language)
        answer = (
            f"I could not find a payment review row{scope} in payment-service."
            if language == "en"
            else f"Saya belum menemukan data review pembayaran{scope} di payment-service."
        )
        return ToolAnswer(
            answer=answer,
            sources=[],
            tool_calls=[ToolCallRef(name=tool_name, status="not_found")],
        )

    label = _payment_status_label(status, language)
    scope = _date_scope(effective_date_range, language)
    answer = (
        "\n".join(
            [
                f"I found {total} payments {label}{scope}.",
                "",
                *_preview_payment_lines(rows, language),
                "",
                "Tell me the number, parent email, or payment ID to open the full detail.",
            ]
        )
        if language == "en"
        else "\n".join(
            [
                f"Saya menemukan {total} pembayaran {label}{scope}.",
                "",
                *_preview_payment_lines(rows, language),
                "",
                "Sebutkan nomor, email parent, atau payment ID untuk membuka detail lengkap.",
            ]
        )
    )
    answer = _with_next_actions(answer, language, _next_actions("payment_list", language))
    return ToolAnswer(
        answer=answer,
        sources=[SourceRef(kind="service", title="payment-service admin reviews", reference=None)],
        tool_calls=[ToolCallRef(name="payment.admin_reviews_list", status="ok")],
    )


async def _payment_application_fee_quote(
    settings: Settings,
    authorization: Optional[str],
    lowered_message: str,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "payment.application_fee_quote"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "data biaya pendaftaran")

    payment_type = _payment_type_from_message(lowered_message)
    schools = _school_codes_from_message(lowered_message)
    rows: list[dict[str, Any]] = []
    try:
        for school_code in schools:
            url = _join_url(settings.payment_service_url, f"/api/v1/payments/fees/{school_code}")
            body = await _get_json(url, authorization, {"payment_type": payment_type})
            rows.append(_extract_fee_row(body))
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil biaya pendaftaran dari payment-service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa mengambil biaya pendaftaran dari payment-service.",
        )

    fee_label = _payment_type_label(payment_type, language)
    parts = [
        (
            f"{_clean_text(row.get('schoolCode')) or school}: "
            f"{_format_money(row.get('amount'), row.get('currency'))}"
        )
        for row, school in zip(rows, schools)
    ]
    answer = (
        f"Current {fee_label}: {', '.join(parts)}."
        if language == "en"
        else f"{fee_label.capitalize()} saat ini: {', '.join(parts)}."
    )
    answer = _with_next_actions(answer, language, _next_actions("fee_quote", language))
    return ToolAnswer(
        answer=answer,
        sources=[SourceRef(kind="service", title="payment-service fee structures", reference=None)],
        tool_calls=[ToolCallRef(name=tool_name, status="ok")],
    )


async def _operations_brief_answer(
    settings: Settings,
    authorization: Optional[str],
    lowered_message: str,
    language: str = "id",
) -> ToolAnswer:
    tool_name = "ops.daily_brief"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "brief operasional")

    date_range = _operations_brief_date_range(lowered_message)
    admission_url = _join_url(settings.admission_service_url, "/api/leads/v1/admin/leads")
    payment_url = _join_url(settings.payment_service_url, "/api/v1/payments/admin/reviews")

    try:
        eoi_period_total = await _count_service_rows(
            admission_url,
            authorization,
            _lead_list_params(limit=1, offset=0, date_range=date_range),
        )
        payment_pending_total = await _count_service_rows(
            payment_url,
            authorization,
            _payment_review_params(
                status="pending_verification",
                limit=1,
                offset=0,
            ),
        )
        payment_period_pending_total = (
            payment_pending_total
            if date_range is None
            else await _count_service_rows(
                payment_url,
                authorization,
                _payment_review_params(
                    status="pending_verification",
                    limit=1,
                    offset=0,
                    date_range=date_range,
                ),
            )
        )
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa membuat brief operasional dari admission/payment service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa membuat brief operasional dari admission/payment service.",
        )

    export_formats = _requested_report_export_formats(lowered_message)
    report_request = ReportRequest(
        date_range=date_range,
        language=language,
        limit=REPORT_EXPORT_LIMIT,
    )
    answer = _format_operations_brief_answer(
        date_range=date_range,
        language=language,
        eoi_period_total=eoi_period_total,
        payment_pending_total=payment_pending_total,
        payment_period_pending_total=payment_period_pending_total,
        export_formats=export_formats,
    )
    answer = _with_next_actions(answer, language, _next_actions("ops_brief", language))
    return ToolAnswer(
        answer=answer,
        sources=[
            SourceRef(kind="service", title="admission-service admin leads", reference=None),
            SourceRef(kind="service", title="payment-service admin reviews", reference=None),
            *_report_export_sources(report_request, export_formats),
        ],
        tool_calls=[
            ToolCallRef(name=tool_name, status="ok"),
            ToolCallRef(name="admission.admin_leads_count", status="ok"),
            ToolCallRef(name="payment.admin_review_count", status="ok"),
            ToolCallRef(name="report.admissions_payments", status="ok"),
        ],
    )


async def _count_service_rows(
    url: str,
    authorization: Optional[str],
    params: dict[str, str],
) -> int:
    return _extract_total(await _get_json(url, authorization, params))


def _operations_brief_date_range(message: str) -> Optional[DateRange]:
    if _asks_for_all_time(message):
        return None
    date_range = _date_range_from_message(message)
    if date_range is not None:
        return date_range
    today = _now_jakarta().date()
    return _single_day_range(today, "hari ini")


def _format_operations_brief_answer(
    *,
    date_range: Optional[DateRange],
    language: str,
    eoi_period_total: int,
    payment_pending_total: int,
    payment_period_pending_total: int,
    export_formats: tuple[str, ...] = DEFAULT_REPORT_EXPORT_FORMATS,
) -> str:
    period = (
        "all time"
        if date_range is None and language == "en"
        else "semua waktu"
        if date_range is None
        else _format_date_range_label_en(date_range)
        if language == "en"
        else date_range.label
    )
    actions = _operations_brief_actions(
        eoi_period_total,
        payment_pending_total,
        payment_period_pending_total,
        language,
    )

    if language == "en":
        return "\n".join(
            [
                "Operations briefing is ready.",
                f"Period: {period}.",
                f"New EOIs: {eoi_period_total}.",
                (
                    "Payments pending verification: "
                    f"{payment_pending_total} total; {payment_period_pending_total} "
                    f"received in this period."
                ),
                "",
                "Recommended focus:",
                *[f"- {action}" for action in actions],
                "",
                _export_links_sentence(export_formats, language),
            ]
        )

    return "\n".join(
        [
            "Brief operasional sudah siap.",
            f"Periode: {period}.",
            f"EOI baru: {eoi_period_total}.",
            (
                "Pembayaran pending verifikasi: "
                f"{payment_pending_total} total; {payment_period_pending_total} masuk periode ini."
            ),
            "",
            "Prioritas yang disarankan:",
            *[f"- {action}" for action in actions],
            "",
            _export_links_sentence(export_formats, language),
        ]
    )


def _operations_brief_actions(
    eoi_period_total: int,
    payment_pending_total: int,
    payment_period_pending_total: int,
    language: str,
) -> list[str]:
    if language == "en":
        actions = []
        if payment_pending_total > 0:
            actions.append("Review pending payments first so admissions can keep moving.")
        else:
            actions.append("Payment review queue is clear; keep monitoring new uploads.")
        if eoi_period_total > 0:
            actions.append("Follow up new EOIs while parent intent is still fresh.")
        else:
            actions.append("No new EOIs in this period; check campaign source and follow-up lists.")
        if payment_period_pending_total > 0:
            actions.append("Match payment proofs received in this period against applications.")
        return actions

    actions = []
    if payment_pending_total > 0:
        actions.append("Review pembayaran pending dulu supaya admissions tidak tertahan.")
    else:
        actions.append("Antrian review pembayaran kosong; tetap pantau upload bukti baru.")
    if eoi_period_total > 0:
        actions.append("Follow up EOI baru saat intent parent masih hangat.")
    else:
        actions.append(
            "Belum ada EOI baru di periode ini; cek sumber campaign dan daftar follow-up."
        )
    if payment_period_pending_total > 0:
        actions.append("Cocokkan bukti pembayaran yang masuk periode ini dengan aplikasi.")
    return actions


def _current_date_answer(language: str = "id") -> ToolAnswer:
    now = _now_jakarta()
    day = now.date()
    if language == "en":
        weekday = EN_WEEKDAY_NAMES[day.weekday()]
        answer = f"Today is {weekday}, {_format_day_label_en(day)}."
    else:
        weekday = ID_WEEKDAY_NAMES[day.weekday()]
        answer = f"Hari ini {weekday}, {_format_day_label(day)}."
    return ToolAnswer(
        answer=answer,
        sources=[],
        tool_calls=[ToolCallRef(name="system.current_date", status="ok")],
    )


async def _admissions_payments_report_answer(
    settings: Settings,
    authorization: Optional[str],
    payload: ChatRequest,
    lowered_message: str,
    language: str,
) -> ToolAnswer:
    tool_name = "report.admissions_payments"
    if not _has_bearer_token(authorization):
        return _auth_required(tool_name, "laporan EOI dan pembayaran")

    request = _report_request_from_message(
        lowered_message,
        language,
        REPORT_PREVIEW_LIMIT,
        payload,
    )
    export_formats = _requested_report_export_formats(lowered_message)
    try:
        report = await build_admissions_payments_report(settings, authorization, request)
    except httpx.HTTPStatusError as exc:
        auth_error = _auth_status_tool_error(tool_name, exc.response.status_code)
        if auth_error is not None:
            return auth_error
        return _tool_failed(
            tool_name,
            "Saya belum bisa membuat laporan dari admission/payment service.",
        )
    except Exception:
        return _tool_failed(
            tool_name,
            "Saya belum bisa membuat laporan dari admission/payment service.",
        )

    answer = _format_report_preview_answer(report, export_formats)
    sources = _report_export_sources(
        request=ReportRequest(
            date_range=request.date_range,
            language=language,
            payment_status=request.payment_status,
            school=request.school,
            search=request.search,
            limit=REPORT_EXPORT_LIMIT,
        ),
        export_formats=export_formats,
    )
    return ToolAnswer(
        answer=answer,
        sources=sources,
        tool_calls=[
            ToolCallRef(name=tool_name, status="ok"),
            ToolCallRef(name="admission.admin_leads_list", status="ok"),
            ToolCallRef(name="payment.admin_reviews_list", status="ok"),
        ],
    )


async def build_admissions_payments_report(
    settings: Settings,
    authorization: Optional[str],
    request: ReportRequest,
) -> AdmissionsPaymentsReport:
    lead_rows, lead_total = await _fetch_report_lead_rows(settings, authorization, request)
    payment_rows, payment_total = await _fetch_report_payment_rows(settings, authorization, request)
    return AdmissionsPaymentsReport(
        request=request,
        lead_rows=lead_rows,
        lead_total=lead_total,
        payment_rows=payment_rows,
        payment_total=payment_total,
        generated_at=_now_jakarta(),
    )


def report_request_from_export_query(
    *,
    date_from: Optional[str],
    date_to: Optional[str],
    payment_status: Optional[str],
    school: Optional[str],
    search: Optional[str],
    limit: int,
    language: str,
) -> ReportRequest:
    date_range = _date_range_from_query(date_from, date_to)
    normalized_payment_status = (
        _normalize_payment_status(payment_status) if payment_status else None
    )
    clean_school = _clean_text(school).upper()
    if clean_school and clean_school not in DEFAULT_SCHOOL_CODES:
        clean_school = ""
    return ReportRequest(
        date_range=date_range,
        language="en" if language.casefold().startswith("en") else "id",
        payment_status=normalized_payment_status,
        school=clean_school,
        search=_clean_text(search),
        limit=max(1, min(limit, REPORT_EXPORT_LIMIT)),
    )


def render_admissions_payments_report(
    report: AdmissionsPaymentsReport,
    export_format: str,
) -> ReportFile:
    normalized = export_format.casefold().strip().lstrip(".")
    if normalized not in REPORT_EXPORT_FORMATS:
        raise ValueError("unsupported report export format")

    filename_base = _report_filename_base(report)
    if normalized == "xlsx":
        return ReportFile(
            filename=f"{filename_base}.xlsx",
            media_type=("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            body=_render_report_xlsx(report),
        )
    if normalized == "docx":
        return ReportFile(
            filename=f"{filename_base}.docx",
            media_type=("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            body=_render_report_docx(report),
        )
    if normalized == "pdf":
        return ReportFile(
            filename=f"{filename_base}.pdf",
            media_type="application/pdf",
            body=_render_report_pdf(report),
        )
    return ReportFile(
        filename=f"{filename_base}.md",
        media_type="text/markdown; charset=utf-8",
        body=_render_report_markdown(report).encode("utf-8"),
    )


async def _fetch_report_lead_rows(
    settings: Settings,
    authorization: Optional[str],
    request: ReportRequest,
) -> tuple[list[dict[str, Any]], int]:
    url = _join_url(settings.admission_service_url, "/api/leads/v1/admin/leads")
    rows: list[dict[str, Any]] = []
    total = 0
    offset = 0
    while len(rows) < request.limit:
        page_limit = min(200, request.limit - len(rows))
        params = _lead_list_params(
            limit=page_limit,
            offset=offset,
            date_range=request.date_range,
            school=request.school,
            search=request.search,
        )
        body = await _get_json(url, authorization, params)
        page_rows, total = _extract_lead_rows(body)
        rows.extend(page_rows)
        if not page_rows or len(rows) >= total:
            break
        offset += len(page_rows)
    return rows[: request.limit], total


async def _fetch_report_payment_rows(
    settings: Settings,
    authorization: Optional[str],
    request: ReportRequest,
) -> tuple[list[dict[str, Any]], int]:
    url = _join_url(settings.payment_service_url, "/api/v1/payments/admin/reviews")
    rows: list[dict[str, Any]] = []
    total = 0
    offset = 0
    while len(rows) < min(request.limit, REPORT_EXPORT_LIMIT):
        page_limit = min(200, request.limit - len(rows))
        params = _payment_review_params(
            status=request.payment_status,
            limit=page_limit,
            offset=offset,
            school=request.school,
            search=request.search,
            date_range=request.date_range,
        )
        body = await _get_json(url, authorization, params)
        page_rows, total = _extract_payment_review_rows(body)
        rows.extend(page_rows)
        if not page_rows or len(rows) >= total:
            break
        offset += len(page_rows)
    return rows[: request.limit], total


def _format_report_preview_answer(
    report: AdmissionsPaymentsReport,
    export_formats: tuple[str, ...] = DEFAULT_REPORT_EXPORT_FORMATS,
) -> str:
    request = report.request
    language = request.language
    period = _report_period_label(request)
    lead_shown = min(len(report.lead_rows), REPORT_PREVIEW_LIMIT)
    payment_shown = min(len(report.payment_rows), REPORT_PREVIEW_LIMIT)
    if language == "en":
        lines = [
            "Admissions + payment report is ready.",
            f"Period: {period}.",
            f"EOI rows: {report.lead_total} total; previewing {lead_shown}.",
            f"Payment review rows: {report.payment_total} total; previewing {payment_shown}.",
            _export_links_sentence(export_formats, language),
        ]
    else:
        lines = [
            "Laporan EOI + pembayaran sudah siap.",
            f"Periode: {period}.",
            f"Data EOI: {report.lead_total} total; preview {lead_shown}.",
            f"Data review pembayaran: {report.payment_total} total; preview {payment_shown}.",
            _export_links_sentence(export_formats, language),
        ]

    if report.lead_rows:
        lines.append("")
        lines.extend(_preview_lead_lines(report.lead_rows, language))
    if report.payment_rows:
        lines.append("")
        lines.extend(_preview_payment_lines(report.payment_rows, language))
    if report.lead_total > report.request.limit or report.payment_total > report.request.limit:
        lines.append("")
        lines.append(
            f"Note: exports are capped at {REPORT_EXPORT_LIMIT} rows per table."
            if language == "en"
            else f"Catatan: export dibatasi {REPORT_EXPORT_LIMIT} baris per tabel."
        )
    return _with_next_actions(
        "\n".join(lines),
        language,
        _next_actions("report", language),
    )


def _preview_lead_lines(rows: list[dict[str, Any]], language: str) -> list[str]:
    title = "Latest EOIs:" if language == "en" else "EOI terbaru:"
    lines = [
        title,
        "| # | Parent | Email | School | Lead status | Payment |",
        "|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(rows[:REPORT_PREVIEW_LIMIT], start=1):
        name = _clean_text(row.get("parentName")) or (
            "Name unavailable" if language == "en" else "Nama belum tersedia"
        )
        email = _clean_text(row.get("email")) or "-"
        school = _clean_text(row.get("school"))
        lead_status = _clean_text(row.get("leadStatus")) or "-"
        payment_status = _clean_text(row.get("latestPaymentStatus")) or "-"
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    str(index),
                    name,
                    email,
                    school or "-",
                    lead_status,
                    payment_status,
                )
            )
            + " |"
        )
    return lines


def _preview_payment_lines(rows: list[dict[str, Any]], language: str) -> list[str]:
    title = "Payment review queue:" if language == "en" else "Antrian review pembayaran:"
    lines = [
        title,
        "| # | Parent | Email | School | Type | Status | Amount |",
        "|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(rows[:REPORT_PREVIEW_LIMIT], start=1):
        name = _clean_text(row.get("parentName")) or (
            "Name unavailable" if language == "en" else "Nama belum tersedia"
        )
        email = _clean_text(row.get("parentEmail")) or "-"
        school = _clean_text(row.get("school")) or "-"
        payment_type = _clean_text(row.get("paymentType")) or "-"
        amount = _format_optional_money(row.get("amount"), row.get("currency"))
        status = _clean_text(row.get("status")) or "-"
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    str(index),
                    name,
                    email,
                    school,
                    payment_type,
                    status,
                    amount,
                )
            )
            + " |"
        )
    return lines


def _format_payment_review_detail_answer(row: dict[str, Any], language: str) -> str:
    parent_name = _clean_text(row.get("parentName")) or (
        "Name unavailable" if language == "en" else "Nama belum tersedia"
    )
    if language == "en":
        lines = [f"Payment review detail for {parent_name}:"]
        _append_labeled(lines, "Payment ID", _clean_text(row.get("paymentId")))
        _append_labeled(lines, "Lead ID", _clean_text(row.get("leadId")))
        _append_labeled(lines, "Email", _clean_text(row.get("parentEmail")))
        _append_labeled(lines, "School", _clean_text(row.get("school")))
        _append_labeled(lines, "Payment type", _clean_text(row.get("paymentType")))
        _append_labeled(lines, "Status", _clean_text(row.get("status")))
        _append_labeled(
            lines,
            "Expected amount",
            _optional_money_label(row.get("amount"), row.get("currency")),
        )
        _append_labeled(
            lines,
            "Submitted amount",
            _optional_money_label(row.get("amountSubmitted"), row.get("currency")),
        )
        _append_labeled(
            lines,
            "Verified amount",
            _optional_money_label(row.get("amountVerified"), row.get("currency")),
        )
        _append_labeled(
            lines,
            "Short amount",
            _optional_money_label(row.get("shortAmount"), row.get("currency")),
        )
        _append_labeled(
            lines,
            "Latest proof amount",
            _optional_money_label(row.get("latestProofAmount"), row.get("currency")),
        )
        _append_labeled(
            lines,
            "Latest proof uploaded",
            _clean_text(row.get("latestProofUploadedAt")),
        )
        _append_labeled(lines, "Latest proof paid date", _clean_text(row.get("latestProofPaidAt")))
        _append_labeled(lines, "Paid at", _clean_text(row.get("paidAt")))
        _append_labeled(lines, "Reviewed at", _clean_text(row.get("reviewedAt")))
        _append_labeled(lines, "Created at", _clean_text(row.get("createdAt")))
        _append_labeled(lines, "Queue age", _payment_age_label(row.get("ageDays"), language))
        return "\n".join(lines)

    lines = [f"Detail review pembayaran untuk {parent_name}:"]
    _append_labeled(lines, "Payment ID", _clean_text(row.get("paymentId")))
    _append_labeled(lines, "Lead ID", _clean_text(row.get("leadId")))
    _append_labeled(lines, "Email", _clean_text(row.get("parentEmail")))
    _append_labeled(lines, "Sekolah", _clean_text(row.get("school")))
    _append_labeled(lines, "Tipe pembayaran", _clean_text(row.get("paymentType")))
    _append_labeled(lines, "Status", _clean_text(row.get("status")))
    _append_labeled(
        lines,
        "Nominal tagihan",
        _optional_money_label(row.get("amount"), row.get("currency")),
    )
    _append_labeled(
        lines,
        "Nominal disubmit",
        _optional_money_label(row.get("amountSubmitted"), row.get("currency")),
    )
    _append_labeled(
        lines,
        "Nominal terverifikasi",
        _optional_money_label(row.get("amountVerified"), row.get("currency")),
    )
    _append_labeled(
        lines,
        "Kekurangan",
        _optional_money_label(row.get("shortAmount"), row.get("currency")),
    )
    _append_labeled(
        lines,
        "Nominal bukti terakhir",
        _optional_money_label(row.get("latestProofAmount"), row.get("currency")),
    )
    _append_labeled(lines, "Bukti terakhir diupload", _clean_text(row.get("latestProofUploadedAt")))
    _append_labeled(lines, "Tanggal bayar di bukti", _clean_text(row.get("latestProofPaidAt")))
    _append_labeled(lines, "Dibayar pada", _clean_text(row.get("paidAt")))
    _append_labeled(lines, "Direview pada", _clean_text(row.get("reviewedAt")))
    _append_labeled(lines, "Dibuat pada", _clean_text(row.get("createdAt")))
    _append_labeled(lines, "Umur antrian", _payment_age_label(row.get("ageDays"), language))
    return "\n".join(lines)


def _optional_money_label(amount: Any, currency: Any) -> Optional[str]:
    value = _format_optional_money(amount, currency)
    return None if value == "-" else value


def _format_optional_money(amount: Any, currency: Any) -> str:
    if amount is None or isinstance(amount, bool):
        return "-"
    if isinstance(amount, int):
        return _format_money(amount, currency)
    if isinstance(amount, float) and amount.is_integer():
        return _format_money(int(amount), currency)
    if isinstance(amount, str):
        text = _clean_text(amount)
        if not text:
            return "-"
        normalized = text.replace(".", "").replace(",", "").replace(" ", "")
        if normalized.isdigit():
            return _format_money(int(normalized), currency)
        return text
    return _string_value(amount) or "-"


def _payment_age_label(value: Any, language: str) -> Optional[str]:
    days = _safe_int(value)
    if days <= 0:
        return None
    return f"{days} days" if language == "en" else f"{days} hari"


def _report_export_sources(
    request: ReportRequest,
    export_formats: tuple[str, ...] = DEFAULT_REPORT_EXPORT_FORMATS,
) -> list[SourceRef]:
    labels = {
        "xlsx": "Download Excel",
        "pdf": "Download PDF",
        "docx": "Download Word",
        "md": "Download Markdown",
    }
    return [
        SourceRef(
            kind="file",
            title=labels[export_format],
            reference=(
                "/api/admin/ai/reports/admissions-payments?"
                f"{_report_query(request, export_format)}"
            ),
        )
        for export_format in _clean_report_export_formats(export_formats)
    ]


def _requested_report_export_formats(message: str) -> tuple[str, ...]:
    if _asks_for_all_report_formats(message):
        return DEFAULT_REPORT_EXPORT_FORMATS

    requested = []
    if any(term in message for term in ("excel", "xlsx", "spreadsheet")):
        requested.append("xlsx")
    if "pdf" in message:
        requested.append("pdf")
    if any(term in message for term in ("word", "docx")):
        requested.append("docx")
    if "markdown" in message or re.search(r"\bmd\b", message):
        requested.append("md")

    return _clean_report_export_formats(tuple(requested)) or DEFAULT_REPORT_EXPORT_FORMATS


def _asks_for_all_report_formats(message: str) -> bool:
    all_format_terms = (
        "all format",
        "all formats",
        "every format",
        "semua format",
        "semua file",
        "all files",
    )
    return any(term in message for term in all_format_terms)


def _clean_report_export_formats(export_formats: tuple[str, ...]) -> tuple[str, ...]:
    result = []
    for export_format in DEFAULT_REPORT_EXPORT_FORMATS:
        if export_format in export_formats and export_format not in result:
            result.append(export_format)
    return tuple(result)


def _export_links_sentence(export_formats: tuple[str, ...], language: str) -> str:
    formats = _clean_report_export_formats(export_formats) or DEFAULT_REPORT_EXPORT_FORMATS
    names = {
        "xlsx": "Excel",
        "pdf": "PDF",
        "docx": "Word",
        "md": "Markdown",
    }
    formatted = _format_human_list([names[export_format] for export_format in formats], language)
    if language == "en":
        return (
            f"Export link is available as {formatted}."
            if len(formats) == 1
            else f"Export links are available as {formatted}."
        )
    return (
        f"Link export tersedia sebagai {formatted}."
        if len(formats) == 1
        else f"Link export tersedia sebagai {formatted}."
    )


def _format_human_list(values: list[str], language: str) -> str:
    if not values:
        return ""
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        connector = " and " if language == "en" else " dan "
        return connector.join(values)
    connector = "and" if language == "en" else "dan"
    return f"{', '.join(values[:-1])}, {connector} {values[-1]}"


def _report_query(request: ReportRequest, export_format: str) -> str:
    params: dict[str, str] = {
        "format": export_format,
        "limit": str(request.limit),
        "locale": request.language,
    }
    if request.date_range is not None:
        params["dateFrom"] = request.date_range.start.astimezone(timezone.utc).isoformat()
        params["dateTo"] = request.date_range.end.astimezone(timezone.utc).isoformat()
    if request.payment_status:
        params["paymentStatus"] = request.payment_status
    if request.school:
        params["school"] = request.school
    if request.search:
        params["search"] = request.search
    return urlencode(params)


def _report_request_from_message(
    lowered_message: str,
    language: str,
    limit: int,
    payload: Optional[ChatRequest] = None,
) -> ReportRequest:
    date_range = None
    if not _asks_for_all_time(lowered_message):
        date_range = _date_range_from_message(lowered_message)
        if date_range is None:
            date_range = _date_range_from_recent_history(payload)
    schools = [code for code in DEFAULT_SCHOOL_CODES if code.casefold() in lowered_message]
    payment_status = _explicit_payment_status_from_message(lowered_message)
    return ReportRequest(
        date_range=date_range,
        language=language,
        payment_status=payment_status,
        school=schools[0] if len(schools) == 1 else "",
        search="",
        limit=limit,
    )


def _date_range_from_recent_history(payload: Optional[ChatRequest]) -> Optional[DateRange]:
    if payload is None:
        return None

    context_date_range = _date_range_from_thread_context(payload)
    if context_date_range is not None:
        return context_date_range

    for turn in reversed(payload.history[-8:]):
        if turn.role != "user":
            continue
        lowered = turn.content.casefold()
        if _asks_for_all_time(lowered):
            return None
        date_range = _date_range_from_message(lowered)
        if date_range is not None:
            return date_range
    return None


def _lead_list_date_range(
    payload: ChatRequest,
    lowered_message: str,
    date_range: Optional[DateRange],
) -> Optional[DateRange]:
    if date_range is not None or _asks_for_all_time(lowered_message):
        return date_range
    if not _should_reuse_recent_date_for_lead_list(lowered_message):
        return None
    return _date_range_from_recent_history(payload)


def _should_reuse_recent_date_for_lead_list(message: str) -> bool:
    if any(term in message for term in ("sekarang", "now", "saat ini", "current", "overall")):
        return False
    followup_terms = (
        "siapa",
        "siapa aja",
        "siapa saja",
        "yang daftar",
        "yang mendaftar",
        "yang terdaftar",
        "list",
        "daftar eoi",
        "daftar lead",
        "detail",
        "detailnya",
        "tampilkan",
        "lihat",
        "show",
        "who",
        "which",
    )
    return any(term in message for term in followup_terms)


def _date_range_from_query(date_from: Optional[str], date_to: Optional[str]) -> Optional[DateRange]:
    if not date_from and not date_to:
        return None
    if not date_from or not date_to:
        raise ValueError("dateFrom and dateTo must be provided together")
    start = _parse_query_datetime(date_from)
    end = _parse_query_datetime(date_to)
    if start is None or end is None or end < start:
        raise ValueError("invalid date range")
    label = _format_query_date_range_label(start, end)
    return DateRange(start=start, end=end, label=label)


def _parse_query_datetime(value: str) -> Optional[datetime]:
    normalized = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=SCHOOL_TIME_ZONE)
    return parsed.astimezone(SCHOOL_TIME_ZONE)


def _format_query_date_range_label(start: datetime, end: datetime) -> str:
    start_date = start.astimezone(SCHOOL_TIME_ZONE).date()
    end_date = end.astimezone(SCHOOL_TIME_ZONE).date()
    if start_date == end_date:
        return _format_day_label(start_date)
    return f"{_format_day_label(start_date)} - {_format_day_label(end_date)}"


def _payment_review_params(
    *,
    status: Optional[str],
    limit: int,
    offset: int,
    school: str = "",
    search: str = "",
    date_range: Optional[DateRange] = None,
) -> dict[str, str]:
    params = {
        "status": status or "",
        "limit": str(limit),
        "offset": str(offset),
    }
    if school:
        params["school"] = school
    if search:
        params["search"] = search
    if date_range is not None:
        params["dateFrom"] = date_range.start.astimezone(timezone.utc).isoformat()
        params["dateTo"] = date_range.end.astimezone(timezone.utc).isoformat()
    return params


async def _fetch_payment_review_rows(
    settings: Settings,
    authorization: Optional[str],
    *,
    status: str,
    date_range: Optional[DateRange],
    search: str = "",
    limit: int = 5,
) -> tuple[list[dict[str, Any]], int]:
    url = _join_url(settings.payment_service_url, "/api/v1/payments/admin/reviews")
    body = await _get_json(
        url,
        authorization,
        _payment_review_params(
            status=status,
            limit=limit,
            offset=0,
            date_range=date_range,
            search=search,
        ),
    )
    return _extract_payment_review_rows(body)


def _extract_payment_review_rows(body: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    data = body.get("data")
    if not isinstance(data, dict):
        raise ValueError("service response missing data")
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError("service response missing rows")
    total = data.get("total")
    if not isinstance(total, int):
        raise ValueError("service response missing total")
    return [row for row in rows if isinstance(row, dict)], total


def _report_period_label(request: ReportRequest) -> str:
    if request.date_range is None:
        return "all time" if request.language == "en" else "semua waktu"
    if request.language == "en":
        return _format_date_range_label_en(request.date_range)
    return request.date_range.label


def _report_filename_base(report: AdmissionsPaymentsReport) -> str:
    generated = report.generated_at.strftime("%Y%m%d-%H%M")
    return f"digital-school-admissions-payments-{generated}"


def _report_tables(
    report: AdmissionsPaymentsReport,
) -> list[tuple[str, list[str], list[list[str]]]]:
    return [
        ("EOI + Latest Payment", _lead_report_headers(), _lead_report_rows(report.lead_rows)),
        (
            "Payment Review Queue",
            _payment_report_headers(),
            _payment_report_rows(report.payment_rows),
        ),
    ]


def _lead_report_headers() -> list[str]:
    return [
        "submitted_at",
        "lead_id",
        "parent_name",
        "email",
        "whatsapp",
        "school",
        "lead_status",
        "has_application",
        "application_status",
        "applicant_count",
        "latest_payment_status",
        "latest_payment_type",
        "reference_code",
        "reference_owner",
        "campaign",
    ]


def _lead_report_rows(rows: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            _clean_text(row.get("submittedAt")),
            _clean_text(row.get("leadId")),
            _clean_text(row.get("parentName")),
            _clean_text(row.get("email")),
            _clean_text(row.get("whatsapp")),
            _clean_text(row.get("school")),
            _clean_text(row.get("leadStatus")),
            "yes" if row.get("hasApplication") is True else "no",
            _clean_text(row.get("applicationStatus")),
            str(_safe_int(row.get("applicantCount"))),
            _clean_text(row.get("latestPaymentStatus")),
            _clean_text(row.get("latestPaymentType")),
            _clean_text(row.get("referenceCode")),
            _clean_text(row.get("referenceOwnerName")),
            _clean_text(row.get("campaignName")),
        ]
        for row in rows
    ]


def _payment_report_headers() -> list[str]:
    return [
        "activity_at",
        "created_at",
        "paid_at",
        "reviewed_at",
        "payment_id",
        "lead_id",
        "parent_name",
        "parent_email",
        "school",
        "payment_type",
        "status",
        "amount",
        "currency",
        "amount_submitted",
        "amount_verified",
        "short_amount",
        "latest_proof_amount",
        "latest_proof_uploaded_at",
        "latest_proof_paid_at",
        "age_days",
    ]


def _payment_report_rows(rows: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            _clean_text(row.get("activityAt")),
            _clean_text(row.get("createdAt")),
            _clean_text(row.get("paidAt")),
            _clean_text(row.get("reviewedAt")),
            _clean_text(row.get("paymentId")),
            _clean_text(row.get("leadId")),
            _clean_text(row.get("parentName")),
            _clean_text(row.get("parentEmail")),
            _clean_text(row.get("school")),
            _clean_text(row.get("paymentType")),
            _clean_text(row.get("status")),
            _string_value(row.get("amount")),
            _clean_text(row.get("currency")),
            _string_value(row.get("amountSubmitted")),
            _string_value(row.get("amountVerified")),
            _string_value(row.get("shortAmount")),
            _string_value(row.get("latestProofAmount")),
            _clean_text(row.get("latestProofUploadedAt")),
            _clean_text(row.get("latestProofPaidAt")),
            _string_value(row.get("ageDays")),
        ]
        for row in rows
    ]


def _render_report_markdown(report: AdmissionsPaymentsReport) -> str:
    lines = [
        "# Digital School Admissions + Payment Report",
        "",
        f"Generated: {report.generated_at.isoformat()}",
        f"Period: {_report_period_label(report.request)}",
        f"EOI total: {report.lead_total}",
        f"Payment review total: {report.payment_total}",
        "",
    ]
    for title, headers, rows in _report_tables(report):
        lines.extend([f"## {title}", ""])
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        if rows:
            for row in rows:
                lines.append("| " + " | ".join(_markdown_cell(value) for value in row) + " |")
        else:
            lines.append("| " + " | ".join("-" for _ in headers) + " |")
        lines.append("")
    return "\n".join(lines)


def _render_report_xlsx(report: AdmissionsPaymentsReport) -> bytes:
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Types xmlns="{OPENXML_CONTENT_TYPES_NS}">'
                f'<Default Extension="rels" ContentType="{OPENXML_RELS_CONTENT_TYPE}"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/xl/workbook.xml" '
                f'ContentType="{XLSX_WORKBOOK_CONTENT_TYPE}"/>'
                '<Override PartName="/xl/worksheets/sheet1.xml" '
                f'ContentType="{XLSX_WORKSHEET_CONTENT_TYPE}"/>'
                '<Override PartName="/xl/worksheets/sheet2.xml" '
                f'ContentType="{XLSX_WORKSHEET_CONTENT_TYPE}"/>'
                "</Types>"
            ),
        )
        archive.writestr(
            "_rels/.rels",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="{OPENXML_PACKAGE_RELS_NS}">'
                '<Relationship Id="rId1" '
                f'Type="{OPENXML_OFFICE_RELS_NS}/officeDocument" '
                'Target="xl/workbook.xml"/>'
                "</Relationships>"
            ),
        )
        archive.writestr(
            "xl/workbook.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                f'xmlns:r="{OPENXML_OFFICE_RELS_NS}">'
                "<sheets>"
                '<sheet name="EOI Latest Payment" sheetId="1" r:id="rId1"/>'
                '<sheet name="Payment Review" sheetId="2" r:id="rId2"/>'
                "</sheets></workbook>"
            ),
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="{OPENXML_PACKAGE_RELS_NS}">'
                '<Relationship Id="rId1" '
                f'Type="{OPENXML_OFFICE_RELS_NS}/worksheet" '
                'Target="worksheets/sheet1.xml"/>'
                '<Relationship Id="rId2" '
                f'Type="{OPENXML_OFFICE_RELS_NS}/worksheet" '
                'Target="worksheets/sheet2.xml"/>'
                "</Relationships>"
            ),
        )
        for index, (_title, headers, rows) in enumerate(_report_tables(report), start=1):
            archive.writestr(
                f"xl/worksheets/sheet{index}.xml",
                _xlsx_sheet_xml(headers, rows),
            )
    return output.getvalue()


def _xlsx_sheet_xml(headers: list[str], rows: list[list[str]]) -> str:
    all_rows = [headers, *rows]
    sheet_rows = []
    for row_index, row in enumerate(all_rows, start=1):
        cells = []
        for column_index, value in enumerate(row, start=1):
            ref = f"{_xlsx_column_name(column_index)}{row_index}"
            cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(value)}</t></is></c>')
        sheet_rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData>'
        "</worksheet>"
    )


def _xlsx_column_name(index: int) -> str:
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _render_report_docx(report: AdmissionsPaymentsReport) -> bytes:
    body_parts = [
        _docx_paragraph("Digital School Admissions + Payment Report", style="Title"),
        _docx_paragraph(f"Generated: {report.generated_at.isoformat()}"),
        _docx_paragraph(f"Period: {_report_period_label(report.request)}"),
        _docx_paragraph(f"EOI total: {report.lead_total}"),
        _docx_paragraph(f"Payment review total: {report.payment_total}"),
    ]
    for title, headers, rows in _report_tables(report):
        body_parts.append(_docx_paragraph(title, style="Heading1"))
        body_parts.append(_docx_table(headers, rows))
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(body_parts)}'
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720"/>'
        "</w:sectPr>"
        "</w:body></w:document>"
    )
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Types xmlns="{OPENXML_CONTENT_TYPES_NS}">'
                f'<Default Extension="rels" ContentType="{OPENXML_RELS_CONTENT_TYPE}"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/word/document.xml" '
                f'ContentType="{DOCX_DOCUMENT_CONTENT_TYPE}"/>'
                "</Types>"
            ),
        )
        archive.writestr(
            "_rels/.rels",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="{OPENXML_PACKAGE_RELS_NS}">'
                '<Relationship Id="rId1" '
                f'Type="{OPENXML_OFFICE_RELS_NS}/officeDocument" '
                'Target="word/document.xml"/>'
                "</Relationships>"
            ),
        )
        archive.writestr("word/document.xml", document_xml)
    return output.getvalue()


def _docx_paragraph(text: str, style: Optional[str] = None) -> str:
    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{style_xml}<w:r><w:t>{xml_escape(text)}</w:t></w:r></w:p>"


def _docx_table(headers: list[str], rows: list[list[str]]) -> str:
    table_rows = [_docx_table_row(headers)]
    table_rows.extend(_docx_table_row(row) for row in rows[:REPORT_EXPORT_LIMIT])
    if len(table_rows) == 1:
        table_rows.append(_docx_table_row(["-" for _ in headers]))
    return "<w:tbl>" + "".join(table_rows) + "</w:tbl>"


def _docx_table_row(values: list[str]) -> str:
    cells = "".join(
        f"<w:tc><w:p><w:r><w:t>{xml_escape(value)}</w:t></w:r></w:p></w:tc>" for value in values
    )
    return f"<w:tr>{cells}</w:tr>"


def _render_report_pdf(report: AdmissionsPaymentsReport) -> bytes:
    lines = [
        "Digital School Admissions + Payment Report",
        f"Generated: {report.generated_at.isoformat()}",
        f"Period: {_report_period_label(report.request)}",
        f"EOI total: {report.lead_total}",
        f"Payment review total: {report.payment_total}",
        "",
    ]
    for title, headers, rows in _report_tables(report):
        lines.append(title)
        lines.append(" | ".join(headers))
        for row in rows[:80]:
            lines.append(" | ".join(row))
        if not rows:
            lines.append("-")
        lines.append("")
    return _simple_pdf(lines)


def _simple_pdf(lines: list[str]) -> bytes:
    wrapped = []
    for line in lines:
        wrapped.extend(_wrap_text(line, 110) or [""])
    pages = [wrapped[index : index + 48] for index in range(0, len(wrapped), 48)] or [[]]
    objects: list[bytes] = [b""]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(b"")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_numbers = []
    for page_lines in pages:
        stream = _pdf_page_stream(page_lines)
        content_number = len(objects)
        objects.append(
            b"<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )
        page_number = len(objects)
        page_numbers.append(page_number)
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 842 595] "
                f"/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {content_number} 0 R >>"
            ).encode("ascii")
        )
    kids = " ".join(f"{number} 0 R" for number in page_numbers)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_numbers)} >>".encode("ascii")
    return _pdf_document(objects)


def _pdf_page_stream(lines: list[str]) -> bytes:
    chunks = ["BT", "/F1 8 Tf", "36 558 Td", "10 TL"]
    for line in lines:
        chunks.append(f"({_pdf_escape(line)}) Tj")
        chunks.append("T*")
    chunks.append("ET")
    return "\n".join(chunks).encode("latin-1", "replace")


def _pdf_document(objects: list[bytes]) -> bytes:
    output = BytesIO()
    output.write(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects[1:], start=1):
        offsets.append(output.tell())
        output.write(f"{index} 0 obj\n".encode("ascii"))
        output.write(obj)
        output.write(b"\nendobj\n")
    xref_offset = output.tell()
    output.write(f"xref\n0 {len(objects)}\n".encode("ascii"))
    output.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.write(
        (
            f"trailer\n<< /Size {len(objects)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return output.getvalue()


def _pdf_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_text(value: str, width: int) -> list[str]:
    if len(value) <= width:
        return [value]
    words = value.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            if current:
                lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def _markdown_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _string_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return _clean_text(value)


async def _get_json(
    url: str,
    authorization: Optional[str],
    params: dict[str, str],
) -> dict[str, Any]:
    headers = {"accept": "application/json"}
    if authorization:
        headers["authorization"] = authorization

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(url, headers=headers, params=params)
        response.raise_for_status()
        body = response.json()

    return body if isinstance(body, dict) else {}


def _extract_total(body: dict[str, Any]) -> int:
    data = body.get("data")
    if not isinstance(data, dict):
        raise ValueError("service response missing data")
    total = data.get("total")
    if not isinstance(total, int):
        raise ValueError("service response missing total")
    return total


def _extract_lead_rows(body: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    data = body.get("data")
    if not isinstance(data, dict):
        raise ValueError("service response missing data")
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError("service response missing rows")
    total = data.get("total")
    if not isinstance(total, int):
        raise ValueError("service response missing total")
    return [row for row in rows if isinstance(row, dict)], total


def _extract_appointment_rows(body: dict[str, Any]) -> list[dict[str, Any]]:
    data = body.get("data")
    if not isinstance(data, list):
        raise ValueError("service response missing data")
    return [row for row in data if isinstance(row, dict)]


async def _find_lead_row(
    settings: Settings,
    authorization: Optional[str],
    query: str,
) -> tuple[Optional[dict[str, Any]], int]:
    rows, total = await _fetch_lead_rows(
        settings,
        authorization,
        limit=5,
        offset=0,
        search=query,
    )
    return (rows[0] if rows else None), total


async def _fetch_lead_rows(
    settings: Settings,
    authorization: Optional[str],
    *,
    limit: int,
    offset: int,
    date_range: Optional[DateRange] = None,
    school: str = "",
    search: str = "",
    status: str = "",
) -> tuple[list[dict[str, Any]], int]:
    url = _join_url(settings.admission_service_url, "/api/leads/v1/admin/leads")
    body = await _get_json(
        url,
        authorization,
        _lead_list_params(
            limit=limit,
            offset=offset,
            date_range=date_range,
            school=school,
            search=search,
            status=status,
        ),
    )
    return _extract_lead_rows(body)


async def _fetch_appointment_rows(
    settings: Settings,
    authorization: Optional[str],
    *,
    limit: int,
    offset: int,
    date_range: Optional[DateRange] = None,
) -> list[dict[str, Any]]:
    url = _join_url(settings.admission_service_url, "/api/leads/v1/admin/appointments")
    body = await _get_json(
        url,
        authorization,
        _appointment_list_params(limit=limit, offset=offset, date_range=date_range),
    )
    return _extract_appointment_rows(body)


async def _fetch_lead_detail_body(
    settings: Settings,
    authorization: Optional[str],
    row: dict[str, Any],
) -> dict[str, Any]:
    lead_id = _clean_text(row.get("leadId"))
    if not lead_id:
        raise ValueError("lead row missing leadId")
    detail_url = _join_url(
        settings.admission_service_url,
        f"/api/leads/v1/admin/leads/{lead_id}",
    )
    return await _get_json(detail_url, authorization, {})


def _lead_list_params(
    limit: int,
    offset: int,
    date_range: Optional[DateRange] = None,
    school: str = "",
    search: str = "",
    status: str = "",
) -> dict[str, str]:
    params = {"limit": str(limit), "offset": str(offset)}
    if date_range is not None:
        params["dateFrom"] = date_range.start.astimezone(timezone.utc).isoformat()
        params["dateTo"] = date_range.end.astimezone(timezone.utc).isoformat()
    if school:
        params["school"] = school
    if search:
        params["search"] = search
    if status:
        params["status"] = status
    return params


def _appointment_list_params(
    limit: int,
    offset: int,
    date_range: Optional[DateRange] = None,
) -> dict[str, str]:
    params = {"limit": str(limit), "offset": str(offset)}
    if date_range is not None:
        params["dateFrom"] = date_range.start.astimezone(timezone.utc).isoformat()
        params["dateTo"] = date_range.end.astimezone(timezone.utc).isoformat()
    return params


def _format_leads_list_answer(
    rows: list[dict[str, Any]],
    total: int,
    date_range: Optional[DateRange],
    language: str,
) -> str:
    scope = _date_scope(date_range, language)
    if total == 0 or not rows:
        return (
            f"No EOIs are registered{scope} in admission-service."
            if language == "en"
            else f"Belum ada EOI terdaftar{scope} di admission-service."
        )

    shown = min(len(rows), 5)
    lines = [
        f"There are {total} EOIs{scope}. Showing the latest {shown}:"
        if language == "en"
        else f"Ada {total} EOI{scope}. Saya tampilkan {shown} yang terbaru:"
    ]
    for index, row in enumerate(rows[:shown], start=1):
        name = _clean_text(row.get("parentName")) or (
            "Name unavailable" if language == "en" else "Nama belum tersedia"
        )
        email = _clean_text(row.get("email"))
        school = _clean_text(row.get("school"))
        lead_status = _clean_text(row.get("leadStatus"))
        details = []
        if email:
            details.append(email)
        if school:
            details.append(f"school: {school}" if language == "en" else f"sekolah: {school}")
        if lead_status:
            details.append(f"status: {lead_status}")
        suffix = f" ({'; '.join(details)})" if details else ""
        lines.append(f"{index}. {name}{suffix}")
    return "\n".join(lines)


def _format_appointments_list_answer(
    rows: list[dict[str, Any]],
    date_range: Optional[DateRange],
    language: str,
) -> str:
    scope = _date_scope(date_range, language)
    if not rows:
        return (
            f"No admissions appointments were returned{scope}."
            if language == "en"
            else f"Belum ada appointment admissions{scope}."
        )

    shown = min(len(rows), 5)
    lines = [
        f"Showing {shown} admissions appointments{scope}:"
        if language == "en"
        else f"Saya tampilkan {shown} appointment admissions{scope}:"
    ]
    for index, row in enumerate(rows[:shown], start=1):
        parent = _clean_text(row.get("parentName")) or (
            "Name unavailable" if language == "en" else "Nama belum tersedia"
        )
        when = _format_service_datetime(_clean_text(row.get("startsAt")), language)
        status = _clean_text(row.get("status"))
        appointment_type = _clean_text(row.get("appointmentType"))
        staff = _clean_text(row.get("staffName")) or _clean_text(row.get("staffEmail"))
        details = []
        if when:
            details.append(when)
        if appointment_type:
            details.append(appointment_type.replace("_", " "))
        if status:
            details.append(f"status: {status}")
        if staff:
            details.append(f"staff: {staff}")
        suffix = f" ({'; '.join(details)})" if details else ""
        lines.append(f"{index}. {parent}{suffix}")
    return "\n".join(lines)


def _format_paid_without_appointment_answer(
    rows: list[dict[str, Any]],
    paid_total: int,
    inspected_count: int,
    date_range: Optional[DateRange],
    language: str,
) -> str:
    scope = _date_scope(date_range, language)
    if not rows:
        return (
            f"No paid leads without an active appointment were found{scope}."
            if language == "en"
            else f"Tidak ada lead paid tanpa appointment aktif{scope}."
        )

    shown = min(len(rows), 5)
    lines = [
        f"Found {len(rows)} paid leads without an active appointment{scope}. Showing {shown}:"
        if language == "en"
        else f"Ada {len(rows)} lead paid tanpa appointment aktif{scope}. Saya tampilkan {shown}:"
    ]
    for index, row in enumerate(rows[:shown], start=1):
        name = _clean_text(row.get("parentName")) or (
            "Name unavailable" if language == "en" else "Nama belum tersedia"
        )
        email = _clean_text(row.get("email"))
        school = _clean_text(row.get("school"))
        latest_status = _clean_text(row.get("latestAppointmentStatus"))
        details = []
        if email:
            details.append(email)
        if school:
            details.append(f"school: {school}" if language == "en" else f"sekolah: {school}")
        if latest_status:
            details.append(
                f"latest appointment: {latest_status}"
                if language == "en"
                else f"appointment terakhir: {latest_status}"
            )
        suffix = f" ({'; '.join(details)})" if details else ""
        lines.append(f"{index}. {name}{suffix}")
    if paid_total > inspected_count:
        lines.append(
            f"Note: {inspected_count} of {paid_total} paid leads were inspected in this response."
            if language == "en"
            else f"Catatan: {inspected_count} dari {paid_total} lead paid dicek di jawaban ini."
        )
    return "\n".join(lines)


def _extract_student_rows(body: dict[str, Any]) -> list[dict[str, Any]]:
    data = body.get("data")
    if not isinstance(data, dict):
        raise ValueError("service response missing data")
    students = data.get("students")
    if not isinstance(students, list):
        raise ValueError("service response missing students")
    return [student for student in students if isinstance(student, dict)]


def _extract_lead_detail(
    body: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    data = body.get("data")
    if not isinstance(data, dict):
        raise ValueError("service response missing data")
    detail = data.get("detail")
    if not isinstance(detail, dict):
        raise ValueError("service response missing detail")
    lead = detail.get("lead")
    if not isinstance(lead, dict):
        lead = {}
    students = data.get("students")
    if not isinstance(students, list):
        students = []
    return detail, lead, [student for student in students if isinstance(student, dict)]


def _extract_fee_row(body: dict[str, Any]) -> dict[str, Any]:
    data = body.get("data")
    if not isinstance(data, dict):
        raise ValueError("service response missing data")
    amount = data.get("amount")
    if not isinstance(amount, int):
        raise ValueError("service response missing amount")
    return data


def _lead_child_count(
    row: dict[str, Any],
    detail: dict[str, Any],
    students: list[dict[str, Any]],
) -> int:
    detail_count = _safe_int(detail.get("applicantCount"))
    if detail_count > 0:
        return detail_count
    row_count = _safe_int(row.get("applicantCount"))
    if row_count > 0:
        return row_count
    return len(students)


def _format_lead_detail_answer(
    row: dict[str, Any],
    detail: dict[str, Any],
    lead: dict[str, Any],
    students: list[dict[str, Any]],
    total: int,
    language: str,
) -> str:
    name = _first_text(lead, row, "parent_name", "parentName") or (
        "Name unavailable" if language == "en" else "Nama belum tersedia"
    )
    email = _first_text(lead, row, "email")
    mobile = _first_text(lead, row, "mobile", "phone", "phoneNumber", "whatsapp")
    school = _first_text(
        lead,
        row,
        "target_school_preference",
        "targetSchoolPreference",
        "targetSchool",
        "school",
    )
    lead_status = _first_text(lead, row, "status", "leadStatus")
    setup_step = _first_text(lead, detail, "setupStep", "setup_step")
    submitted_at = _first_text(
        detail,
        row,
        "submittedAt",
        "submitted_at",
        "createdAt",
        "created_at",
    )
    application_id = _first_text(detail, row, "applicationId", "application_id")
    application_status = _first_text(detail, row, "applicationStatus", "application_status")
    applicant_count = _lead_child_count(row, detail, students)
    payment_status = _first_text(detail, row, "latestPaymentStatus", "paymentStatus")
    payment_type = _first_text(detail, row, "latestPaymentType", "paymentType")
    payment_amount = detail.get("latestPaymentAmount", row.get("latestPaymentAmount"))
    reference_code = _first_text(lead, row, "reference_code", "referenceCode")
    reference_owner = _first_text(lead, row, "reference_owner_name", "referenceOwnerName")
    campaign = _first_text(lead, row, "campaign_name", "campaignName", "utmCampaign")

    if language == "en":
        lines = [f"Full EOI detail for {name}:"]
        _append_labeled(lines, "Email", email)
        _append_labeled(lines, "Mobile/WhatsApp", mobile)
        _append_labeled(lines, "Target school", school)
        _append_labeled(lines, "Lead status", lead_status)
        _append_labeled(lines, "Submitted", submitted_at)
        _append_labeled(lines, "Setup step", setup_step)
        _append_labeled(lines, "Application", _status_with_id(application_status, application_id))
        if applicant_count > 0:
            lines.append(f"- Registered children: {applicant_count}")
        _append_labeled(
            lines,
            "Latest payment",
            _payment_summary(payment_status, payment_type, payment_amount),
        )
        _append_labeled(lines, "Referral code", reference_code)
        _append_labeled(lines, "Referral owner", reference_owner)
        _append_labeled(lines, "Campaign", campaign)
        if total > 1:
            lines.append(f"Note: {total} matching EOIs found; showing the top result.")
        lines.extend(_format_student_detail_lines(students, language))
        if not students:
            lines.extend(_format_prospective_child_lines(lead, language))
    else:
        lines = [f"Detail EOI lengkap untuk {name}:"]
        _append_labeled(lines, "Email", email)
        _append_labeled(lines, "Mobile/WhatsApp", mobile)
        _append_labeled(lines, "Sekolah tujuan", school)
        _append_labeled(lines, "Status lead", lead_status)
        _append_labeled(lines, "Waktu daftar", submitted_at)
        _append_labeled(lines, "Setup step", setup_step)
        _append_labeled(lines, "Aplikasi", _status_with_id(application_status, application_id))
        if applicant_count > 0:
            lines.append(f"- Jumlah anak terdaftar: {applicant_count}")
        _append_labeled(
            lines,
            "Payment terakhir",
            _payment_summary(payment_status, payment_type, payment_amount),
        )
        _append_labeled(lines, "Kode referral", reference_code)
        _append_labeled(lines, "Pemilik referral", reference_owner)
        _append_labeled(lines, "Campaign", campaign)
        if total > 1:
            lines.append(f"Catatan: ada {total} EOI cocok; saya tampilkan hasil teratas.")
        lines.extend(_format_student_detail_lines(students, language))
        if not students:
            lines.extend(_format_prospective_child_lines(lead, language))

    return "\n".join(lines)


def _format_student_detail_lines(students: list[dict[str, Any]], language: str) -> list[str]:
    if not students:
        return (
            ["Children: no submitted child records yet."]
            if language == "en"
            else ["Anak: belum ada data anak yang sudah disubmit."]
        )

    lines = ["Children:"] if language == "en" else ["Anak:"]
    for index, student in enumerate(students[:5], start=1):
        name = _first_student_text(student, "fullName", "name", "studentName", "childName") or (
            "Name unavailable" if language == "en" else "Nama belum tersedia"
        )
        fields = []
        _append_detail(
            fields,
            "date of birth" if language == "en" else "tanggal lahir",
            student,
        )
        _append_detail(
            fields,
            "age at application" if language == "en" else "usia saat daftar",
            student,
        )
        _append_detail(fields, "current school" if language == "en" else "sekolah asal", student)
        _append_detail(fields, "target grade" if language == "en" else "grade tujuan", student)
        _append_detail(fields, "target school" if language == "en" else "sekolah tujuan", student)
        _append_detail(fields, "mode", student)
        _append_detail(fields, "status", student)
        suffix = f" ({'; '.join(fields)})" if fields else ""
        lines.append(f"{index}. {name}{suffix}")
    return lines


def _append_detail(fields: list[str], label: str, student: dict[str, Any]) -> None:
    key_aliases = {
        "date of birth": ("dateOfBirth", "date_of_birth", "dob", "birthDate"),
        "tanggal lahir": ("dateOfBirth", "date_of_birth", "dob", "birthDate"),
        "age at application": ("ageAtApplication", "age_at_application", "age"),
        "usia saat daftar": ("ageAtApplication", "age_at_application", "age"),
        "current school": ("currentSchool", "current_school", "previousSchool"),
        "sekolah asal": ("currentSchool", "current_school", "previousSchool"),
        "target grade": ("targetGradeLevel", "target_grade_level", "grade", "gradeLevel"),
        "grade tujuan": ("targetGradeLevel", "target_grade_level", "grade", "gradeLevel"),
        "target school": ("targetSchool", "target_school", "school"),
        "sekolah tujuan": ("targetSchool", "target_school", "school"),
        "mode": ("applicationMode",),
        "status": ("applicantStatus", "status"),
    }
    for key in key_aliases[label]:
        raw_value = student.get(key)
        value = _clean_text(raw_value)
        if not value and isinstance(raw_value, int) and not isinstance(raw_value, bool):
            value = str(raw_value)
        if value:
            fields.append(f"{label}: {value}")
            return


def _first_student_text(student: dict[str, Any], *keys: str) -> str:
    for key in keys:
        raw_value = student.get(key)
        value = _clean_text(raw_value)
        if not value and isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            value = str(raw_value)
        if value:
            return value
    return ""


def _format_prospective_child_lines(lead: dict[str, Any], language: str) -> list[str]:
    ages = lead.get("prospective_children_ages")
    birth_dates = lead.get("prospective_children_birth_dates")
    if not isinstance(ages, list) and not isinstance(birth_dates, list):
        return []

    lines = ["EOI child estimate:"] if language == "en" else ["Estimasi anak dari EOI:"]
    max_len = max(
        len(ages) if isinstance(ages, list) else 0,
        len(birth_dates) if isinstance(birth_dates, list) else 0,
    )
    for index in range(max_len):
        fields = []
        if isinstance(ages, list) and index < len(ages) and isinstance(ages[index], int):
            fields.append(f"age: {ages[index]}" if language == "en" else f"usia: {ages[index]}")
        if (
            isinstance(birth_dates, list)
            and index < len(birth_dates)
            and isinstance(birth_dates[index], str)
            and birth_dates[index].strip()
        ):
            label = "birth date" if language == "en" else "tanggal lahir"
            fields.append(f"{label}: {birth_dates[index].strip()}")
        if fields:
            lines.append(f"{index + 1}. {'; '.join(fields)}")
    return lines if len(lines) > 1 else []


def _append_labeled(lines: list[str], label: str, value: Optional[str]) -> None:
    if value:
        lines.append(f"- {label}: {value}")


def _status_with_id(status: Optional[str], item_id: Optional[str]) -> Optional[str]:
    if status and item_id:
        return f"{status} ({item_id})"
    return status or item_id


def _payment_summary(
    status: Optional[str],
    payment_type: Optional[str],
    amount: Any,
) -> Optional[str]:
    parts = []
    if status:
        parts.append(status)
    if payment_type:
        parts.append(payment_type)
    if isinstance(amount, int):
        parts.append(_format_money(amount, "IDR"))
    return "; ".join(parts) if parts else None


def _first_text(primary: dict[str, Any], fallback: dict[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        text = _clean_text(primary.get(key))
        if text:
            return text
    for key in keys:
        text = _clean_text(fallback.get(key))
        if text:
            return text
    return None


def _date_range_from_message(message: str) -> Optional[DateRange]:
    now = _now_jakarta()
    today = now.date()

    relative_range = _relative_range_from_message(message, today)
    if relative_range is not None:
        return relative_range

    if any(term in message for term in ("hari ini", "today")):
        return _single_day_range(today, "hari ini")
    if any(term in message for term in ("kemarin", "yesterday")):
        day = today - timedelta(days=1)
        return _single_day_range(day, f"kemarin ({_format_day_label(day)})")
    if any(term in message for term in ("minggu lalu", "last week")):
        start = today - timedelta(days=today.weekday() + 7)
        end = start + timedelta(days=7)
        end_label = _format_day_label(end - timedelta(days=1))
        return _range_from_dates(
            start,
            end,
            f"minggu lalu ({_format_day_label(start)} - {end_label})",
        )
    if any(term in message for term in ("minggu ini", "this week")):
        start = today - timedelta(days=today.weekday())
        end = start + timedelta(days=7)
        end_label = _format_day_label(end - timedelta(days=1))
        return _range_from_dates(
            start,
            end,
            f"minggu ini ({_format_day_label(start)} - {end_label})",
        )
    if any(term in message for term in ("bulan lalu", "last month")):
        first_this_month = today.replace(day=1)
        last_month_end = first_this_month - timedelta(days=1)
        first_last_month = last_month_end.replace(day=1)
        return _range_from_dates(
            first_last_month,
            first_this_month,
            f"bulan lalu ({ID_MONTH_NAMES[first_last_month.month]} {first_last_month.year})",
        )
    if any(term in message for term in ("bulan ini", "this month")):
        first_this_month = today.replace(day=1)
        next_month = _add_month(first_this_month)
        return _range_from_dates(
            first_this_month,
            next_month,
            f"bulan ini ({ID_MONTH_NAMES[first_this_month.month]} {first_this_month.year})",
        )

    span = _date_span_from_message(message, now.year)
    if span is not None:
        return span

    specific = _specific_date_from_message(message, now.year)
    if specific is not None:
        return _single_day_range(specific, _format_day_label(specific))

    return None


def _relative_range_from_message(message: str, today) -> Optional[DateRange]:
    for parser in (
        _rolling_day_range_from_message,
        _relative_day_range_from_message,
        _relative_week_range_from_message,
        _relative_month_range_from_message,
    ):
        date_range = parser(message, today)
        if date_range is not None:
            return date_range
    return None


def _rolling_day_range_from_message(message: str, today) -> Optional[DateRange]:
    match = re.search(
        r"\b(?:(?:last|past|previous)\s+(?P<count_en>\d{1,3})\s+days|"
        r"(?P<count_id>\d{1,3})\s*hari\s+terakhir)\b",
        message,
    )
    if not match:
        return None

    days = int(match.group("count_en") or match.group("count_id"))
    if days <= 0 or days > 366:
        return None

    start = today - timedelta(days=days - 1)
    return _range_from_dates(
        start,
        today + timedelta(days=1),
        f"{days} hari terakhir ({_format_day_label(start)} - {_format_day_label(today)})",
    )


def _relative_day_range_from_message(message: str, today) -> Optional[DateRange]:
    match = re.search(
        r"\b(?P<count>\d{1,4})\s*(?:hari|day|days)\s*(?:yang\s+)?(?:lalu|ago)\b",
        message,
    )
    if not match:
        return None

    days = int(match.group("count"))
    if days <= 0:
        return None

    day = today - timedelta(days=days)
    return _single_day_range(day, f"{days} hari lalu ({_format_day_label(day)})")


def _relative_week_range_from_message(message: str, today) -> Optional[DateRange]:
    match = re.search(
        r"\b(?P<count>\d{1,3})\s*(?:minggu|week|weeks)\s*(?:yang\s+)?(?:lalu|ago)\b",
        message,
    )
    if not match:
        return None

    weeks = int(match.group("count"))
    if weeks <= 0 or weeks > 104:
        return None

    target = today - timedelta(days=weeks * 7)
    start = target - timedelta(days=target.weekday())
    end = start + timedelta(days=7)
    end_label = _format_day_label(end - timedelta(days=1))
    return _range_from_dates(
        start,
        end,
        f"{weeks} minggu lalu ({_format_day_label(start)} - {end_label})",
    )


def _relative_month_range_from_message(message: str, today) -> Optional[DateRange]:
    match = re.search(
        r"\b(?:(?P<count_id>\d{1,2})\s*bulan\s+(?:yang\s+)?lalu|"
        r"(?P<count_en>\d{1,2})\s*months?\s+ago)\b",
        message,
    )
    if not match:
        return None

    months = int(match.group("count_id") or match.group("count_en"))
    if months <= 0 or months > 24:
        return None

    first_this_month = today.replace(day=1)
    start = _add_months(first_this_month, -months)
    end = _add_month(start)
    return _range_from_dates(
        start,
        end,
        f"{months} bulan lalu ({ID_MONTH_NAMES[start.month]} {start.year})",
    )


def _specific_date_from_message(message: str, default_year: int):
    iso_match = re.search(r"\b(?P<year>20\d{2})-(?P<month>\d{1,2})-(?P<day>\d{1,2})\b", message)
    if iso_match:
        return _safe_date(
            int(iso_match.group("year")),
            int(iso_match.group("month")),
            int(iso_match.group("day")),
        )

    slash_match = re.search(
        r"\b(?P<day>\d{1,2})[/-](?P<month>\d{1,2})(?:[/-](?P<year>\d{2,4}))?\b",
        message,
    )
    if slash_match:
        year = _normalize_year(slash_match.group("year"), default_year)
        return _safe_date(year, int(slash_match.group("month")), int(slash_match.group("day")))

    month_names = "|".join(sorted(MONTH_ALIASES, key=len, reverse=True))
    day_month_match = re.search(
        rf"\b(?P<day>\d{{1,2}})\s+(?P<month>{month_names})(?:\s+(?P<year>\d{{2,4}}))?\b",
        message,
    )
    if day_month_match:
        year = _normalize_year(day_month_match.group("year"), default_year)
        return _safe_date(
            year,
            MONTH_ALIASES[day_month_match.group("month")],
            int(day_month_match.group("day")),
        )

    month_day_match = re.search(
        rf"\b(?P<month>{month_names})\s+(?P<day>\d{{1,2}})(?:,?\s+(?P<year>\d{{2,4}}))?\b",
        message,
    )
    if month_day_match:
        year = _normalize_year(month_day_match.group("year"), default_year)
        return _safe_date(
            year,
            MONTH_ALIASES[month_day_match.group("month")],
            int(month_day_match.group("day")),
        )

    return None


def _date_span_from_message(message: str, default_year: int) -> Optional[DateRange]:
    month_names = "|".join(sorted(MONTH_ALIASES, key=len, reverse=True))
    same_month_match = re.search(
        rf"\b(?P<start>\d{{1,2}})\s*(?:-|sampai|hingga|sd|s/d|to|until)\s*"
        rf"(?P<end>\d{{1,2}})\s+(?P<month>{month_names})"
        rf"(?:\s+(?P<year>\d{{2,4}}))?\b",
        message,
    )
    if same_month_match:
        year = _normalize_year(same_month_match.group("year"), default_year)
        return _date_range_from_parts(
            start_year=year,
            start_month=MONTH_ALIASES[same_month_match.group("month")],
            start_day=int(same_month_match.group("start")),
            end_year=year,
            end_month=MONTH_ALIASES[same_month_match.group("month")],
            end_day=int(same_month_match.group("end")),
            end_year_was_explicit=same_month_match.group("year") is not None,
        )

    day_month_match = re.search(
        rf"\b(?:dari|from)?\s*(?:tanggal\s*)?"
        rf"(?P<start_day>\d{{1,2}})\s+(?P<start_month>{month_names})"
        rf"(?:\s+(?P<start_year>\d{{2,4}}))?\s*"
        rf"(?:-|sampai|hingga|sd|s/d|to|until)\s*(?:tanggal\s*)?"
        rf"(?P<end_day>\d{{1,2}})\s+(?P<end_month>{month_names})"
        rf"(?:\s+(?P<end_year>\d{{2,4}}))?\b",
        message,
    )
    if day_month_match:
        end_year = _normalize_year(day_month_match.group("end_year"), default_year)
        start_year = _normalize_year(day_month_match.group("start_year"), end_year)
        return _date_range_from_parts(
            start_year=start_year,
            start_month=MONTH_ALIASES[day_month_match.group("start_month")],
            start_day=int(day_month_match.group("start_day")),
            end_year=end_year,
            end_month=MONTH_ALIASES[day_month_match.group("end_month")],
            end_day=int(day_month_match.group("end_day")),
            end_year_was_explicit=day_month_match.group("end_year") is not None,
        )

    month_day_match = re.search(
        rf"\b(?:from\s+)?(?P<start_month>{month_names})\s+"
        rf"(?P<start_day>\d{{1,2}})(?:,?\s+(?P<start_year>\d{{2,4}}))?\s*"
        rf"(?:-|to|until|sampai|hingga|sd|s/d)\s*"
        rf"(?P<end_month>{month_names})\s+(?P<end_day>\d{{1,2}})"
        rf"(?:,?\s+(?P<end_year>\d{{2,4}}))?\b",
        message,
    )
    if month_day_match:
        end_year = _normalize_year(month_day_match.group("end_year"), default_year)
        start_year = _normalize_year(month_day_match.group("start_year"), end_year)
        return _date_range_from_parts(
            start_year=start_year,
            start_month=MONTH_ALIASES[month_day_match.group("start_month")],
            start_day=int(month_day_match.group("start_day")),
            end_year=end_year,
            end_month=MONTH_ALIASES[month_day_match.group("end_month")],
            end_day=int(month_day_match.group("end_day")),
            end_year_was_explicit=month_day_match.group("end_year") is not None,
        )

    return None


def _date_range_from_parts(
    *,
    start_year: int,
    start_month: int,
    start_day: int,
    end_year: int,
    end_month: int,
    end_day: int,
    end_year_was_explicit: bool,
) -> Optional[DateRange]:
    start = _safe_date(start_year, start_month, start_day)
    end = _safe_date(end_year, end_month, end_day)
    if (
        start is not None
        and end is not None
        and end < start
        and not end_year_was_explicit
        and end_month < start_month
    ):
        end = _safe_date(end_year + 1, end_month, end_day)
    if start is None or end is None or end < start:
        return None
    return _range_from_dates(
        start,
        end + timedelta(days=1),
        f"{_format_day_label(start)} - {_format_day_label(end)}",
    )


def _date_scope(date_range: Optional[DateRange], language: str) -> str:
    if date_range is None:
        return ""
    if language != "en":
        return f" {date_range.label}"
    return f" on {_format_date_range_label_en(date_range)}"


def _format_date_range_label_en(date_range: DateRange) -> str:
    start = date_range.start.astimezone(SCHOOL_TIME_ZONE).date()
    end = date_range.end.astimezone(SCHOOL_TIME_ZONE).date()
    if start == end:
        return _format_day_label_en(start)
    return f"{_format_day_label_en(start)} to {_format_day_label_en(end)}"


def _single_day_range(day, label: str) -> DateRange:
    return _range_from_dates(day, day + timedelta(days=1), label)


def _range_from_dates(start_date, end_date, label: str) -> DateRange:
    start = datetime.combine(start_date, datetime.min.time(), tzinfo=SCHOOL_TIME_ZONE)
    end = datetime.combine(end_date, datetime.min.time(), tzinfo=SCHOOL_TIME_ZONE) - timedelta(
        milliseconds=1
    )
    return DateRange(start=start, end=end, label=label)


def _add_month(value):
    if value.month == 12:
        return value.replace(year=value.year + 1, month=1, day=1)
    return value.replace(month=value.month + 1, day=1)


def _add_months(value, months: int):
    month_index = value.year * 12 + (value.month - 1) + months
    year, month_zero = divmod(month_index, 12)
    return value.replace(year=year, month=month_zero + 1, day=1)


def _format_day_label(day) -> str:
    return f"{day.day} {ID_MONTH_NAMES[day.month]} {day.year}"


def _format_day_label_en(day) -> str:
    month_names = {
        1: "January",
        2: "February",
        3: "March",
        4: "April",
        5: "May",
        6: "June",
        7: "July",
        8: "August",
        9: "September",
        10: "October",
        11: "November",
        12: "December",
    }
    return f"{month_names[day.month]} {day.day}, {day.year}"


def _format_service_datetime(value: str, language: str) -> str:
    if not value:
        return ""
    normalized = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized).astimezone(SCHOOL_TIME_ZONE)
    except ValueError:
        return value
    if language == "en":
        day = _format_day_label_en(parsed.date())
        return f"{day} {parsed:%H:%M} WIB"
    return f"{_format_day_label(parsed.date())} {parsed:%H:%M} WIB"


def _asks_for_current_date(message: str) -> bool:
    direct_phrases = (
        "what day is today",
        "what date is today",
        "what is the date today",
        "today's date",
        "todays date",
        "hari apa hari ini",
        "tanggal berapa hari ini",
        "hari ini hari apa",
        "hari ini tanggal berapa",
        "sekarang tanggal berapa",
    )
    if any(phrase in message for phrase in direct_phrases):
        return True
    has_today = "today" in message or "hari ini" in message
    asks_day_or_date = any(term in message for term in ("day", "date", "hari", "tanggal"))
    operational_terms = (
        "eoi",
        "lead",
        "payment",
        "pembayaran",
        "pendaftar",
        "daftar",
        "mendaftar",
        "terdaftar",
        "registrasi",
        "registration",
        "registered",
        "admission",
        "admissions",
    )
    return has_today and asks_day_or_date and not any(term in message for term in operational_terms)


def _normalize_year(value: Optional[str], default_year: int) -> int:
    if not value:
        return default_year
    year = int(value)
    return 2000 + year if year < 100 else year


def _safe_date(year: int, month: int, day: int):
    try:
        return datetime(year, month, day, tzinfo=SCHOOL_TIME_ZONE).date()
    except ValueError:
        return None


def _now_jakarta() -> datetime:
    return datetime.now(SCHOOL_TIME_ZONE)


def _asks_for_eoi_count(message: str) -> bool:
    count_terms = ("berapa", "total", "jumlah", "count", "how many", "number of")
    eoi_terms = (
        "eoi",
        "email",
        "lead",
        "pendaftar",
        "terdaftar",
        "daftar",
        "mendaftar",
        "registrasi",
        "registration",
        "registered",
        "enquiry",
        "enquiries",
        "inquiry",
        "inquiries",
    )
    existence_match = re.search(
        r"\bada\s+(?:berapa\s+)?(?:eoi|lead|pendaftar|registrasi|registration|enquir(?:y|ies)|inquir(?:y|ies))\b",
        message,
    )
    if existence_match:
        return True
    return any(term in message for term in count_terms) and any(
        term in message for term in eoi_terms
    )


def _asks_for_admissions_payments_report(message: str) -> bool:
    report_terms = (
        "report",
        "laporan",
        "export",
        "download",
        "excel",
        "xlsx",
        "pdf",
        "word",
        "docx",
        "markdown",
        "spreadsheet",
        "table",
        "tabel",
        "show me",
        "tampilkan",
        "lihat",
        "list",
        "daftar",
    )
    eoi_terms = (
        "eoi",
        "lead",
        "admission",
        "admissions",
        "pendaftar",
        "pendaftaran",
        "registrasi",
        "registration",
    )
    payment_terms = (
        "payment",
        "payments",
        "pembayaran",
        "tagihan",
        "invoice",
        "finance",
    )
    has_eoi = any(term in message for term in eoi_terms)
    has_payment = any(term in message for term in payment_terms)
    has_report = any(term in message for term in report_terms)
    return has_eoi and has_payment and has_report


def _asks_for_operations_brief(message: str) -> bool:
    brief_terms = (
        "brief",
        "briefing",
        "ringkasan",
        "rangkuman",
        "summary",
        "snapshot",
        "insight",
        "prioritas",
        "priority",
        "fokus",
        "focus",
        "apa yang harus",
        "what should",
        "owner update",
        "update owner",
        "operasional",
        "operations",
        "ops",
    )
    operations_terms = (
        "hari ini",
        "today",
        "owner",
        "admission",
        "admissions",
        "eoi",
        "lead",
        "payment",
        "pembayaran",
        "finance",
        "operasional",
        "operations",
        "ops",
    )
    return any(term in message for term in brief_terms) and any(
        term in message for term in operations_terms
    )


def _asks_for_contextual_report_export(message: str) -> bool:
    export_terms = (
        "report",
        "laporan",
        "export",
        "download",
        "excel",
        "xlsx",
        "pdf",
        "word",
        "docx",
        "markdown",
        "spreadsheet",
        "table",
        "tabel",
        "convert",
        "konversi",
        "ubah",
        "jadikan",
        "bikin file",
        "buat file",
        "ke pdf",
    )
    return any(term in message for term in export_terms)


def _asks_for_admission_lead_identity(message: str) -> bool:
    identity_terms = (
        "siapa",
        "nama",
        "email",
        "who",
        "name",
        "list",
        "show",
        "tampilkan",
        "lihat",
        "yang daftar",
        "yang mendaftar",
        "yang terdaftar",
        "registered people",
        "registered parents",
    )
    lead_terms = (
        "eoi",
        "lead",
        "pendaftar",
        "daftar",
        "mendaftar",
        "registrasi",
        "registration",
        "registered",
        "enquiry",
        "enquiries",
        "inquiry",
        "inquiries",
    )
    return any(term in message for term in identity_terms) and any(
        term in message for term in lead_terms
    )


def _asks_for_admission_funnel(message: str) -> bool:
    strong_terms = ("funnel", "corong konversi", "pipeline lead", "pipeline marketing")
    if any(term in message for term in strong_terms):
        return True
    step_terms = (
        "per step",
        "per langkah",
        "per tahap",
        "tiap step",
        "tiap tahap",
        "setiap step",
        "setiap tahap",
        "breakdown step",
        "sebaran step",
    )
    lead_terms = ("lead", "eoi", "pendaftar", "calon")
    return any(term in message for term in step_terms) and any(
        term in message for term in lead_terms
    )


def _asks_for_stuck_leads(message: str) -> bool:
    stuck_terms = (
        "stuck",
        "macet",
        "mandek",
        "mandeg",
        "nyangkut",
        "tertahan",
        "stalled",
        "tidak bergerak",
        "gak bergerak",
        "not moving",
        "no progress",
        "belum lanjut",
    )
    lead_terms = ("lead", "eoi", "pendaftar", "calon", "funnel", "step", "tahap", "pipeline")
    return any(term in message for term in stuck_terms) and any(
        term in message for term in lead_terms
    )


def _asks_for_paid_leads_without_appointment(message: str) -> bool:
    paid_terms = (
        "paid",
        "lunas",
        "sudah bayar",
        "sudah payment",
        "already paid",
        "lead paid",
        "eoi paid",
    )
    missing_terms = (
        "without appointment",
        "without booking",
        "without schedule",
        "no appointment",
        "no booking",
        "no schedule",
        "not booked",
        "not scheduled",
        "tanpa appointment",
        "tanpa booking",
        "tanpa jadwal",
        "belum appointment",
        "belum ada appointment",
        "belum booked",
        "belum booking",
        "belum dijadwalkan",
    )
    lead_terms = (
        "lead",
        "leads",
        "eoi",
        "pendaftar",
        "registrasi",
        "registration",
        "keluarga",
    )
    return (
        any(term in message for term in paid_terms)
        and any(term in message for term in missing_terms)
        and any(term in message for term in lead_terms)
    )


def _asks_for_appointment_list(message: str) -> bool:
    appointment_terms = (
        "appointment",
        "appointments",
        "booking",
        "bookings",
        "calendar",
        "calendly",
        "google calendar",
        "jadwal",
        "schedule",
        "scheduling",
        "consultation",
        "konsultasi",
        "campus tour",
        "interview",
    )
    list_terms = (
        "list",
        "show",
        "lihat",
        "tampilkan",
        "daftar",
        "ada",
        "hari ini",
        "today",
        "besok",
        "tomorrow",
        "minggu ini",
        "this week",
        "bulan ini",
        "this month",
        "siapa",
        "who",
    )
    return any(term in message for term in appointment_terms) and any(
        term in message for term in list_terms
    )


def _asks_for_lead_child_count(message: str) -> bool:
    count_terms = ("berapa", "jumlah", "count", "how many", "number of")
    child_terms = ("anak", "siswa", "murid", "student", "students", "child", "children", "kid")
    lead_terms = (
        "eoi",
        "lead",
        "admission",
        "admissions",
        "daftarin",
        "mendaftarkan",
        "didaftarkan",
        "applicant",
        "applicants",
    )
    return (
        any(term in message for term in count_terms)
        and any(term in message for term in child_terms)
        and any(term in message for term in lead_terms)
    )


def _asks_for_lead_child_identity(message: str) -> bool:
    identity_terms = ("siapa", "nama", "who", "name", "list", "daftar")
    child_terms = (
        "anak",
        "anaknya",
        "siswa",
        "murid",
        "child",
        "children",
        "kid",
    )
    return any(term in message for term in identity_terms) and any(
        term in message for term in child_terms
    )


def _asks_for_contextual_lead_identity(message: str) -> bool:
    followup_terms = (
        "siapa orang itu",
        "siapa",
        "siapa itu",
        "orang itu siapa",
        "orangnya siapa",
        "siapa saja",
        "siapa aja",
        "nama mereka",
        "tampilkan orangnya",
        "show them",
        "list them",
        "who is it",
        "who are they",
        "who registered",
    )
    if any(term in message for term in followup_terms):
        return True

    lead_terms = (
        "eoi",
        "lead",
        "pendaftar",
        "daftar",
        "mendaftar",
        "terdaftar",
        "registrasi",
        "registration",
        "registered",
        "applicant",
        "applicants",
    )
    contextual_subject_terms = ("yang", "mereka", "orang", "parent", "parents")
    return any(term in message for term in contextual_subject_terms) and any(
        term in message for term in lead_terms
    )


def _asks_for_contextual_lead_detail(message: str) -> bool:
    followup_terms = (
        "detail",
        "detailnya",
        "lihat detail",
        "lihat datanya",
        "mau lihat",
        "info lengkap",
        "lebih lengkap",
        "lengkapnya",
        "tampilkan detail",
        "show detail",
        "show details",
        "more detail",
        "more details",
        "data lengkap",
    )
    return any(term in message for term in followup_terms)


def _asks_for_contextual_period_followup(message: str) -> bool:
    return _date_range_from_message(message) is not None


def _asks_for_contextual_lead_child_identity(message: str) -> bool:
    followup_terms = (
        "siapa",
        "siapa anaknya",
        "anaknya siapa",
        "nama anaknya",
        "list anaknya",
        "tampilkan anaknya",
        "who",
        "who are they",
        "list them",
    )
    return any(term == message.strip() or term in message for term in followup_terms)


def _asks_for_contextual_payment_review_list(message: str) -> bool:
    stripped = message.strip()
    followup_terms = (
        "siapa",
        "siapa aja",
        "siapa saja",
        "yang mana",
        "mana aja",
        "list",
        "daftar",
        "tampilkan",
        "detail",
        "detailnya",
        "show",
        "show details",
        "who",
        "which",
        "which ones",
    )
    return any(term == stripped or term in message for term in followup_terms)


def _asks_for_contextual_payment_review_detail(message: str) -> bool:
    stripped = message.strip()
    detail_terms = (
        "detail",
        "detailnya",
        "detail pembayaran",
        "detail payment",
        "lihat detail",
        "lihat datanya",
        "data lengkap",
        "full detail",
        "show detail",
        "show details",
        "open detail",
    )
    return any(term == stripped or term in message for term in detail_terms)


def _thread_context(payload: ChatRequest) -> dict[str, Any]:
    context = payload.metadata.get(THREAD_CONTEXT_METADATA_KEY)
    return _compact_thread_context(context) if isinstance(context, dict) else {}


def _compact_thread_context(value: dict[str, Any]) -> dict[str, Any]:
    context: dict[str, Any] = {"version": THREAD_CONTEXT_VERSION}
    last_ok_tool = value.get("lastOkTool")
    if isinstance(last_ok_tool, str) and last_ok_tool:
        context["lastOkTool"] = last_ok_tool

    recent_ok_tools = _dedupe_recent_tools(_context_recent_ok_tools(value))
    if recent_ok_tools:
        context["recentOkTools"] = recent_ok_tools

    last_date_range = value.get("lastDateRange")
    if isinstance(last_date_range, dict):
        date_range = {
            "start": last_date_range.get("start"),
            "end": last_date_range.get("end"),
            "label": last_date_range.get("label"),
        }
        if all(isinstance(item, str) and item for item in date_range.values()):
            context["lastDateRange"] = date_range

    last_payment_status = _normalize_payment_status(value.get("lastPaymentStatus"))
    if last_payment_status is not None:
        context["lastPaymentStatus"] = last_payment_status

    last_lead_query = value.get("lastLeadQuery")
    if isinstance(last_lead_query, str) and last_lead_query.strip():
        context["lastLeadQuery"] = _clean_search_query(last_lead_query)[:128]

    if value.get("reportable") is True:
        context["reportable"] = True

    audit_events = _compact_audit_events(_context_audit_events(value))
    if audit_events:
        context["auditEvents"] = audit_events
    return context


def _context_recent_ok_tools(context: dict[str, Any]) -> list[str]:
    tools: list[str] = []
    recent = context.get("recentOkTools")
    if isinstance(recent, list):
        tools.extend(tool for tool in recent if isinstance(tool, str) and tool)
    last_tool = context.get("lastOkTool")
    if isinstance(last_tool, str) and last_tool:
        tools.append(last_tool)
    return _dedupe_recent_tools(tools)


def _context_audit_events(context: dict[str, Any]) -> list[dict[str, Any]]:
    events = context.get("auditEvents")
    if not isinstance(events, list):
        return []
    return [event for event in events if isinstance(event, dict)]


def _compact_audit_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for event in events:
        clean_event: dict[str, Any] = {}
        for key in ("id", "createdAt", "actorRole", "tool", "status", "dateRangeLabel"):
            value = event.get(key)
            if isinstance(value, str) and value:
                clean_event[key] = value[:160]
        source_kinds = event.get("sourceKinds")
        if isinstance(source_kinds, list):
            clean_event["sourceKinds"] = [
                value[:64] for value in source_kinds if isinstance(value, str) and value
            ][:8]
        if all(key in clean_event for key in ("id", "createdAt", "actorRole", "tool", "status")):
            compacted.append(clean_event)
    return compacted[-THREAD_CONTEXT_MAX_AUDIT_EVENTS:]


def _dedupe_recent_tools(tools: list[str]) -> list[str]:
    result: list[str] = []
    for tool in tools:
        if not isinstance(tool, str) or not tool:
            continue
        if tool in result:
            result.remove(tool)
        result.append(tool)
    return result[-THREAD_CONTEXT_MAX_TOOLS:]


def _reportable_tool_names() -> set[str]:
    return {
        "report.admissions_payments",
        "admission.admin_leads_count",
        "admission.admin_leads_list",
        "admission.admin_lead_detail",
        "admission.admin_lead_child_count",
        "admission.admin_lead_students_list",
        "admission.admin_appointments_list",
        "admission.admin_paid_leads_without_appointment",
        "payment.admin_review_count",
        "payment.admin_review_detail",
        "payment.admin_reviews_list",
        "payment.application_fee_quote",
    }


def _auditable_tool_names() -> set[str]:
    return _reportable_tool_names() | {"ops.daily_brief"}


def _audit_events_for_response(
    payload: ChatRequest,
    response: Any,
    date_range: Optional[DateRange],
) -> list[dict[str, Any]]:
    now = _now_jakarta().astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    actor_role = (
        payload.actor_role.value
        if isinstance(payload.actor_role, ActorRole)
        else str(payload.actor_role)
    )
    source_kinds = sorted(
        {
            source.kind
            for source in getattr(response, "sources", [])
            if isinstance(getattr(source, "kind", None), str) and source.kind
        }
    )
    events = []
    for tool in getattr(response, "tool_calls", []):
        name = getattr(tool, "name", None)
        status = getattr(tool, "status", None)
        if not isinstance(name, str) or name not in _auditable_tool_names():
            continue
        if not isinstance(status, str) or not status:
            continue
        event = {
            "id": str(uuid4()),
            "createdAt": now,
            "actorRole": actor_role,
            "tool": name,
            "status": status,
            "sourceKinds": source_kinds[:8],
        }
        if date_range is not None:
            event["dateRangeLabel"] = date_range.label
        events.append(event)
    return events


def _serialize_date_range(date_range: DateRange) -> dict[str, str]:
    return {
        "start": date_range.start.isoformat(),
        "end": date_range.end.isoformat(),
        "label": date_range.label,
    }


def _date_range_from_thread_context(payload: ChatRequest) -> Optional[DateRange]:
    raw = _thread_context(payload).get("lastDateRange")
    if not isinstance(raw, dict):
        return None
    start = _parse_context_datetime(raw.get("start"))
    end = _parse_context_datetime(raw.get("end"))
    label = raw.get("label")
    if start is None or end is None or not isinstance(label, str) or not label:
        return None
    return DateRange(start=start, end=end, label=label)


def _parse_context_datetime(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=SCHOOL_TIME_ZONE)
    return parsed


def _history_has_tool_call(payload: ChatRequest, tool_name: str) -> bool:
    if tool_name in _context_recent_ok_tools(_thread_context(payload)):
        return True
    for turn in payload.history[-10:]:
        if any(tool.name == tool_name and tool.status == "ok" for tool in turn.tool_calls):
            return True
    return False


def _history_has_reportable_tool_call(payload: ChatRequest) -> bool:
    reportable_tools = _reportable_tool_names()
    context = _thread_context(payload)
    if context.get("reportable") is True:
        return True
    if any(tool in reportable_tools for tool in _context_recent_ok_tools(context)):
        return True
    for turn in payload.history[-10:]:
        if any(tool.name in reportable_tools and tool.status == "ok" for tool in turn.tool_calls):
            return True
    return False


def _last_ok_tool_call(payload: ChatRequest) -> Optional[str]:
    context = _thread_context(payload)
    last_tool = context.get("lastOkTool")
    if isinstance(last_tool, str) and last_tool:
        return last_tool
    for turn in reversed(payload.history[-10:]):
        for tool in reversed(turn.tool_calls):
            if tool.status == "ok":
                return tool.name
    return None


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().split())


def _safe_int(value: Any) -> int:
    return value if isinstance(value, int) else 0


def _lead_search_query_from_context(payload: ChatRequest, lowered_message: str) -> str:
    query = _lead_search_query_from_message(lowered_message)
    if query:
        return query

    index = _lead_list_index_from_message(lowered_message)
    if index is not None:
        for turn in reversed(payload.history[-10:]):
            if turn.role != "assistant":
                continue
            query = _lead_search_query_from_assistant_list(turn.content, index)
            if query:
                return query

    context = _thread_context(payload)
    query = context.get("lastLeadQuery")
    if isinstance(query, str) and query.strip():
        return _clean_search_query(query)

    for turn in reversed(payload.history[-10:]):
        if turn.role == "user":
            query = _lead_search_query_from_message(turn.content.casefold())
            if query:
                return query
        if turn.role == "assistant":
            query = _lead_search_query_from_assistant(turn.content)
            if query:
                return query
    return ""


def _lead_search_query_from_message(message: str) -> str:
    original = " ".join(message.strip().split())
    if not original:
        return ""

    patterns = (
        r"^(?P<name>.+?)\s+(?:di|dalam|in)\s+(?:eoi|lead|admission|admissions)\b",
        r"^(?P<name>.+?)\s+(?:dia|mereka)?\s*(?:daftarin|mendaftarkan|didaftarkan)\b",
        r"^(?P<name>.+?)\s+(?:punya|memiliki)\s+(?:berapa\s+)?(?:anak|siswa|murid)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, original, flags=re.IGNORECASE)
        if match:
            return _clean_search_query(match.group("name"))

    if "@" in original:
        tokens = [token for token in re.split(r"\s+", original) if "@" in token]
        return _clean_search_query(tokens[0]) if tokens else ""
    return ""


def _lead_search_query_from_assistant(message: str) -> str:
    detail_match = re.search(
        r"^(?:Detail EOI lengkap untuk|Full EOI detail for)\s+([^:\n]+):",
        message,
        flags=re.MULTILINE,
    )
    if detail_match:
        return _clean_search_query(detail_match.group(1))
    table_match = re.search(r"^\|\s*\d+\s*\|\s*([^|\n]+?)\s*\|", message, flags=re.MULTILINE)
    if table_match:
        return _clean_search_query(table_match.group(1))
    match = re.search(r"^\s*\d+\.\s+([^(\n]+)", message, flags=re.MULTILINE)
    if match:
        return _clean_search_query(match.group(1))
    match = re.search(
        r"^(.+?)\s+(?:mendaftarkan|registered|does not have|belum punya data anak)",
        message,
    )
    if match:
        return _clean_search_query(match.group(1))
    return ""


def _lead_search_query_from_assistant_list(message: str, index: int) -> str:
    if index <= 0:
        return ""

    table_rows = re.findall(r"^\|\s*(\d+)\s*\|\s*([^|\n]+?)\s*\|", message, flags=re.MULTILINE)
    for raw_index, raw_name in table_rows:
        if int(raw_index) == index:
            return _clean_search_query(raw_name)

    list_rows = re.findall(r"^\s*(\d+)\.\s+([^(\n]+)", message, flags=re.MULTILINE)
    for raw_index, raw_name in list_rows:
        if int(raw_index) == index:
            return _clean_search_query(raw_name)
    return ""


def _lead_list_index_from_message(message: str) -> Optional[int]:
    ordinal_aliases = {
        "pertama": 1,
        "kesatu": 1,
        "kedua": 2,
        "ketiga": 3,
        "keempat": 4,
        "kelima": 5,
        "first": 1,
        "second": 2,
        "third": 3,
        "fourth": 4,
        "fifth": 5,
    }
    match = re.search(r"\b(?:nomor|no\.?|number|urutan|yang ke|ke-?)\s*(\d{1,2})\b", message)
    if match:
        index = int(match.group(1))
        return index if 1 <= index <= 20 else None

    for word, index in ordinal_aliases.items():
        if re.search(rf"\b(?:yang\s+)?{word}\b", message):
            return index
    return None


def _payment_list_index_from_message(message: str) -> Optional[int]:
    return _lead_list_index_from_message(message)


def _payment_search_query_from_context(payload: ChatRequest, lowered_message: str) -> str:
    query = _payment_search_query_from_message(lowered_message)
    if query:
        return query

    index = _payment_list_index_from_message(lowered_message)
    if index is not None:
        for turn in reversed(payload.history[-10:]):
            if turn.role != "assistant":
                continue
            query = _payment_search_query_from_assistant_table(turn.content, index)
            if query:
                return query

    for turn in reversed(payload.history[-10:]):
        if turn.role == "user":
            query = _payment_search_query_from_message(turn.content.casefold())
            if query:
                return query
        if turn.role == "assistant":
            query = _payment_search_query_from_assistant_table(turn.content, 1)
            if query:
                return query
    return ""


def _payment_search_query_from_message(message: str) -> str:
    original = " ".join(message.strip().split())
    if not original:
        return ""
    if "@" in original:
        tokens = [token for token in re.split(r"\s+", original) if "@" in token]
        return _clean_payment_search_query(tokens[0]) if tokens else ""

    payment_id_match = re.search(r"\b(?P<payment_id>pay[-_\w]+)\b", original, re.IGNORECASE)
    if payment_id_match:
        return _clean_payment_search_query(payment_id_match.group("payment_id"))

    patterns = (
        r"^(?P<query>.+?)\s+(?:payment|pembayaran|invoice|tagihan)\b",
        r"^(?:detail|detailnya|show detail|show details|lihat detail)\s+(?P<query>.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, original, flags=re.IGNORECASE)
        if match:
            return _clean_payment_search_query(match.group("query"))
    return ""


def _payment_search_query_from_assistant_table(message: str, index: int) -> str:
    if index <= 0:
        return ""
    rows = re.findall(
        r"^\|\s*(\d+)\s*\|\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*\|",
        message,
        flags=re.MULTILINE,
    )
    for raw_index, raw_parent, raw_email in rows:
        if int(raw_index) != index:
            continue
        email = _clean_search_query(raw_email)
        if email and email != "-":
            return email
        return _clean_payment_search_query(raw_parent)
    return ""


def _clean_payment_search_query(value: str) -> str:
    cleaned = _clean_search_query(value)
    cleaned = re.sub(
        r"\b(?:detail|detailnya|payment|payments|pembayaran|tagihan|invoice|invoices|"
        r"bukti|proof|review|data)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    return " ".join(cleaned.strip(" ?.,:;()[]{}").split())


def _select_payment_review_row(
    rows: list[dict[str, Any]],
    index: Optional[int],
    search: str,
) -> Optional[dict[str, Any]]:
    if not rows:
        return None
    if index is not None:
        return rows[index - 1] if 1 <= index <= len(rows) else None
    if search:
        lowered = search.casefold()
        for row in rows:
            if any(
                _clean_text(row.get(key)).casefold() == lowered
                for key in ("paymentId", "parentEmail", "leadId")
            ):
                return row
        return rows[0]
    return rows[0] if len(rows) == 1 else None


def _clean_search_query(value: str) -> str:
    cleaned = re.sub(
        r"\b(?:berapa|jumlah|anak|siswa|murid|child|children|student|students|eoi|lead)\b",
        " ",
        value,
        flags=re.IGNORECASE,
    )
    return " ".join(cleaned.strip(" ?.,:;()[]{}").split())


def _asks_for_payment_review_count(message: str) -> bool:
    count_terms = ("berapa", "total", "jumlah", "count", "how many", "number of")
    payment_terms = ("payment", "pembayaran", "tagihan", "invoice", "manual transfer")
    review_terms = (
        "pending",
        "menunggu",
        "verifikasi",
        "verification",
        "review",
        "cek finance",
        "sampai",
        "masuk",
        "bukti",
        "proof",
    )
    if not any(term in message for term in payment_terms):
        return False
    if re.search(r"\bada\s+(?:payment|payments|pembayaran|tagihan|invoice)\b", message):
        return True
    casual_payment_pattern = (
        r"\b(?:payment|payments|pembayaran|tagihan|invoice)\s+"
        r"(?:gak|nggak|ga|tidak|hari ini|today)\b"
    )
    if re.search(casual_payment_pattern, message):
        return True
    return any(term in message for term in count_terms) or any(
        term in message for term in review_terms
    )


def _asks_for_payment_review_list(message: str) -> bool:
    payment_terms = (
        "payment",
        "payments",
        "pembayaran",
        "tagihan",
        "invoice",
        "manual transfer",
        "bukti bayar",
        "bukti pembayaran",
    )
    list_terms = (
        "siapa",
        "siapa aja",
        "siapa saja",
        "yang mana",
        "mana aja",
        "list",
        "daftar",
        "tampilkan",
        "show",
        "detail",
        "details",
        "who",
        "which",
    )
    if not any(term in message for term in payment_terms):
        return False
    return any(term in message for term in list_terms)


def _asks_for_payment_review_detail(message: str) -> bool:
    payment_terms = (
        "payment",
        "payments",
        "pembayaran",
        "tagihan",
        "invoice",
        "manual transfer",
        "bukti bayar",
        "bukti pembayaran",
    )
    detail_terms = (
        "detail",
        "detailnya",
        "lengkap",
        "data lengkap",
        "lihat detail",
        "show detail",
        "show details",
        "open detail",
        "bukti",
        "proof",
    )
    if not any(term in message for term in payment_terms):
        return False
    return any(term in message for term in detail_terms)


def _asks_for_payment_application_fee(message: str) -> bool:
    price_terms = ("harga", "biaya", "fee", "tarif", "cost", "price")
    admission_terms = (
        "admission",
        "admissions",
        "pendaftaran",
        "registrasi",
        "application",
        "application fee",
    )
    return any(term in message for term in price_terms) and any(
        term in message for term in admission_terms
    )


def _payment_status_from_message(message: str) -> str:
    if "underpaid" in message or "kurang bayar" in message:
        return "underpaid"
    if "rejected" in message or "ditolak" in message:
        return "rejected"
    if "paid" in message or "lunas" in message or "approved" in message:
        return "paid"
    return "pending_verification"


def _payment_status_for_request(
    payload: ChatRequest,
    lowered_message: str,
    status_override: Optional[str],
) -> str:
    if status_override is not None:
        return status_override
    explicit_status = _explicit_payment_status_from_message(lowered_message)
    if explicit_status is not None:
        return explicit_status
    recent_status = _payment_status_from_recent_history(payload)
    if recent_status is not None:
        return recent_status
    return _payment_status_from_message(lowered_message)


def _contextual_payment_status(payload: ChatRequest, lowered_message: str) -> Optional[str]:
    explicit_status = _explicit_payment_status_from_message(lowered_message)
    if explicit_status is not None:
        return explicit_status
    context_status = _normalize_payment_status(_thread_context(payload).get("lastPaymentStatus"))
    if context_status is not None:
        return context_status
    return _payment_status_from_recent_history(payload)


def _payment_status_from_recent_history(payload: ChatRequest) -> Optional[str]:
    context_status = _normalize_payment_status(_thread_context(payload).get("lastPaymentStatus"))
    if context_status is not None:
        return context_status
    for turn in reversed(payload.history[-8:]):
        if turn.role != "user":
            continue
        status = _explicit_payment_status_from_message(turn.content.casefold())
        if status is not None:
            return status
    return None


def _explicit_payment_status_from_message(message: str) -> Optional[str]:
    status_terms = (
        "underpaid",
        "kurang bayar",
        "rejected",
        "ditolak",
        "paid",
        "lunas",
        "approved",
        "pending",
        "menunggu",
        "verification",
        "verifikasi",
    )
    if not any(term in message for term in status_terms):
        return None
    return _payment_status_from_message(message)


def _asks_for_all_time(message: str) -> bool:
    all_time_terms = (
        "all time",
        "all-time",
        "all of time",
        "semua waktu",
        "semua data",
        "seluruh waktu",
        "dari awal",
        "sejak awal",
    )
    return any(term in message for term in all_time_terms)


def _payment_status_label(status: str, language: str = "id") -> str:
    if language == "en":
        if status == "pending_verification":
            return "pending verification"
        if status == "paid":
            return "already paid"
        if status == "rejected":
            return "rejected"
        if status == "underpaid":
            return "underpaid"
        return f"with status {status}"
    if status == "pending_verification":
        return "yang menunggu verifikasi"
    if status == "paid":
        return "yang sudah lunas"
    if status == "rejected":
        return "yang ditolak"
    if status == "underpaid":
        return "yang kurang bayar"
    return f"dengan status {status}"


def _payment_type_from_message(message: str) -> str:
    if "enrolment" in message or "enrollment" in message:
        return "enrolment_fee"
    return "application_fee"


def _payment_type_label(payment_type: str, language: str = "id") -> str:
    if language == "en":
        if payment_type == "enrolment_fee":
            return "enrolment fee"
        if payment_type == "application_fee":
            return "application fee"
        return payment_type.replace("_", " ")
    if payment_type == "enrolment_fee":
        return "biaya enrolment"
    if payment_type == "application_fee":
        return "biaya pendaftaran"
    return payment_type.replace("_", " ")


def _school_codes_from_message(message: str) -> list[str]:
    codes = [code for code in DEFAULT_SCHOOL_CODES if code.casefold() in message]
    return codes or list(DEFAULT_SCHOOL_CODES)


def _format_money(amount: Any, currency: Any) -> str:
    if not isinstance(amount, int):
        raise ValueError("invalid amount")
    currency_text = currency if isinstance(currency, str) and currency.strip() else "IDR"
    if currency_text.upper() == "IDR":
        return f"Rp {amount:,}".replace(",", ".")
    return f"{currency_text.upper()} {amount:,}"


def _answer_language(payload: ChatRequest, lowered_message: str) -> str:
    if payload.locale.casefold().startswith("en"):
        return "en"
    if _translation_target_language(lowered_message, payload.locale) == "en":
        return "en"
    english_terms = (
        "how many",
        "how much",
        "what is",
        "what are",
        "what day",
        "what date",
        "who is",
        "who are",
        "which",
        "show me",
        "show the",
        "list the",
        "more detail",
        "more details",
        "full detail",
        "show details",
        "details",
        "registered",
        "pending verification",
        "application fee",
        "translate",
        "english",
        "in english",
        "today",
        "children",
        "student",
        "students",
    )
    return "en" if any(term in lowered_message for term in english_terms) else "id"


async def _context_translation_answer(
    payload: ChatRequest,
    settings: Settings,
    authorization: Optional[str],
    lowered_message: str,
) -> Optional[ToolAnswer]:
    previous_message = _previous_user_message_for_translation(payload)
    target_language = _translation_target_language(lowered_message, payload.locale)
    language = "en" if target_language == "en" else "id"
    if not previous_message:
        answer = (
            "I need a previous question in this thread before I can translate it."
            if language == "en"
            else "Saya perlu pertanyaan sebelumnya di thread ini sebelum bisa menerjemahkan."
        )
        return ToolAnswer(
            answer=answer,
            sources=[],
            tool_calls=[ToolCallRef(name="assistant.context_translation", status="not_found")],
        )

    metadata = dict(payload.metadata)
    metadata["skipContextTranslation"] = True
    translated_payload = payload.model_copy(
        update={
            "message": previous_message,
            "locale": target_language,
            "metadata": metadata,
        }
    )
    translated = await answer_from_school_tools(translated_payload, settings, authorization)
    if translated is None:
        answer = (
            "I can translate operational answers after the original question is handled by an "
            "available school-data tool."
            if language == "en"
            else (
                "Saya bisa menerjemahkan jawaban operasional setelah pertanyaan aslinya "
                "ditangani oleh tool data sekolah yang tersedia."
            )
        )
        return ToolAnswer(
            answer=answer,
            sources=[],
            tool_calls=[ToolCallRef(name="assistant.context_translation", status="not_configured")],
        )
    return translated


def _previous_user_message_for_translation(payload: ChatRequest) -> str:
    for turn in reversed(payload.history[-12:]):
        if turn.role != "user":
            continue
        content = _clean_text(turn.content)
        if content and not _asks_for_context_translation(content.casefold()):
            return content
    return ""


def _asks_for_context_translation(message: str) -> bool:
    terms = (
        "translate",
        "translation",
        "terjemah",
        "terjemahkan",
        "terjemahin",
        "bahasa inggris",
        "in english",
        "to english",
        "ke english",
        "ke inggris",
        "bahasa indonesia",
        "to indonesian",
        "ke indonesia",
    )
    return any(term in message for term in terms)


def _translation_target_language(message: str, locale: str) -> str:
    indonesian_terms = (
        "bahasa indonesia",
        "indonesian",
        "ke indonesia",
        "to indonesian",
    )
    if any(term in message for term in indonesian_terms):
        return "id"
    english_terms = (
        "english",
        "inggris",
        "in english",
        "to english",
        "ke english",
    )
    if any(term in message for term in english_terms):
        return "en"
    return "en" if locale.casefold().startswith("en") else "id"


def _with_next_actions(answer: str, language: str, actions: list[str]) -> str:
    if not actions:
        return answer
    label = "Next actions:" if language == "en" else "Langkah berikutnya:"
    lines = [answer.rstrip(), "", label, *[f"- {action}" for action in actions]]
    return "\n".join(lines)


def _next_actions(kind: str, language: str) -> list[str]:
    if language == "en":
        actions = {
            "eoi_count": [
                "Ask who registered to see the latest EOIs.",
                "Ask for an EOI + payment report to download Excel/PDF/Word.",
                "Ask whether any payments are pending verification.",
            ],
            "eoi_list": [
                "Ask for full details of a parent to see children, status, and payment state.",
                "Ask to filter the list by today, yesterday, a date, or a date range.",
                "Ask to export this view as Excel, PDF, Word, or Markdown.",
            ],
            "eoi_detail": [
                "Ask for the registered children if you only need the student view.",
                "Ask for the EOI + payment report if this needs to be shared.",
                "Ask for a follow-up message draft for this parent.",
            ],
            "eoi_children": [
                "Ask for the full EOI detail to include parent and payment context.",
                "Ask to export the current EOI context as a report.",
            ],
            "payment_count": [
                "Ask for the EOI + payment report to inspect the queue.",
                "Ask who is in the payment queue to see the latest review rows.",
                "Ask for a specific date, for example yesterday or 19 days ago.",
                "Ask for application fee pricing if the parent needs payment guidance.",
            ],
            "payment_list": [
                "Ask for the EOI + payment report to download this queue.",
                "Ask to rerun this list for today, yesterday, or a custom date.",
                "Ask for application fee pricing if you need to reply to a parent.",
            ],
            "payment_detail": [
                "Ask to export this payment context as Excel, PDF, Word, or Markdown.",
                "Ask for the parent EOI detail if you need child and admission context.",
                "Ask me to draft a payment follow-up message.",
            ],
            "fee_quote": [
                "Ask for one school only if you need a shorter parent reply.",
                "Ask me to draft the payment instruction message.",
            ],
            "report": [
                "Open or download Excel/PDF/Word from the document cards.",
                "Ask for a summary of this report.",
                "Ask to rerun it for a specific date range.",
            ],
            "ops_brief": [
                "Ask to export today's EOI + payment report.",
                "Ask for the newest EOI details.",
                "Ask for payment review priorities.",
            ],
            "funnel": [
                "Ask which leads are stuck to focus follow-up.",
                "Ask for the lead list if you need names for a step.",
                "Ask for an EOI + payment report to share this snapshot.",
            ],
            "stuck": [
                "Open the marketing work queue to follow up stuck leads.",
                "Ask which paid leads have no appointment to unblock scheduling.",
                "Ask for a follow-up message draft for a stuck parent.",
            ],
            "appointments": [
                "Ask which paid leads still need an appointment.",
                "Ask to rerun the calendar for today, tomorrow, or this week.",
                "Open the lead detail page to create or reschedule an appointment.",
            ],
        }
        return actions.get(kind, [])

    actions = {
        "eoi_count": [
            "Tanya siapa yang daftar untuk melihat EOI terbaru.",
            "Minta laporan EOI + pembayaran untuk download Excel/PDF/Word.",
            "Tanya apakah ada pembayaran yang menunggu verifikasi.",
        ],
        "eoi_list": [
            "Minta detail parent untuk melihat anak, status, dan payment state.",
            "Filter daftar berdasarkan hari ini, kemarin, tanggal, atau rentang tanggal.",
            "Export tampilan ini ke Excel, PDF, Word, atau Markdown.",
        ],
        "eoi_detail": [
            "Tanya daftar anaknya kalau hanya butuh view siswa.",
            "Minta laporan EOI + pembayaran kalau data ini perlu dibagikan.",
            "Minta draft pesan follow-up untuk parent ini.",
        ],
        "eoi_children": [
            "Minta detail EOI lengkap untuk konteks parent dan pembayaran.",
            "Export konteks EOI ini sebagai laporan.",
        ],
        "payment_count": [
            "Minta laporan EOI + pembayaran untuk cek antrian.",
            "Tanya siapa yang masuk antrian payment untuk melihat baris terbaru.",
            "Tanya periode spesifik, misalnya kemarin atau 19 hari lalu.",
            "Tanya biaya pendaftaran kalau parent butuh arahan payment.",
        ],
        "payment_list": [
            "Minta laporan EOI + pembayaran untuk download antrian ini.",
            "Jalankan ulang daftar ini untuk hari ini, kemarin, atau tanggal tertentu.",
            "Tanya biaya pendaftaran kalau perlu membalas parent.",
        ],
        "payment_detail": [
            "Export konteks payment ini ke Excel, PDF, Word, atau Markdown.",
            "Minta detail EOI parent kalau butuh konteks anak dan admission.",
            "Minta draft pesan follow-up pembayaran.",
        ],
        "fee_quote": [
            "Sebut satu sekolah saja kalau butuh jawaban singkat untuk parent.",
            "Minta draft instruksi pembayaran untuk dikirim ke parent.",
        ],
        "report": [
            "Buka atau download Excel/PDF/Word dari kartu dokumen.",
            "Minta ringkasan dari laporan ini.",
            "Jalankan ulang untuk tanggal atau rentang tanggal tertentu.",
        ],
        "ops_brief": [
            "Export laporan EOI + pembayaran hari ini.",
            "Lihat detail EOI terbaru.",
            "Minta prioritas review pembayaran.",
        ],
        "funnel": [
            "Tanya lead mana yang stuck untuk fokus follow-up.",
            "Minta daftar lead kalau butuh nama untuk satu step.",
            "Minta laporan EOI + pembayaran untuk membagikan snapshot ini.",
        ],
        "stuck": [
            "Buka work queue marketing untuk follow-up lead yang stuck.",
            "Tanya lead paid tanpa appointment untuk membuka blokir jadwal.",
            "Minta draft pesan follow-up untuk parent yang stuck.",
        ],
        "appointments": [
            "Tanya lead paid mana yang masih perlu appointment.",
            "Jalankan ulang kalender untuk hari ini, besok, atau minggu ini.",
            "Buka detail lead untuk membuat atau menjadwalkan ulang appointment.",
        ],
    }
    return actions.get(kind, [])


def _auth_required(tool_name: str, subject: str) -> ToolAnswer:
    return ToolAnswer(
        answer=f"Saya perlu token owner/admin yang valid untuk mengambil {subject}.",
        sources=[],
        tool_calls=[ToolCallRef(name=tool_name, status="auth_required")],
    )


def _tool_failed(tool_name: str, answer: str) -> ToolAnswer:
    return ToolAnswer(
        answer=answer,
        sources=[],
        tool_calls=[ToolCallRef(name=tool_name, status="error")],
    )


def _auth_status_tool_error(tool_name: str, status_code: int) -> Optional[ToolAnswer]:
    if status_code == 401:
        return ToolAnswer(
            answer=(
                "Sesi admin tidak valid atau sudah kedaluwarsa. "
                "Silakan login ulang sebelum meminta data operasional."
            ),
            sources=[],
            tool_calls=[ToolCallRef(name=tool_name, status="auth_required")],
        )
    if status_code == 403:
        return ToolAnswer(
            answer=(
                "Akun ini belum punya akses admin untuk mengambil data operasional. "
                "Pastikan email akun terdaftar di allowlist admin."
            ),
            sources=[],
            tool_calls=[ToolCallRef(name=tool_name, status="forbidden")],
        )
    return None


def _join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


def _has_bearer_token(value: Optional[str]) -> bool:
    if value is None:
        return False
    return value.casefold().startswith("bearer ") and len(value.split(" ", 1)[1].strip()) > 0
