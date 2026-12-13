"""Typed state definitions for the LangGraph career/ATS workflow."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

RouteDecision = Literal["AUTO_DRAFT", "RETRY_ENRICH", "HUMAN_REVIEW", "REJECT_LOW_FIT"]
WorkflowStatus = Literal["RUNNING", "AWAITING_HUMAN", "COMPLETED", "REJECTED"]


class AgentState(TypedDict, total=False):
    thread_id: str
    jd_text: str
    resume_text: str
    resume_bullets: list[str]
    candidate_name: str

    parsed_jd: dict[str, Any]
    fit_result: dict[str, Any]
    fit_score: float
    confidence: float

    retry_count: int
    max_retries: int
    enrichment_keywords: list[str]

    route_decision: RouteDecision
    human_approved: bool | None
    human_feedback: str | None
    status: WorkflowStatus

    tailored_bullets: list[str]
    ats_audit: dict[str, Any]
    outreach_note: dict[str, Any] | None
    llm_refinement_used: bool
    trace: list[str]
