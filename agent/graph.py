"""Stateful LangGraph StateGraph orchestrating MCP career/ATS tools with HITL & bounded retries."""

from __future__ import annotations

import os
from typing import Any

import httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent.state import AgentState, RouteDecision
from mcp_server.server import MCPServer

_ADJACENT_SKILL_MAP: dict[str, list[str]] = {
    "langgraph": ["langchain", "llm", "rag", "python"],
    "mcp": ["rest api", "fastapi", "python"],
    "docker": ["ci/cd", "github actions", "microservices"],
    "kubernetes": ["docker", "aws", "gcp"],
    "postgresql": ["sql", "redis"],
    "rag": ["faiss", "llm", "python"],
}


def _optional_byok_refine_outreach(
    outreach: dict[str, Any],
    role_title: str,
    company: str,
) -> tuple[dict[str, Any], bool]:
    """Optionally polish outreach note via BYOK Gemini or Groq; fall back deterministically."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    prompt = (
        f"Tighten this concise hiring-manager outreach note for {role_title} at {company} "
        f"(keep under 90 words, no buzzwords):\n\n{outreach['body']}"
    )

    if groq_key:
        try:
            with httpx.Client(timeout=12.0) as client:
                resp = client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    json={
                        "model": "llama-3.1-8b-instant",
                        "temperature": 0.2,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                refined = resp.json()["choices"][0]["message"]["content"].strip()
                if refined:
                    updated = dict(outreach)
                    updated["body"] = refined
                    updated["word_count"] = len(refined.split())
                    return updated, True
        except Exception:  # noqa: BLE001
            pass

    if gemini_key:
        try:
            with httpx.Client(timeout=12.0) as client:
                resp = client.post(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
                    params={"key": gemini_key},
                    json={"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
                )
                resp.raise_for_status()
                refined = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if refined:
                    updated = dict(outreach)
                    updated["body"] = refined
                    updated["word_count"] = len(refined.split())
                    return updated, True
        except Exception:  # noqa: BLE001
            pass

    return outreach, False


class CareerAgentOrchestrator:
    """Encapsulates compiled LangGraph workflow, MemorySaver checkpointer, and MCPServer."""

    def __init__(self, mcp_server: MCPServer | None = None) -> None:
        self.mcp = mcp_server or MCPServer()
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _ingest_jd(self, state: AgentState) -> dict[str, Any]:
        parsed = self.mcp.call_tool("parse_job_description", {"jd_text": state["jd_text"]})
        trace = list(state.get("trace", []))
        trace.append(f"ingest_jd:role={parsed['role_title']},skills={len(parsed['required_skills'])}")
        return {
            "parsed_jd": parsed,
            "retry_count": state.get("retry_count", 0),
            "max_retries": state.get("max_retries", 2),
            "enrichment_keywords": state.get("enrichment_keywords", []),
            "status": "RUNNING",
            "trace": trace,
        }

    def _call_mcp_matcher(self, state: AgentState) -> dict[str, Any]:
        parsed_jd = state["parsed_jd"]
        fit = self.mcp.call_tool(
            "score_resume_fit",
            {
                "resume_text": state["resume_text"],
                "jd_skills": parsed_jd.get("required_skills", []),
                "extra_keywords": state.get("enrichment_keywords", []),
            },
        )
        trace = list(state.get("trace", []))
        trace.append(
            f"call_mcp_matcher:attempt={state.get('retry_count', 0) + 1},"
            f"score={fit['fit_score']},rec={fit['recommendation']}"
        )
        return {
            "fit_result": fit,
            "fit_score": fit["fit_score"],
            "confidence": fit["confidence"],
            "trace": trace,
        }

    def _confidence_router(self, state: AgentState) -> dict[str, Any]:
        score = float(state.get("fit_score", 0.0))
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 2))

        if score >= 75.0:
            decision: RouteDecision = "AUTO_DRAFT"
        elif score >= 45.0 and retry_count < max_retries:
            decision = "RETRY_ENRICH"
        elif score >= 45.0:
            decision = "HUMAN_REVIEW"
        else:
            decision = "REJECT_LOW_FIT"

        trace = list(state.get("trace", []))
        trace.append(f"confidence_router:decision={decision},score={score},retries={retry_count}/{max_retries}")
        return {"route_decision": decision, "trace": trace}

    @staticmethod
    def _route_edge(state: AgentState) -> str:
        return state["route_decision"]

    def _retry_keyword_enrichment(self, state: AgentState) -> dict[str, Any]:
        next_retry = int(state.get("retry_count", 0)) + 1
        missing = state.get("fit_result", {}).get("missing_skills", [])
        resume_lower = state.get("resume_text", "").lower()

        enriched = list(state.get("enrichment_keywords", []))
        for m_skill in missing:
            for adj in _ADJACENT_SKILL_MAP.get(m_skill.lower(), []):
                if adj in resume_lower and adj not in enriched:
                    enriched.append(adj)

        trace = list(state.get("trace", []))
        trace.append(f"retry_keyword_enrichment:retry={next_retry},added={len(enriched)}")
        return {
            "retry_count": next_retry,
            "enrichment_keywords": enriched,
            "trace": trace,
        }

    def _human_approval_gate(self, state: AgentState) -> dict[str, Any]:
        payload = {
            "type": "human_approval_required",
            "thread_id": state.get("thread_id"),
            "role_title": state["parsed_jd"].get("role_title"),
            "fit_score": state.get("fit_score"),
            "missing_skills": state.get("fit_result", {}).get("missing_skills", []),
        }
        human_response = interrupt(payload)
        approved = bool(human_response.get("approved", False)) if isinstance(human_response, dict) else bool(human_response)
        feedback = human_response.get("feedback", "") if isinstance(human_response, dict) else ""

        trace = list(state.get("trace", []))
        trace.append(f"human_approval_gate:approved={approved}")
        return {
            "human_approved": approved,
            "human_feedback": str(feedback),
            "trace": trace,
        }

    @staticmethod
    def _human_decision_edge(state: AgentState) -> str:
        return "APPROVED" if state.get("human_approved") else "REJECTED"

    def _finalize_application_packet(self, state: AgentState) -> dict[str, Any]:
        parsed_jd = state["parsed_jd"]
        fit = state["fit_result"]
        role_title = parsed_jd.get("role_title", "AI Engineer")
        company = parsed_jd.get("company", "Target Company")

        bullets_input = state.get("resume_bullets") or [
            line.strip("-• ") for line in state["resume_text"].splitlines() if line.strip()
        ]
        if not bullets_input:
            bullets_input = [state["resume_text"][:200]]

        tailored = self.mcp.call_tool(
            "tailor_resume_bullets",
            {
                "resume_bullets": bullets_input,
                "missing_skills": fit.get("missing_skills", []),
                "role_title": role_title,
            },
        )
        audit = self.mcp.call_tool(
            "audit_ats_compliance",
            {
                "resume_text": state["resume_text"],
                "jd_skills": parsed_jd.get("required_skills", []),
            },
        )
        outreach = self.mcp.call_tool(
            "draft_outreach_note",
            {
                "role_title": role_title,
                "company": company,
                "matched_skills": fit.get("matched_skills", []),
                "candidate_name": state.get("candidate_name", "Candidate"),
            },
        )
        outreach, refined_used = _optional_byok_refine_outreach(outreach, role_title, company)

        trace = list(state.get("trace", []))
        trace.append(f"finalize_application_packet:ats_score={audit['ats_score']},byok={refined_used}")
        return {
            "tailored_bullets": tailored["tailored_bullets"],
            "ats_audit": audit,
            "outreach_note": outreach,
            "llm_refinement_used": refined_used,
            "status": "COMPLETED",
            "trace": trace,
        }

    def _reject_low_fit(self, state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace", []))
        trace.append(f"reject_low_fit:score={state.get('fit_score', 0.0)}")
        return {
            "tailored_bullets": [],
            "ats_audit": {"ats_score": 0, "passed": False, "findings": ["Skipped due to low JD fit or human rejection."]},
            "outreach_note": None,
            "llm_refinement_used": False,
            "status": "REJECTED",
            "trace": trace,
        }

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("ingest_jd", self._ingest_jd)
        builder.add_node("call_mcp_matcher", self._call_mcp_matcher)
        builder.add_node("confidence_router", self._confidence_router)
        builder.add_node("retry_keyword_enrichment", self._retry_keyword_enrichment)
        builder.add_node("human_approval_gate", self._human_approval_gate)
        builder.add_node("finalize_application_packet", self._finalize_application_packet)
        builder.add_node("reject_low_fit", self._reject_low_fit)

        builder.add_edge(START, "ingest_jd")
        builder.add_edge("ingest_jd", "call_mcp_matcher")
        builder.add_edge("call_mcp_matcher", "confidence_router")

        builder.add_conditional_edges(
            "confidence_router",
            self._route_edge,
            {
                "AUTO_DRAFT": "finalize_application_packet",
                "RETRY_ENRICH": "retry_keyword_enrichment",
                "HUMAN_REVIEW": "human_approval_gate",
                "REJECT_LOW_FIT": "reject_low_fit",
            },
        )
        builder.add_edge("retry_keyword_enrichment", "call_mcp_matcher")
        builder.add_conditional_edges(
            "human_approval_gate",
            self._human_decision_edge,
            {
                "APPROVED": "finalize_application_packet",
                "REJECTED": "reject_low_fit",
            },
        )
        builder.add_edge("finalize_application_packet", END)
        builder.add_edge("reject_low_fit", END)

        return builder.compile(checkpointer=self.checkpointer)

    def run(
        self,
        *,
        thread_id: str,
        jd_text: str,
        resume_text: str,
        resume_bullets: list[str] | None = None,
        candidate_name: str = "Candidate",
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run workflow from START until END or human-in-the-loop interrupt."""
        config = {"configurable": {"thread_id": thread_id}}
        initial_state: AgentState = {
            "thread_id": thread_id,
            "jd_text": jd_text,
            "resume_text": resume_text,
            "resume_bullets": resume_bullets or [],
            "candidate_name": candidate_name,
            "max_retries": max(0, min(5, max_retries)),
            "retry_count": 0,
            "trace": [],
        }
        result = self.graph.invoke(initial_state, config=config)
        return self._format_output(thread_id, result)

    def resume(self, *, thread_id: str, approved: bool, feedback: str = "") -> dict[str, Any]:
        """Resume a paused human-in-the-loop thread from its MemorySaver checkpoint."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Unknown or expired thread_id: {thread_id}")
        result = self.graph.invoke(
            Command(resume={"approved": approved, "feedback": feedback}),
            config=config,
        )
        return self._format_output(thread_id, result)

    @staticmethod
    def _format_output(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
        interrupts = result.get("__interrupt__")
        if interrupts:
            status = "AWAITING_HUMAN"
        else:
            status = result.get("status", "COMPLETED")
        return {
            "thread_id": thread_id,
            "status": status,
            "route_decision": result.get("route_decision"),
            "fit_score": result.get("fit_score", 0.0),
            "confidence": result.get("confidence", 0.0),
            "retry_count": result.get("retry_count", 0),
            "parsed_jd": result.get("parsed_jd", {}),
            "fit_result": result.get("fit_result", {}),
            "tailored_bullets": result.get("tailored_bullets", []),
            "ats_audit": result.get("ats_audit", {}),
            "outreach_note": result.get("outreach_note"),
            "llm_refinement_used": result.get("llm_refinement_used", False),
            "trace": result.get("trace", []),
        }
