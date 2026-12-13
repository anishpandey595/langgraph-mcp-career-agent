"""Exhaustive tests for stateful LangGraph workflow, routing, retries, and HITL resume."""

from __future__ import annotations

import pytest

from agent.graph import CareerAgentOrchestrator


@pytest.fixture()
def agent() -> CareerAgentOrchestrator:
    return CareerAgentOrchestrator()


def test_high_fit_auto_draft_completes_without_retries(agent: CareerAgentOrchestrator):
    res = agent.run(
        thread_id="thr-high-1",
        jd_text="Role: Agentic AI Engineer at Acme AI. 2+ years Python, FastAPI, LangGraph, MCP, Docker.",
        resume_text="Built Python FastAPI and LangGraph agents with MCP and Docker, cutting latency by 45%.",
        resume_bullets=["Built Python FastAPI + LangGraph services with MCP and Docker (45% faster)."],
        candidate_name="Alex",
    )
    assert res["status"] == "COMPLETED"
    assert res["route_decision"] == "AUTO_DRAFT"
    assert res["fit_score"] >= 75.0
    assert res["retry_count"] == 0
    assert res["outreach_note"] is not None
    assert res["ats_audit"]["passed"] is True


def test_low_fit_early_rejection(agent: CareerAgentOrchestrator):
    res = agent.run(
        thread_id="thr-low-1",
        jd_text="Role: Staff Kubernetes & Rust Engineer. Skills: Python, LangGraph, Docker, Kubernetes, PostgreSQL.",
        resume_text="Managed retail store inventory and Excel spreadsheets for regional operations.",
        candidate_name="Sam",
    )
    assert res["status"] == "REJECTED"
    assert res["route_decision"] == "REJECT_LOW_FIT"
    assert res["fit_score"] < 45.0
    assert res["outreach_note"] is None
    assert res["tailored_bullets"] == []


def test_borderline_retry_loop_then_human_review_and_approve(agent: CareerAgentOrchestrator):
    res = agent.run(
        thread_id="thr-hitl-approve",
        jd_text="Role: AI Platform Engineer at Nova. Skills: Python, FastAPI, Kubernetes, PostgreSQL.",
        resume_text="Built Python and FastAPI REST services with Pytest improving throughput by 30%.",
        resume_bullets=["Built Python FastAPI APIs with 30% higher throughput."],
        candidate_name="Jordan",
        max_retries=2,
    )
    assert res["status"] == "AWAITING_HUMAN"
    assert res["route_decision"] == "HUMAN_REVIEW"
    assert res["retry_count"] == 2
    assert any("retry_keyword_enrichment" in step for step in res["trace"])

    resumed = agent.resume(thread_id="thr-hitl-approve", approved=True, feedback="Strong backend base; proceed.")
    assert resumed["status"] == "COMPLETED"
    assert resumed["outreach_note"] is not None
    assert resumed["tailored_bullets"]
    assert any("human_approval_gate:approved=True" in step for step in resumed["trace"])


def test_borderline_human_review_and_reject(agent: CareerAgentOrchestrator):
    res = agent.run(
        thread_id="thr-hitl-reject",
        jd_text="Role: AI Platform Engineer at Nova. Skills: Python, FastAPI, Kubernetes, PostgreSQL.",
        resume_text="Built Python and FastAPI REST services with Pytest improving throughput by 30%.",
        max_retries=1,
    )
    assert res["status"] == "AWAITING_HUMAN"
    assert res["retry_count"] == 1

    resumed = agent.resume(thread_id="thr-hitl-reject", approved=False, feedback="Missing K8s.")
    assert resumed["status"] == "REJECTED"
    assert resumed["outreach_note"] is None
    assert any("human_approval_gate:approved=False" in step for step in resumed["trace"])


def test_retry_enrichment_can_promote_borderline_to_auto_draft(agent: CareerAgentOrchestrator):
    # JD asks for python, fastapi, langgraph, mcp. Resume has python, fastapi, llm, rag, rest api (65% initial -> enriched!)
    res = agent.run(
        thread_id="thr-promote",
        jd_text="Role: AI Engineer. Skills: Python, FastAPI, LangGraph, MCP.",
        resume_text="Built Python FastAPI REST API services using LLM and RAG pipelines with 50% latency reduction.",
        max_retries=2,
    )
    assert res["status"] == "COMPLETED"
    assert res["route_decision"] == "AUTO_DRAFT"
    assert res["retry_count"] == 1
    assert res["fit_score"] >= 75.0


@pytest.mark.parametrize("max_retries", [0, 1, 2, 3])
def test_bounded_retry_never_exceeds_max_retries(agent: CareerAgentOrchestrator, max_retries):
    res = agent.run(
        thread_id=f"thr-bound-{max_retries}",
        jd_text="Role: Cloud AI Engineer. Skills: Python, FastAPI, Kubernetes, PostgreSQL.",
        resume_text="Built Python and FastAPI microservices with 25% faster response time.",
        max_retries=max_retries,
    )
    assert res["retry_count"] == max_retries
    assert res["status"] == "AWAITING_HUMAN"


def test_thread_isolation_across_concurrent_sessions(agent: CareerAgentOrchestrator):
    r1 = agent.run(
        thread_id="iso-1",
        jd_text="Role: AI Engineer. Skills: Python, FastAPI, Kubernetes, PostgreSQL.",
        resume_text="Python FastAPI engineer with 20% speedup.",
        max_retries=1,
    )
    r2 = agent.run(
        thread_id="iso-2",
        jd_text="Role: AI Engineer. Skills: Python, FastAPI.",
        resume_text="Python FastAPI engineer with 20% speedup.",
        max_retries=1,
    )
    assert r1["status"] == "AWAITING_HUMAN"
    assert r2["status"] == "COMPLETED"

    resumed_r1 = agent.resume(thread_id="iso-1", approved=True)
    assert resumed_r1["status"] == "COMPLETED"


def test_resume_unknown_thread_raises_key_error(agent: CareerAgentOrchestrator):
    with pytest.raises(KeyError):
        agent.resume(thread_id="nonexistent-thread-xyz", approved=True)


def test_byok_groq_refinement_mocked(agent: CareerAgentOrchestrator, monkeypatch):
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "Concise BYOK refined outreach note."}}]}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return _FakeResp()

    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("agent.graph.httpx.Client", _FakeClient)

    res = agent.run(
        thread_id="thr-byok-groq",
        jd_text="Role: AI Engineer. Skills: Python, FastAPI.",
        resume_text="Python FastAPI engineer reducing latency by 40%.",
    )
    assert res["status"] == "COMPLETED"
    assert res["llm_refinement_used"] is True
    assert res["outreach_note"]["body"] == "Concise BYOK refined outreach note."


def test_byok_network_error_falls_back_deterministically(agent: CareerAgentOrchestrator, monkeypatch):
    class _BrokenClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            raise RuntimeError("Simulated network outage")

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("agent.graph.httpx.Client", _BrokenClient)

    res = agent.run(
        thread_id="thr-byok-fallback",
        jd_text="Role: AI Engineer. Skills: Python, FastAPI.",
        resume_text="Python FastAPI engineer reducing latency by 40%.",
    )
    assert res["status"] == "COMPLETED"
    assert res["llm_refinement_used"] is False
    assert res["outreach_note"] is not None


@pytest.mark.parametrize(
    ("fit_score", "retry_count", "max_retries", "expected_decision"),
    [
        (100.0, 0, 2, "AUTO_DRAFT"),
        (75.0, 0, 2, "AUTO_DRAFT"),
        (74.99, 0, 2, "RETRY_ENRICH"),
        (45.0, 0, 2, "RETRY_ENRICH"),
        (74.99, 2, 2, "HUMAN_REVIEW"),
        (45.0, 2, 2, "HUMAN_REVIEW"),
        (44.99, 0, 2, "REJECT_LOW_FIT"),
        (0.0, 0, 2, "REJECT_LOW_FIT"),
    ],
)
def test_confidence_router_decision_matrix(
    agent: CareerAgentOrchestrator, fit_score, retry_count, max_retries, expected_decision
):
    out = agent._confidence_router(
        {"fit_score": fit_score, "retry_count": retry_count, "max_retries": max_retries, "trace": []}
    )
    assert out["route_decision"] == expected_decision


@pytest.mark.parametrize("bad_max_retries", [-5, -1, 10, 100])
def test_max_retries_clamped_to_safe_bounds(agent: CareerAgentOrchestrator, bad_max_retries):
    res = agent.run(
        thread_id=f"thr-clamp-{bad_max_retries}",
        jd_text="Role: Cloud AI Engineer. Skills: Python, FastAPI, Kubernetes, PostgreSQL.",
        resume_text="Built Python and FastAPI microservices with 25% faster response time.",
        max_retries=bad_max_retries,
    )
    assert 0 <= res["retry_count"] <= 5


def test_byok_gemini_refinement_mocked(agent: CareerAgentOrchestrator, monkeypatch):
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "Gemini polished outreach note."}]}}]}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return _FakeResp()

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr("agent.graph.httpx.Client", _FakeClient)

    res = agent.run(
        thread_id="thr-byok-gemini",
        jd_text="Role: AI Engineer. Skills: Python, FastAPI.",
        resume_text="Python FastAPI engineer reducing latency by 40%.",
    )
    assert res["status"] == "COMPLETED"
    assert res["llm_refinement_used"] is True
    assert res["outreach_note"]["body"] == "Gemini polished outreach note."


@pytest.mark.parametrize(
    "bullets",
    [
        [],
        ["Built Python FastAPI APIs (40% faster).", "Added 150+ pytest cases."],
    ],
)
def test_finalize_packet_handles_explicit_or_implicit_bullets(agent: CareerAgentOrchestrator, bullets):
    res = agent.run(
        thread_id=f"thr-bullets-{len(bullets)}",
        jd_text="Role: AI Engineer. Python, FastAPI.",
        resume_text="Built Python FastAPI microservices reducing latency by 40%.",
        resume_bullets=bullets,
    )
    assert res["status"] == "COMPLETED"
    assert len(res["tailored_bullets"]) >= 1
