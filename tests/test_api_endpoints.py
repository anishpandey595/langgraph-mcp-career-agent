"""FastAPI TestClient contract tests for all REST, MCP, HITL, UI, and Swagger endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mcp_tools"] == 5
    assert data["engine"] == "langgraph+mcp"


def test_mcp_tools_endpoint():
    resp = client.get("/mcp/tools")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 5
    assert len(data["tools"]) == 5


def test_mcp_call_jsonrpc_endpoint():
    resp = client.post(
        "/mcp/call",
        json={
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "parse_job_description",
                "arguments": {"jd_text": "Role: AI Engineer at Acme. Python, LangGraph, Docker."},
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == 10
    assert "langgraph" in body["result"]["structuredContent"]["required_skills"]


def test_mcp_call_convenience_shorthand():
    resp = client.post(
        "/mcp/call",
        json={
            "name": "draft_outreach_note",
            "arguments": {"role_title": "Backend Engineer", "company": "CloudCo", "matched_skills": ["python"]},
        },
    )
    assert resp.status_code == 200
    assert "CloudCo" in resp.json()["result"]["structuredContent"]["body"]


def test_mcp_call_invalid_payload_returns_422():
    resp = client.post("/mcp/call", json={"foo": "bar"})
    assert resp.status_code == 422


def test_agent_run_and_hitl_resume_via_http():
    run_resp = client.post(
        "/agent/run",
        json={
            "thread_id": "api-hitl-1",
            "jd_text": "Role: AI Engineer at Acme. Skills: Python, FastAPI, Kubernetes, PostgreSQL.",
            "resume_text": "Built Python and FastAPI microservices reducing latency by 35%.",
            "max_retries": 2,
        },
    )
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    assert run_data["status"] == "AWAITING_HUMAN"
    assert run_data["thread_id"] == "api-hitl-1"

    resume_resp = client.post(
        "/agent/resume/api-hitl-1",
        json={"approved": True, "feedback": "Proceed with application"},
    )
    assert resume_resp.status_code == 200
    resumed_data = resume_resp.json()
    assert resumed_data["status"] == "COMPLETED"
    assert resumed_data["outreach_note"] is not None


def test_agent_resume_unknown_thread_returns_404():
    resp = client.post("/agent/resume/missing-thread-404", json={"approved": True})
    assert resp.status_code == 404


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"jd_text": "short", "resume_text": "Valid resume text with Python and FastAPI."},
        {"jd_text": "Valid job description for Python Engineer.", "resume_text": "short"},
        {"jd_text": "Valid job description for Python Engineer.", "resume_text": "Valid resume text.", "max_retries": 99},
        {"jd_text": "Valid job description for Python Engineer.", "resume_text": "Valid resume text.", "max_retries": -1},
    ],
)
def test_agent_run_validation_422(bad_payload):
    resp = client.post("/agent/run", json=bad_payload)
    assert resp.status_code == 422


def test_metrics_endpoint_tracks_runs():
    before = client.get("/metrics").json()
    client.post(
        "/agent/run",
        json={
            "jd_text": "Role: Python Engineer. Skills: Python, FastAPI.",
            "resume_text": "Python FastAPI engineer with 30% latency improvement.",
        },
    )
    after = client.get("/metrics").json()
    assert after["total_runs"] >= before["total_runs"] + 1
    assert "avg_latency_ms" in after


def test_dashboard_html_and_swagger_docs():
    home = client.get("/")
    assert home.status_code == 200
    assert "LangGraph + MCP Career Agent" in home.text

    docs = client.get("/docs")
    assert docs.status_code == 200


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("parse_job_description", {"jd_text": "Role: AI Engineer. Python, FastAPI, Docker."}),
        ("score_resume_fit", {"resume_text": "Python FastAPI engineer 30% faster.", "jd_skills": ["python"]}),
        ("tailor_resume_bullets", {"resume_bullets": ["Built FastAPI API."], "missing_skills": ["docker"]}),
        ("audit_ats_compliance", {"resume_text": "Built Python FastAPI microservices with Docker and Pytest reducing latency by 45% across 10k requests."}),
        ("draft_outreach_note", {"role_title": "AI Engineer", "company": "Acme", "matched_skills": ["python"]}),
    ],
)
def test_mcp_call_http_all_five_tools(tool_name, arguments):
    resp = client.post("/mcp/call", json={"name": tool_name, "arguments": arguments})
    assert resp.status_code == 200
    data = resp.json()
    assert data["result"]["isError"] is False
    assert isinstance(data["result"]["structuredContent"], dict)


@pytest.mark.parametrize(
    ("method", "params", "expected_code"),
    [
        ("initialize", {}, None),
        ("tools/list", {}, None),
        ("nonexistent/method", {}, -32601),
        ("tools/call", {"name": "unknown_tool", "arguments": {}}, -32601),
        ("tools/call", {"name": "parse_job_description", "arguments": {}}, -32602),
    ],
)
def test_mcp_call_jsonrpc_methods_matrix(method, params, expected_code):
    resp = client.post(
        "/mcp/call",
        json={"jsonrpc": "2.0", "id": 55, "method": method, "params": params},
    )
    assert resp.status_code == 200
    body = resp.json()
    if expected_code is None:
        assert "result" in body
    else:
        assert body["error"]["code"] == expected_code


@pytest.mark.parametrize(
    ("jd_text", "resume_text", "expected_status"),
    [
        ("Role: AI Engineer. Python, FastAPI.", "Python FastAPI engineer 40% faster.", "COMPLETED"),
        ("Role: Rust K8s Engineer. Kubernetes, PostgreSQL, Docker, SQL.", "Excel and sales operations.", "REJECTED"),
        ("Role: Platform Engineer. Python, FastAPI, Kubernetes, PostgreSQL.", "Python FastAPI engineer 30% faster.", "AWAITING_HUMAN"),
    ],
)
def test_agent_run_all_terminal_and_interrupt_statuses(jd_text, resume_text, expected_status):
    resp = client.post("/agent/run", json={"jd_text": jd_text, "resume_text": resume_text, "max_retries": 1})
    assert resp.status_code == 200
    assert resp.json()["status"] == expected_status


@pytest.mark.parametrize("bad_resume_body", [{}, {"approved": "not_a_bool_list", "feedback": 123}, {"feedback": "ok"}])
def test_agent_resume_validation_422(bad_resume_body):
    resp = client.post("/agent/resume/any-thread-id", json=bad_resume_body)
    assert resp.status_code == 422


def test_mcp_call_http_batch_request():
    resp = client.post(
        "/mcp/call",
        json=[
            {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body, list) and len(body) == 2


@pytest.mark.parametrize("metric_key", ["total_runs", "completed", "awaiting_human", "rejected", "mcp_tool_calls", "avg_latency_ms"])
def test_metrics_has_expected_keys(metric_key):
    data = client.get("/metrics").json()
    assert metric_key in data
    assert isinstance(data[metric_key], (int, float))


@pytest.mark.parametrize("health_key", ["status", "version", "engine", "mcp_tools"])
def test_health_has_expected_keys(health_key):
    data = client.get("/health").json()
    assert health_key in data
