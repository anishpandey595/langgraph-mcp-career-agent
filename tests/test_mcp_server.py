"""Exhaustive tests for MCP JSON-RPC 2.0 server and all 5 career/ATS tools."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from mcp_server.server import MCP_PROTOCOL_VERSION, MCPServer
from mcp_server.tools import (
    audit_ats_compliance,
    draft_outreach_note,
    parse_job_description,
    score_resume_fit,
    tailor_resume_bullets,
)


@pytest.fixture()
def mcp() -> MCPServer:
    return MCPServer()


def test_mcp_initialize(mcp: MCPServer):
    resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert resp["id"] == 1
    assert resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert resp["result"]["serverInfo"]["name"] == "career-ats-mcp"


def test_mcp_tools_list_returns_five_tools(mcp: MCPServer):
    resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = resp["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {
        "parse_job_description",
        "score_resume_fit",
        "tailor_resume_bullets",
        "audit_ats_compliance",
        "draft_outreach_note",
    }
    for tool in tools:
        assert "inputSchema" in tool
        assert tool["description"]


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_key"),
    [
        (
            "parse_job_description",
            {"jd_text": "Role: AI Engineer at Acme Labs. 2+ years Python, FastAPI, LangGraph, Docker."},
            "required_skills",
        ),
        (
            "score_resume_fit",
            {"resume_text": "Built Python FastAPI APIs with Docker reducing latency by 40%.", "jd_skills": ["python", "fastapi"]},
            "fit_score",
        ),
        (
            "tailor_resume_bullets",
            {"resume_bullets": ["Built FastAPI services."], "missing_skills": ["langgraph"], "role_title": "AI Engineer"},
            "tailored_bullets",
        ),
        (
            "audit_ats_compliance",
            {"resume_text": "Engineered Python FastAPI microservices with Docker and Pytest reducing P95 latency by 45% across 10k requests."},
            "ats_score",
        ),
        (
            "draft_outreach_note",
            {"role_title": "AI Engineer", "company": "Acme Labs", "matched_skills": ["python", "langgraph"]},
            "body",
        ),
    ],
)
def test_mcp_tools_call_all_five(mcp: MCPServer, tool_name, arguments, expected_key):
    resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    )
    assert "result" in resp
    assert resp["result"]["isError"] is False
    structured = resp["result"]["structuredContent"]
    assert expected_key in structured
    assert json.loads(resp["result"]["content"][0]["text"]) == structured


@pytest.mark.parametrize(
    ("raw_req", "expected_code"),
    [
        ('{"jsonrpc": "2.0", "id": 1, "method": "tools/list"', -32700),
        ('{"method": "tools/list", "id": 1}', -32600),
        ('[]', -32600),
        ('123', -32600),
        ('{"jsonrpc": "2.0", "id": 2, "method": "unknown/method"}', -32601),
        ('{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}}', -32601),
        ('{"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "parse_job_description", "arguments": {}}}', -32602),
        ('{"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "parse_job_description", "arguments": "bad"}}', -32602),
        ('{"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": "not-an-object"}', -32602),
        ('{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"arguments": {}}}', -32602),
    ],
)
def test_mcp_jsonrpc_error_codes(mcp: MCPServer, raw_req, expected_code):
    resp = json.loads(mcp.handle_raw_json(raw_req))
    assert resp["error"]["code"] == expected_code


def test_mcp_batch_request(mcp: MCPServer):
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "draft_outreach_note", "arguments": {"role_title": "ML Eng", "company": "Nova"}},
        },
    ]
    resps = mcp.handle_request(batch)
    assert isinstance(resps, list) and len(resps) == 3
    assert [r["id"] for r in resps] == [1, 2, 3]
    assert all("result" in r for r in resps)


def test_mcp_concurrent_tool_calls(mcp: MCPServer):
    def _worker(idx: int) -> float:
        res = mcp.call_tool(
            "score_resume_fit",
            {
                "resume_text": f"Python FastAPI Docker Pytest engineer #{idx} improving throughput by 30%.",
                "jd_skills": ["python", "fastapi", "docker"],
            },
        )
        return res["fit_score"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        scores = list(pool.map(_worker, range(20)))
    assert len(scores) == 20
    assert all(s >= 90.0 for s in scores)


@pytest.mark.parametrize(
    ("jd_text", "expected_seniority", "expected_years"),
    [
        ("Role: Staff AI Engineer. 7+ years Python, LangGraph, Kubernetes.", "senior", 7),
        ("Title: Senior Backend Engineer. 4 years FastAPI, PostgreSQL.", "senior", 4),
        ("Position: Junior Python Developer (Fresher / 0-1 yrs). Python, Git.", "junior", 1),
        ("AI Systems Engineer working on MCP, RAG, and Docker.", "mid", 0),
    ],
)
def test_parse_job_description_seniority_and_years(jd_text, expected_seniority, expected_years):
    parsed = parse_job_description(jd_text)
    assert parsed["seniority"] == expected_seniority
    assert parsed["experience_years"] == expected_years


@pytest.mark.parametrize(
    ("resume_skills", "jd_skills", "expected_rec"),
    [
        ("Python FastAPI LangGraph MCP Docker Pytest 50% faster", ["python", "fastapi", "langgraph", "docker"], "STRONG_FIT"),
        ("Python FastAPI Git 20% faster", ["python", "fastapi", "langgraph", "kubernetes"], "BORDERLINE_FIT"),
        ("Excel PowerPoint sales operations", ["python", "langgraph", "kubernetes", "docker"], "LOW_FIT"),
    ],
)
def test_score_resume_fit_recommendations(resume_skills, jd_skills, expected_rec):
    res = score_resume_fit(resume_skills, jd_skills)
    assert res["recommendation"] == expected_rec


@pytest.mark.parametrize(
    ("resume_text", "expected_passed"),
    [
        ("Built Python FastAPI microservices with Docker and Pytest reducing latency by 45% across 10k reqs.", True),
        ("Short text", False),
        ("Built Python FastAPI microservices with Docker and Pytest across production systems for enterprise clients without numbers.", True),
    ],
)
def test_audit_ats_compliance(resume_text, expected_passed):
    res = audit_ats_compliance(resume_text)
    assert res["passed"] is expected_passed


@pytest.mark.parametrize(
    ("fn", "kwargs"),
    [
        (parse_job_description, {"jd_text": "   "}),
        (score_resume_fit, {"resume_text": "  ", "jd_skills": ["python"]}),
        (tailor_resume_bullets, {"resume_bullets": [], "missing_skills": ["python"]}),
        (tailor_resume_bullets, {"resume_bullets": ["   "], "missing_skills": ["python"]}),
        (audit_ats_compliance, {"resume_text": ""}),
    ],
)
def test_tools_reject_empty_inputs(fn, kwargs):
    with pytest.raises(ValueError):
        fn(**kwargs)


def test_draft_outreach_note_word_count_and_subject():
    note = draft_outreach_note("Agentic AI Engineer", "OpenLabs", ["python", "langgraph", "mcp"], "Alex")
    assert "Agentic AI Engineer" in note["subject"]
    assert "OpenLabs" in note["body"]
    assert 20 <= note["word_count"] <= 120


@pytest.mark.parametrize(
    "skill",
    [
        "python", "fastapi", "langgraph", "langchain", "mcp", "docker", "kubernetes",
        "pydantic", "pytest", "sql", "postgresql", "redis", "rag", "faiss", "llm",
        "qlora", "fine-tuning", "typescript", "react", "aws", "gcp", "ci/cd",
        "github actions", "async", "rest api", "microservices", "git",
    ],
)
def test_parse_jd_detects_every_taxonomy_skill(skill):
    parsed = parse_job_description(f"Role: Engineer. Required stack includes {skill} in production.")
    assert skill in parsed["required_skills"]


@pytest.mark.parametrize(
    ("bullets", "missing", "expected_len"),
    [
        (["Built APIs."], ["langgraph", "mcp"], 1),
        (["Built APIs.", "Wrote tests."], ["docker"], 2),
        (["Built APIs.", "Wrote tests.", "Deployed app."], [], 3),
    ],
)
def test_tailor_resume_bullets_preserves_count(bullets, missing, expected_len):
    res = tailor_resume_bullets(bullets, missing, "AI Engineer")
    assert len(res["tailored_bullets"]) == expected_len


@pytest.mark.parametrize(
    ("extra_kw", "expect_higher"),
    [
        (None, False),
        (["llm", "rag", "rest api"], True),
    ],
)
def test_score_resume_fit_extra_keywords_boost(extra_kw, expect_higher):
    base = score_resume_fit(
        "Built Python FastAPI REST API with LLM and RAG pipelines (40% faster).",
        ["python", "fastapi", "langgraph", "mcp"],
    )
    boosted = score_resume_fit(
        "Built Python FastAPI REST API with LLM and RAG pipelines (40% faster).",
        ["python", "fastapi", "langgraph", "mcp"],
        extra_keywords=extra_kw,
    )
    if expect_higher:
        assert boosted["fit_score"] > base["fit_score"]
    else:
        assert boosted["fit_score"] == base["fit_score"]


@pytest.mark.parametrize(
    ("jd_text", "expected_role_substr"),
    [
        ("Role: Agentic AI Engineer at Acme AI. Python, LangGraph.", "Agentic AI Engineer"),
        ("Title: Backend Platform Lead at Nova. FastAPI, Docker.", "Backend Platform Lead"),
        ("Position: ML Systems Engineer. Pytest, Kubernetes.", "ML Systems Engineer"),
        ("Staff Applied AI Scientist working on MCP and RAG.", "Staff Applied AI Scientist"),
    ],
)
def test_parse_job_description_role_titles(jd_text, expected_role_substr):
    parsed = parse_job_description(jd_text)
    assert expected_role_substr in parsed["role_title"]


@pytest.mark.parametrize(
    ("resume_text", "jd_skills", "expect_finding_substr"),
    [
        ("Short", None, "too short"),
        ("Built Python FastAPI microservices with Docker and Pytest across enterprise teams for years.", None, "quantified"),
        ("Built Python FastAPI microservices with Docker and Pytest reducing latency by 40% across 10k reqs.", ["kubernetes", "aws", "gcp", "sql"], "Low JD keyword"),
    ],
)
def test_audit_ats_compliance_findings(resume_text, jd_skills, expect_finding_substr):
    res = audit_ats_compliance(resume_text, jd_skills=jd_skills)
    assert any(expect_finding_substr in f for f in res["findings"])


def test_stdio_loop_roundtrip(monkeypatch):
    import io
    from mcp_server.server import stdio_loop

    req1 = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    req2 = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    fake_in = io.StringIO(f"{req1}\n\n{req2}\n")
    fake_out = io.StringIO()
    monkeypatch.setattr("sys.stdin", fake_in)
    monkeypatch.setattr("sys.stdout", fake_out)

    stdio_loop()
    lines = [json.loads(line) for line in fake_out.getvalue().strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["id"] == 1
    assert len(lines[1]["result"]["tools"]) == 5
