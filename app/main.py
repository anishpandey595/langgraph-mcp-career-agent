"""FastAPI application exposing LangGraph + MCP career/ATS agent and interactive UI."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agent.graph import CareerAgentOrchestrator

APP_VERSION = "1.0.0"

app = FastAPI(
    title="LangGraph + MCP Career Agent",
    description="Stateful LangGraph multi-agent workflow + Custom MCP JSON-RPC 2.0 Career/ATS Server",
    version=APP_VERSION,
)

orchestrator = CareerAgentOrchestrator()

_metrics_lock = threading.Lock()
_metrics: dict[str, Any] = {
    "total_runs": 0,
    "completed": 0,
    "awaiting_human": 0,
    "rejected": 0,
    "mcp_tool_calls": 0,
    "total_latency_ms": 0.0,
}


class AgentRunRequest(BaseModel):
    jd_text: str = Field(..., min_length=10, max_length=20_000)
    resume_text: str = Field(..., min_length=10, max_length=20_000)
    resume_bullets: list[str] = Field(default_factory=list)
    candidate_name: str = Field(default="Candidate", min_length=1, max_length=80)
    thread_id: str | None = Field(default=None, max_length=64)
    max_retries: int = Field(default=2, ge=0, le=5)


class AgentResumeRequest(BaseModel):
    approved: bool
    feedback: str = Field(default="", max_length=500)


def _record_run_metric(status: str, elapsed_ms: float) -> None:
    with _metrics_lock:
        _metrics["total_runs"] += 1
        _metrics["total_latency_ms"] += elapsed_ms
        if status == "COMPLETED":
            _metrics["completed"] += 1
        elif status == "AWAITING_HUMAN":
            _metrics["awaiting_human"] += 1
        elif status == "REJECTED":
            _metrics["rejected"] += 1


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": APP_VERSION,
        "engine": "langgraph+mcp",
        "mcp_tools": len(orchestrator.mcp.list_tools()),
    }


@app.get("/mcp/tools")
def list_mcp_tools() -> dict[str, Any]:
    tools = orchestrator.mcp.list_tools()
    return {"count": len(tools), "tools": tools}


@app.post("/mcp/call")
def call_mcp(payload: dict[str, Any] | list[dict[str, Any]] = Body(...)) -> Any:
    with _metrics_lock:
        _metrics["mcp_tool_calls"] += 1

    if isinstance(payload, list):
        return orchestrator.mcp.handle_request(payload)

    if "jsonrpc" in payload:
        return orchestrator.mcp.handle_request(payload)

    if "name" in payload:
        rpc_req = {
            "jsonrpc": "2.0",
            "id": payload.get("id", 1),
            "method": "tools/call",
            "params": {
                "name": payload["name"],
                "arguments": payload.get("arguments", {}),
            },
        }
        return orchestrator.mcp.handle_request(rpc_req)

    raise HTTPException(
        status_code=422,
        detail="Payload must be a JSON-RPC 2.0 request or include 'name' and 'arguments'.",
    )


@app.post("/agent/run")
def run_agent(req: AgentRunRequest) -> dict[str, Any]:
    thread_id = (req.thread_id or "").strip() or f"thr-{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()
    try:
        result = orchestrator.run(
            thread_id=thread_id,
            jd_text=req.jd_text,
            resume_text=req.resume_text,
            resume_bullets=req.resume_bullets,
            candidate_name=req.candidate_name,
            max_retries=req.max_retries,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_run_metric(result["status"], elapsed_ms)
    result["latency_ms"] = round(elapsed_ms, 2)
    return result


@app.post("/agent/resume/{thread_id}")
def resume_agent(thread_id: str, req: AgentResumeRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = orchestrator.resume(
            thread_id=thread_id,
            approved=req.approved,
            feedback=req.feedback,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_run_metric(result["status"], elapsed_ms)
    result["latency_ms"] = round(elapsed_ms, 2)
    return result


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    with _metrics_lock:
        runs = _metrics["total_runs"]
        avg_ms = round(_metrics["total_latency_ms"] / runs, 2) if runs > 0 else 0.0
        return {
            "total_runs": runs,
            "completed": _metrics["completed"],
            "awaiting_human": _metrics["awaiting_human"],
            "rejected": _metrics["rejected"],
            "mcp_tool_calls": _metrics["mcp_tool_calls"],
            "avg_latency_ms": avg_ms,
        }


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LangGraph + MCP Career Agent</title>
<style>
  :root { --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3; --muted: #8b949e; --accent: #10b981; --warn: #f59e0b; --err: #f43f5e; --blue: #38bdf8; }
  * { box-sizing: border-box; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
  .wrap { max-width: 1080px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 1.5rem; }
  .sub { color: var(--muted); margin-bottom: 20px; font-size: 0.92rem; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }
  textarea, input { width: 100%; background: #0b0f14; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 10px; font-size: 0.88rem; }
  textarea { min-height: 120px; resize: vertical; }
  .row { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; align-items: center; }
  button { background: var(--accent); color: #052e16; border: 0; padding: 9px 16px; border-radius: 6px; font-weight: 600; cursor: pointer; }
  button.sec { background: #21262d; color: var(--text); border: 1px solid var(--border); }
  button.warn { background: var(--warn); color: #1c1917; }
  button.err { background: var(--err); color: #fff; }
  .pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: #1f2937; color: var(--blue); }
  pre { background: #0b0f14; border: 1px solid var(--border); border-radius: 6px; padding: 12px; overflow-x: auto; font-size: 0.82rem; max-height: 320px; }
  @media (max-width: 780px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <h1>LangGraph + MCP Career Agent</h1>
  <div class="sub">Stateful multi-agent JD-to-Resume scorer, confidence router, bounded retry loop, and human-in-the-loop gate. <a href="/docs" style="color:var(--blue)">Swagger /docs</a></div>
  <div class="grid">
    <div class="card">
      <label>Job Description</label>
      <textarea id="jd">Role: Senior AI Engineer at Acme AI. 3+ years experience with Python, FastAPI, LangGraph, MCP, Docker, Pytest, and Pydantic.</textarea>
      <label style="margin-top:10px;">Resume / Experience</label>
      <textarea id="resume">Built Python FastAPI microservices with Docker and Pytest reducing latency by 40%. Designed Pydantic schemas and CI/CD pipelines.</textarea>
      <div class="row">
        <button onclick="runAgent()">Run LangGraph Workflow</button>
        <button class="sec" onclick="loadTools()">Inspect MCP Tools</button>
      </div>
    </div>
    <div class="card">
      <div class="row" style="margin-top:0; justify-content:space-between;">
        <span>Execution Trace &amp; Output</span>
        <span id="statusPill" class="pill">READY</span>
      </div>
      <div id="hitlBar" class="row" style="display:none;">
        <span style="font-size:0.85rem;color:var(--warn);">Human Review Required:</span>
        <button class="warn" onclick="resumeAgent(true)">Approve &amp; Draft</button>
        <button class="err" onclick="resumeAgent(false)">Reject</button>
      </div>
      <pre id="output">Click "Run LangGraph Workflow" to execute...</pre>
    </div>
  </div>
</div>
<script>
let currentThread = null;
async function runAgent() {
  const res = await fetch('/agent/run', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      jd_text: document.getElementById('jd').value,
      resume_text: document.getElementById('resume').value,
      candidate_name: 'Candidate'
    })
  });
  const data = await res.json();
  currentThread = data.thread_id;
  document.getElementById('statusPill').textContent = data.status + ' (' + (data.fit_score ?? 0) + '%)';
  document.getElementById('hitlBar').style.display = data.status === 'AWAITING_HUMAN' ? 'flex' : 'none';
  document.getElementById('output').textContent = JSON.stringify(data, null, 2);
}
async function resumeAgent(approved) {
  if (!currentThread) return;
  const res = await fetch('/agent/resume/' + currentThread, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({approved, feedback: approved ? 'Approved via UI' : 'Rejected via UI'})
  });
  const data = await res.json();
  document.getElementById('statusPill').textContent = data.status;
  document.getElementById('hitlBar').style.display = 'none';
  document.getElementById('output').textContent = JSON.stringify(data, null, 2);
}
async function loadTools() {
  const res = await fetch('/mcp/tools');
  const data = await res.json();
  document.getElementById('statusPill').textContent = 'MCP: ' + data.count + ' TOOLS';
  document.getElementById('output').textContent = JSON.stringify(data, null, 2);
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(content=_DASHBOARD_HTML)
