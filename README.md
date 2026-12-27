# LangGraph + Custom MCP Career Agent

A stateful multi-agent career and ATS workflow pairing a custom **Model Context Protocol (MCP) JSON-RPC 2.0 server** (`mcp_server/server.py`) with a **LangGraph `StateGraph`** (`agent/graph.py`), confidence routing, bounded retries, and human-in-the-loop (HITL) interrupts inside a FastAPI service (`app/main.py`).

## What It Actually Solves

- **Deterministic-first tool server** — Exposes 5 MCP tools (`parse_job_description`, `score_resume_fit`, `tailor_resume_bullets`, `audit_ats_compliance`, `draft_outreach_note`) over both `stdio` and `POST /mcp/call`.
- **Bounded graph orchestration** — Scores fit (`>= 75%` auto-draft, `45–74%` bounded retry then HITL `interrupt(thread_id)`, `< 45%` reject) with persistent `MemorySaver` checkpoints.
- **Zero-key default + Docker ready** — Runs deterministically on CPU with no API key required; optional `GROQ_API_KEY` / `GEMINI_API_KEY` polishes outreach notes.

## Quickstart

```powershell
git clone https://github.com/anishpandey595/langgraph-mcp-career-agent.git
cd langgraph-mcp-career-agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# FastAPI + interactive UI at http://127.0.0.1:7860
uvicorn app.main:app --host 127.0.0.1 --port 7860

# MCP server directly over stdio
python -m mcp_server.server

# Tests
pytest -v
```

## Docker

```bash
docker build -t langgraph-mcp-career-agent .
docker run -p 7860:7860 langgraph-mcp-career-agent
```

---

<p align="center">
  <sub>Part of <a href="https://github.com/anishpandey595">Anish Kumar Pandey's</a> workshop · Also see:
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
