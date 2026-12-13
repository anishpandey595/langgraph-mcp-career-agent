# LangGraph + Custom MCP Career Agent

[![CI](https://github.com/anishpandey595/langgraph-mcp-career-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/anishpandey595/langgraph-mcp-career-agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20HITL-10B981?style=flat-square)
![MCP JSON-RPC 2.0](https://img.shields.io/badge/MCP-JSON--RPC%202.0-38BDF8?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-python%3A3.11--slim-2496ED?style=flat-square&logo=docker&logoColor=white)

A deterministic-first **multi-agent career & ATS orchestration system** pairing a custom **Model Context Protocol (MCP) JSON-RPC 2.0 server** (`mcp_server/server.py`) with a stateful **LangGraph `StateGraph`** (`agent/graph.py`) featuring conditional confidence routing, bounded retry/enrichment loops, persistent `MemorySaver` checkpoints, and **human-in-the-loop (HITL)** approval interrupts — wrapped in a **FastAPI** service (`app/main.py`) with an interactive dark-mode UI.

---

## Architecture Flow

```mermaid
flowchart TD
    A["POST /agent/run<br/>JD + Resume + thread_id"] --> B["ingest_jd<br/>MCP: parse_job_description"]
    B --> C["call_mcp_matcher<br/>MCP: score_resume_fit"]
    C --> D{"confidence_router<br/>Fit Score & Retry Budget"}
    D -->|"score >= 75% (AUTO_DRAFT)"| G["finalize_application_packet<br/>MCP: tailor + audit + outreach"]
    D -->|"45% <= score < 75% & retries < max"| E["retry_keyword_enrichment<br/>Adjacent Skill Extraction"]
    E --> C
    D -->|"45% <= score < 75% & retries exhausted"| F["human_approval_gate<br/>LangGraph interrupt(thread_id)"]
    F -->|"POST /agent/resume/{id} approved=true"| G
    F -->|"POST /agent/resume/{id} approved=false"| H["reject_low_fit<br/>status=REJECTED"]
    D -->|"score < 45% (REJECT_LOW_FIT)"| H
    G --> I["END: status=COMPLETED"]
    H --> I
```

---

## Custom MCP Server (`mcp_server/server.py`)

Exposes **5 deterministic tools** over **JSON-RPC 2.0** (`stdio` transport via `python -m mcp_server.server` and HTTP bridge at `POST /mcp/call`):

| Tool | Description | Key Output Fields |
| :--- | :--- | :--- |
| `parse_job_description` | Parses JD text, detects prompt-injection directives, extracts role/seniority/skills | `role_title`, `company`, `seniority`, `required_skills`, `injection_detected` |
| `score_resume_fit` | Deterministic skill-overlap + quantified-impact scorer | `fit_score`, `confidence`, `matched_skills`, `missing_skills`, `recommendation` |
| `tailor_resume_bullets` | Aligns resume bullets to missing JD keywords without fabricating experience | `tailored_bullets`, `highlighted_keywords` |
| `audit_ats_compliance` | Checks ATS keyword density, quantified metrics, and PII hygiene | `ats_score`, `passed`, `findings` |
| `draft_outreach_note` | Generates concise hiring-manager outreach (optional BYOK Groq/Gemini polish) | `subject`, `body`, `word_count` |

### Sample MCP JSON-RPC 2.0 Call

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "score_resume_fit",
    "arguments": {
      "resume_text": "Built Python FastAPI microservices with Docker reducing latency by 40%.",
      "jd_skills": ["python", "fastapi", "docker", "langgraph"]
    }
  }
}
```

---

## Quickstart (Local CPU-Only, Zero API Keys Required)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run FastAPI + Interactive Workflow UI on http://127.0.0.1:7860
uvicorn app.main:app --host 127.0.0.1 --port 7860

# Or run the MCP server directly over stdio
python -m mcp_server.server

# Run the full pytest suite
pytest -v
```

> Optional BYOK: Set `GROQ_API_KEY` or `GEMINI_API_KEY` to enable LLM polishing of `draft_outreach_note`. All core routing, MCP tools, and CI tests run deterministically with zero external API keys.

---

## Docker & Render Deployment

```bash
docker build -t langgraph-mcp-career-agent .
docker run -p 7860:7860 langgraph-mcp-career-agent
curl http://127.0.0.1:7860/health
```

- Runs as non-root `appuser` (`uid 1000`) on `python:3.11-slim`.
- Respects `$PORT` (default `7860`) for zero-config deployment on **Render** or **HuggingFace Spaces (Docker SDK)**.
