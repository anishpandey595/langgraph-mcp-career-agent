<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/header-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/header-light.svg" />
  <img alt="LangGraph MCP Career Agent" src="./assets/header-light.svg" width="100%" />
</picture>

A stateful multi-agent ATS workflow that pairs a custom **Model Context Protocol (MCP) JSON-RPC 2.0 server** (`mcp_server/server.py`) with a **LangGraph `StateGraph`** (`agent/graph.py`)—complete with bounded retries, confidence routing, and human-in-the-loop (HITL) interrupts inside a FastAPI service (`app/main.py`).

## Why I Built This

- **Real MCP tool separation** — Exposes 5 clean, deterministic tools (`parse_job_description`, `score_resume_fit`, `tailor_resume_bullets`, `audit_ats_compliance`, `draft_outreach_note`) over both `stdio` and `POST /mcp/call`.
- **No runaway agent loops** — Borderline matches (`45%–74%`) get bounded keyword enrichment retries and then pause cleanly via LangGraph `interrupt(thread_id)` for human approval rather than hallucinating qualifications.
- **Runs zero-key on CPU** — Every tool, graph branch, and endpoint works deterministically without an API key; set `GROQ_API_KEY` or `GEMINI_API_KEY` only if you want optional LLM polish on outreach notes.

## How It Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/arch-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/arch-light.svg" />
  <img alt="LangGraph MCP Agent Architecture" src="./assets/arch-light.svg" width="100%" />
</picture>

## Quickstart

```powershell
git clone https://github.com/anishpandey595/langgraph-mcp-career-agent.git
cd langgraph-mcp-career-agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# FastAPI + interactive workflow UI on http://127.0.0.1:7860
uvicorn app.main:app --host 127.0.0.1 --port 7860

# Or run the MCP server directly over stdio
python -m mcp_server.server
```

Docker:

```bash
docker build -t langgraph-mcp-career-agent .
docker run -p 7860:7860 langgraph-mcp-career-agent
```

## Tradeoffs & Current Limits

- **In-memory checkpoints by default:** Uses LangGraph `MemorySaver` out of the box, so paused HITL threads reset if the server restarts.
- **Deterministic skill matching:** Built to stay transparent and reproducible without paid LLM calls; nuanced domain synonyms rely on the bounded enrichment pass.

---

<p align="center">
  <sub>Built by <a href="https://github.com/anishpandey595">Anish Kumar Pandey</a> ·
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/mia-desktop">Mia Desktop</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
