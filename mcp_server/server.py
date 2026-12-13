"""MCP JSON-RPC 2.0 Server & HTTP/stdio bridge for career/ATS tools."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from mcp_server.tools import (
    audit_ats_compliance,
    draft_outreach_note,
    parse_job_description,
    score_resume_fit,
    tailor_resume_bullets,
)

MCP_PROTOCOL_VERSION = "2024-11-05"


class ParseJDInput(BaseModel):
    jd_text: str = Field(..., min_length=1)


class ScoreResumeFitInput(BaseModel):
    resume_text: str = Field(..., min_length=1)
    jd_skills: list[str] = Field(default_factory=list)
    extra_keywords: list[str] | None = Field(default=None)


class TailorBulletsInput(BaseModel):
    resume_bullets: list[str] = Field(..., min_length=1)
    missing_skills: list[str] = Field(default_factory=list)
    role_title: str = Field(default="AI Engineer")


class AuditATSInput(BaseModel):
    resume_text: str = Field(..., min_length=1)
    jd_skills: list[str] | None = Field(default=None)


class DraftOutreachInput(BaseModel):
    role_title: str = Field(..., min_length=1)
    company: str = Field(default="Target Company")
    matched_skills: list[str] = Field(default_factory=list)
    candidate_name: str = Field(default="Candidate")


class MCPToolSpec:
    """Metadata + validator + callable for a registered MCP tool."""

    def __init__(
        self,
        name: str,
        description: str,
        input_model: type[BaseModel],
        handler: Callable[..., dict[str, Any]],
    ) -> None:
        self.name = name
        self.description = description
        self.input_model = input_model
        self.handler = handler

    def to_mcp_descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_model.model_json_schema(),
        }


class MCPServer:
    """JSON-RPC 2.0 Model Context Protocol server."""

    def __init__(self) -> None:
        self._tools: dict[str, MCPToolSpec] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        specs = [
            MCPToolSpec(
                name="parse_job_description",
                description="Parse a job description into role, company, seniority, and required skills.",
                input_model=ParseJDInput,
                handler=parse_job_description,
            ),
            MCPToolSpec(
                name="score_resume_fit",
                description="Score resume-to-JD skill overlap with confidence and fit recommendation.",
                input_model=ScoreResumeFitInput,
                handler=score_resume_fit,
            ),
            MCPToolSpec(
                name="tailor_resume_bullets",
                description="Tailor resume bullets to highlight target JD keywords without fabrication.",
                input_model=TailorBulletsInput,
                handler=tailor_resume_bullets,
            ),
            MCPToolSpec(
                name="audit_ats_compliance",
                description="Audit resume text for ATS keyword coverage, metrics, and PII hygiene.",
                input_model=AuditATSInput,
                handler=audit_ats_compliance,
            ),
            MCPToolSpec(
                name="draft_outreach_note",
                description="Draft a concise recruiter/hiring-manager outreach note.",
                input_model=DraftOutreachInput,
                handler=draft_outreach_note,
            ),
        ]
        for spec in specs:
            self._tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, Any]]:
        return [spec.to_mcp_descriptor() for spec in self._tools.values()]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown MCP tool: {name}")
        spec = self._tools[name]
        validated = spec.input_model.model_validate(arguments or {})
        return spec.handler(**validated.model_dump())

    @staticmethod
    def _error_response(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def handle_request(self, payload: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any] | list[dict[str, Any]]:
        """Handle a single JSON-RPC 2.0 request or a batch list."""
        if isinstance(payload, list):
            if not payload:
                return self._error_response(None, -32600, "Invalid Request: empty batch")
            return [self._handle_single(item) for item in payload]
        if not isinstance(payload, dict):
            return self._error_response(None, -32600, "Invalid Request: expected JSON object")
        return self._handle_single(payload)

    def _handle_single(self, req: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(req, dict):
            return self._error_response(None, -32600, "Invalid Request")
        req_id = req.get("id")
        if req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
            return self._error_response(req_id, -32600, "Invalid Request: missing jsonrpc='2.0' or method")

        method = req["method"]
        params = req.get("params") or {}
        if not isinstance(params, dict):
            return self._error_response(req_id, -32602, "Invalid params: expected object")

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "career-ats-mcp", "version": "1.0.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            if not isinstance(tool_name, str) or not tool_name:
                return self._error_response(req_id, -32602, "Invalid params: 'name' is required")
            if not isinstance(arguments, dict):
                return self._error_response(req_id, -32602, "Invalid params: 'arguments' must be an object")
            if tool_name not in self._tools:
                return self._error_response(req_id, -32601, f"Tool not found: {tool_name}")

            try:
                result = self.call_tool(tool_name, arguments)
            except (ValidationError, ValueError) as exc:
                return self._error_response(req_id, -32602, "Invalid tool arguments", data=str(exc))
            except Exception as exc:  # noqa: BLE001
                return self._error_response(req_id, -32603, "Internal tool error", data=str(exc))

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "structuredContent": result,
                    "isError": False,
                },
            }

        return self._error_response(req_id, -32601, f"Method not found: {method}")

    def handle_raw_json(self, raw_line: str) -> str:
        """Parse raw JSON-RPC string and return serialized JSON-RPC response."""
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return json.dumps(self._error_response(None, -32700, f"Parse error: {exc}"))
        return json.dumps(self.handle_request(payload), ensure_ascii=False)


def stdio_loop(server: MCPServer | None = None) -> None:
    """Run blocking stdio JSON-RPC loop for MCP clients."""
    srv = server or MCPServer()
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        sys.stdout.write(srv.handle_raw_json(stripped) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    stdio_loop()
