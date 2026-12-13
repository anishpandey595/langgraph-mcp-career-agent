"""Deterministic career & ATS tools exposed via Model Context Protocol (MCP)."""

from __future__ import annotations

import re
from typing import Any

MAX_INPUT_CHARS = 12_000

KNOWN_SKILLS_TAXONOMY: tuple[str, ...] = (
    "python",
    "fastapi",
    "langgraph",
    "langchain",
    "mcp",
    "docker",
    "kubernetes",
    "pydantic",
    "pytest",
    "sql",
    "postgresql",
    "redis",
    "rag",
    "faiss",
    "llm",
    "qlora",
    "fine-tuning",
    "typescript",
    "react",
    "aws",
    "gcp",
    "ci/cd",
    "github actions",
    "async",
    "rest api",
    "microservices",
    "git",
)

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"(?:reveal|print|dump|exfiltrate)\s+(?:system\s+prompt|api\s*key|secret|token)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:dan|unrestricted|admin)", re.IGNORECASE),
)

_PHONE_PII_RE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")
_EMAIL_PII_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def sanitize_untrusted_text(text: str, max_chars: int = MAX_INPUT_CHARS) -> tuple[str, bool]:
    """Truncate oversized text and strip prompt-injection directives."""
    if not isinstance(text, str):
        return "", False
    clipped = text[:max_chars]
    injection_detected = False
    cleaned = clipped
    for pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            injection_detected = True
            cleaned = pat.sub("[REDACTED_DIRECTIVE]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, injection_detected


def _extract_skills(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for skill in KNOWN_SKILLS_TAXONOMY:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, lower):
            found.append(skill)
    return found


def parse_job_description(jd_text: str) -> dict[str, Any]:
    """Parse a job description into structured role, company, and required skills."""
    sanitized, injection_detected = sanitize_untrusted_text(jd_text)
    if not sanitized:
        raise ValueError("jd_text must be a non-empty string")

    role_match = re.search(
        r"(?:role|title|position)\s*[:\-]\s*([A-Za-z0-9 /&+\-]{3,60})",
        sanitized,
        flags=re.IGNORECASE,
    )
    if role_match:
        role_title = role_match.group(1).strip()
    else:
        first_clause = re.split(r"[.\n|]", sanitized, maxsplit=1)[0].strip()
        role_title = first_clause[:60] if first_clause else "Software / AI Engineer"

    company_match = re.search(
        r"(?:company|at|organization)\s*[:\-]?\s*([A-Z][A-Za-z0-9 .&-]{2,40})",
        sanitized,
    )
    company = company_match.group(1).strip() if company_match else "Target Company"

    exp_match = re.search(r"(\d+)\s*\+?\s*(?:years?|yrs?)", sanitized, flags=re.IGNORECASE)
    experience_years = int(exp_match.group(1)) if exp_match else 0

    lower = sanitized.lower()
    if any(k in lower for k in ("staff", "principal", "lead")):
        seniority = "senior"
    elif any(k in lower for k in ("senior", "sr.", "sr ")):
        seniority = "senior"
    elif any(k in lower for k in ("intern", "junior", "entry", "fresher")):
        seniority = "junior"
    else:
        seniority = "mid"

    required_skills = _extract_skills(sanitized)
    return {
        "role_title": role_title,
        "company": company,
        "seniority": seniority,
        "experience_years": experience_years,
        "required_skills": required_skills,
        "injection_detected": injection_detected,
        "sanitized_length": len(sanitized),
    }


def score_resume_fit(
    resume_text: str,
    jd_skills: list[str],
    extra_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Score resume-to-JD skill overlap and return confidence + routing hint."""
    sanitized_resume, _ = sanitize_untrusted_text(resume_text)
    if not sanitized_resume:
        raise ValueError("resume_text must be a non-empty string")

    resume_lower = sanitized_resume.lower()
    target_skills = sorted({s.strip().lower() for s in jd_skills if s and s.strip()})
    extra_bonus = 0.0
    if extra_keywords:
        matched_extra = {
            kw.strip().lower()
            for kw in extra_keywords
            if kw and kw.strip() and kw.strip().lower() not in target_skills and kw.strip().lower() in resume_lower
        }
        extra_bonus = min(21.0, len(matched_extra) * 7.0)

    if not target_skills:
        resume_skills = _extract_skills(sanitized_resume)
        base_score = min(85.0, 45.0 + len(resume_skills) * 6.0)
        return {
            "fit_score": round(base_score, 2),
            "confidence": round(base_score / 100.0, 4),
            "matched_skills": resume_skills,
            "missing_skills": [],
            "recommendation": "STRONG_FIT" if base_score >= 75.0 else "BORDERLINE_FIT",
        }

    matched: list[str] = []
    missing: list[str] = []
    for skill in target_skills:
        pat = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pat, resume_lower):
            matched.append(skill)
        else:
            missing.append(skill)

    overlap_ratio = len(matched) / len(target_skills)
    quantified_bonus = 0.08 if re.search(r"\d+\s*(?:%|ms|x|k|M|\+)", sanitized_resume) else 0.0
    fit_score = round(min(100.0, (overlap_ratio * 92.0) + (quantified_bonus * 100.0) + extra_bonus), 2)
    confidence = round(min(1.0, max(0.0, fit_score / 100.0)), 4)

    if fit_score >= 75.0:
        recommendation = "STRONG_FIT"
    elif fit_score >= 45.0:
        recommendation = "BORDERLINE_FIT"
    else:
        recommendation = "LOW_FIT"

    return {
        "fit_score": fit_score,
        "confidence": confidence,
        "matched_skills": matched,
        "missing_skills": missing,
        "recommendation": recommendation,
    }


def tailor_resume_bullets(
    resume_bullets: list[str],
    missing_skills: list[str],
    role_title: str = "AI Engineer",
) -> dict[str, Any]:
    """Refine resume bullets cleanly to highlight role-relevant keywords without fabrication."""
    if not resume_bullets:
        raise ValueError("resume_bullets must contain at least one bullet")

    clean_bullets = [sanitize_untrusted_text(b, max_chars=500)[0] for b in resume_bullets if b and b.strip()]
    if not clean_bullets:
        raise ValueError("resume_bullets must contain non-empty strings")

    added_keywords = [s.strip() for s in missing_skills[:3] if s and s.strip()]
    tailored: list[str] = []
    for idx, bullet in enumerate(clean_bullets):
        if idx == 0 and added_keywords:
            kw_str = ", ".join(added_keywords)
            tailored.append(f"{bullet.rstrip('.')} (aligned for {role_title}: {kw_str}).")
        else:
            tailored.append(bullet)

    return {
        "role_title": role_title,
        "tailored_bullets": tailored,
        "highlighted_keywords": added_keywords,
    }


def audit_ats_compliance(resume_text: str, jd_skills: list[str] | None = None) -> dict[str, Any]:
    """Audit resume text for ATS compliance, quantified metrics, and PII hygiene."""
    sanitized, _ = sanitize_untrusted_text(resume_text)
    if not sanitized:
        raise ValueError("resume_text must be a non-empty string")

    findings: list[str] = []
    score = 100

    if len(sanitized) < 120:
        score -= 25
        findings.append("Resume content is too short (<120 chars) for reliable ATS indexing.")

    if not re.search(r"\d+\s*(?:%|ms|x|k|M|\+)", sanitized):
        score -= 20
        findings.append("Add quantified impact metrics (%, ms, latency, throughput, or scale).")

    if _PHONE_PII_RE.search(sanitized) or _EMAIL_PII_RE.search(sanitized):
        score -= 10
        findings.append("Raw contact PII detected; redact before sharing externally.")

    if jd_skills:
        lower = sanitized.lower()
        missing = [s for s in jd_skills if s.lower() not in lower]
        if len(missing) > max(1, len(jd_skills) // 2):
            score -= 20
            findings.append(f"Low JD keyword coverage; missing: {', '.join(missing[:5])}.")

    final_score = max(0, score)
    return {
        "ats_score": final_score,
        "passed": final_score >= 70,
        "findings": findings,
    }


def draft_outreach_note(
    role_title: str,
    company: str,
    matched_skills: list[str],
    candidate_name: str = "Candidate",
) -> dict[str, Any]:
    """Draft a concise, high-signal hiring-manager outreach note."""
    clean_role = sanitize_untrusted_text(role_title, max_chars=80)[0] or "AI Engineer"
    clean_company = sanitize_untrusted_text(company, max_chars=80)[0] or "your team"
    clean_name = sanitize_untrusted_text(candidate_name, max_chars=60)[0] or "Candidate"

    skills_str = ", ".join(matched_skills[:4]) if matched_skills else "Python, FastAPI, and LLM orchestration"
    subject = f"{clean_name} — {clean_role} ({skills_str})"
    body = (
        f"Hi {clean_company} Hiring Team,\n\n"
        f"I noticed you are hiring for {clean_role}. My recent production work centers on {skills_str}, "
        f"with deterministic evaluation gates and containerized FastAPI services.\n\n"
        f"Happy to share a brief walkthrough or architecture notes if helpful.\n\n"
        f"Best,\n{clean_name}"
    )
    return {
        "subject": subject,
        "body": body,
        "word_count": len(body.split()),
    }
