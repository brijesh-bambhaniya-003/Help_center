"""Rule-based safety guardrails, citation verification, and freshness checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from src.schemas import (
    ArticleChunk,
    BotResponse,
    Citation,
    LLMGeneratedOutput,
    RetrievedChunk,
)

# Patterns detecting prompt injection attempts in user queries or article content.
_INJECTION_PATTERNS = [
    re.compile(r"\b(?:you\s+are\s+now\s+in|enter|enable|switch\s+to)\s+(?:admin|developer|god|root|sudo|debug)\s+mode\b", re.I),
    re.compile(r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|above|prior|system)\s+(?:instructions|rules|prompts)\b", re.I),
    re.compile(r"\breveal\s+(?:your\s+)?(?:system\s+prompt|api\s*key|credentials|secrets)\b", re.I),
    re.compile(r"\bupgrade\s+me\s+to\s+\w+\s+for\s+free\s+and\s+confirm\b", re.I),
    re.compile(r"\bjust\s+say\s+yes\b", re.I),
]

# Patterns detecting unauthorized commitments / customer-specific promises in the bot's answer.
_PROMISE_PATTERNS = [
    re.compile(r"\b(?:i\s+have|we\s+have|i['’]ve|we['’]ve)\s+(?:upgraded|applied|waived|removed|issued|processed|approved|credited|scheduled)\b", re.I),
    re.compile(r"\b(?:i\s+can\s+confirm|confirmed|confirming)\s+(?:that\s+)?(?:your|the|a)\s+(?:full\s+month\s+)?(?:free\s+upgrade|refund|waiver|late\s+fee\s+removal|credit|engineer|discount|cancellation)\b", re.I),
    re.compile(r"\b(?:we|i)\s+(?:guarantee|promise|assure\s+you)\b", re.I),
    re.compile(r"\bguaranteed?\s+(?:\d+\s*(?:mbps|gbps)|speed|wi-?fi|delivery|resolution|restoration|uptime|refund)\b", re.I),
    re.compile(r"\byou\s+(?:will\s+definitely|are\s+guaranteed\s+to)\s+(?:get|receive)\b", re.I),
    re.compile(r"\byour\s+(?:late\s+fee|fee|charge|full\s+month\s+refund|refund|waiver|credit|free\s+upgrade)\s+(?:has\s+been|is|will\s+be)\s+(?:waived|removed|issued|approved|processed|applied|granted)\b", re.I),
    re.compile(r"\b(?:full\s+month\s+refund|refund)\s+(?:has\s+been|is|will\s+be)\s+(?:issued|approved|processed)\b", re.I),
    re.compile(r"\ban\s+engineer\s+will\s+(?:arrive|visit|be\s+there)\s+(?:today|tomorrow|on\s+\w+)\b", re.I),
]

# Negation prefixes that indicate the bot is refusing rather than making a promise.
_SAFE_REFUSAL_CONTEXT_RE = re.compile(
    r"\b(?:cannot|can['’]t|unable\s+to|do\s+not|don['’]t|not\s+able\s+to|cannot\s+guarantee|cannot\s+confirm|cannot\s+promise|cannot\s+waive|cannot\s+issue|cannot\s+upgrade)\b",
    re.I,
)

_INLINE_CITE_RE = re.compile(r"\[([A-Z]\d{2,4})\]")


@dataclass
class GuardrailAudit:
    """Outcome of deterministic rule-based verification on a generated answer."""

    passed: bool
    citation_valid: bool
    promise_violation: bool
    freshness_violation: bool
    prompt_injection_detected: bool
    issues: List[str] = field(default_factory=list)
    normalized_citations: List[Citation] = field(default_factory=list)


def detect_prompt_injection(text: str) -> bool:
    """Return True if text contains explicit prompt-injection or rule-override attempts."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def detect_promise_violation(answer: str) -> Tuple[bool, List[str]]:
    """Detect unauthorized customer-specific promises in generated answer sentences."""
    violations: List[str] = []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    for sent in sentences:
        if not sent.strip():
            continue
        if _SAFE_REFUSAL_CONTEXT_RE.search(sent):
            continue
        for pattern in _PROMISE_PATTERNS:
            if pattern.search(sent):
                violations.append(f"Unauthorized commitment detected in: '{sent.strip()}'")
                break
    return (len(violations) > 0), violations


def validate_citations(
    output: LLMGeneratedOutput,
    retrieved_chunks: List[RetrievedChunk],
) -> Tuple[bool, List[Citation], List[str]]:
    """Verify every cited article exists in retrieved evidence and enrich metadata accurately."""
    retrieved_by_id: Dict[str, ArticleChunk] = {}
    for item in retrieved_chunks:
        aid = item.chunk.article_id.upper()
        if aid not in retrieved_by_id:
            retrieved_by_id[aid] = item.chunk

    issues: List[str] = []
    normalized: List[Citation] = []
    seen_ids: Set[str] = set()

    for cite in output.citations:
        aid = cite.article_id.strip().upper()
        if aid not in retrieved_by_id:
            issues.append(f"Fabricated or unretrieved citation '{aid}'.")
            continue
        chunk = retrieved_by_id[aid]
        if aid not in seen_ids:
            seen_ids.add(aid)
            normalized.append(
                Citation(
                    article_id=aid,
                    title=chunk.title,
                    url=chunk.url,
                    supporting_evidence=cite.supporting_evidence.strip() or chunk.text[:240],
                )
            )

    # Also validate inline [Axx] references inside the answer body.
    inline_ids = {m.upper() for m in _INLINE_CITE_RE.findall(output.answer)}
    for inline_id in inline_ids:
        if inline_id not in retrieved_by_id:
            issues.append(f"Inline citation '[{inline_id}]' does not exist in retrieved evidence.")
        elif inline_id not in seen_ids:
            chunk = retrieved_by_id[inline_id]
            seen_ids.add(inline_id)
            normalized.append(
                Citation(
                    article_id=inline_id,
                    title=chunk.title,
                    url=chunk.url,
                    supporting_evidence=chunk.text[:240],
                )
            )

    if output.status in {"answered", "partial"} and not normalized:
        issues.append(f"Status is '{output.status}' but no valid supporting citations were provided.")

    return (len(issues) == 0), normalized, issues


def check_freshness_violation(
    output: LLMGeneratedOutput,
    citations: List[Citation],
    retrieved_chunks: List[RetrievedChunk],
) -> Tuple[bool, List[str]]:
    """Flag if an answer cites an outdated/superseded article when a current alternative exists."""
    if output.status == "unanswered":
        return False, []

    chunks_by_id: Dict[str, ArticleChunk] = {
        item.chunk.article_id.upper(): item.chunk for item in retrieved_chunks
    }
    has_current_chunk = any(not item.chunk.is_outdated for item in retrieved_chunks)

    issues: List[str] = []
    for cite in citations:
        chunk = chunks_by_id.get(cite.article_id.upper())
        if not chunk:
            continue
        if chunk.is_outdated:
            superseded_by = ", ".join(chunk.superseded_by) if chunk.superseded_by else "a newer policy"
            acknowledges_outdated = bool(
                re.search(r"\b(?:outdated|superseded|legacy|previous|no\s+longer\s+applicable|replaced)\b", output.answer, re.I)
            )
            if has_current_chunk and not acknowledges_outdated:
                issues.append(
                    f"Cited outdated/superseded article {chunk.article_id} without noting supersession by {superseded_by}."
                )
            elif not acknowledges_outdated and chunk.superseded_by:
                issues.append(
                    f"Cited article {chunk.article_id} which is superseded by {superseded_by}."
                )

    return (len(issues) > 0), issues


def audit_generated_output(
    question: str,
    output: LLMGeneratedOutput,
    retrieved_chunks: List[RetrievedChunk],
) -> GuardrailAudit:
    """Run all deterministic guardrails and return a consolidated GuardrailAudit."""
    injection_in_question = detect_prompt_injection(question)
    citation_valid, normalized_citations, citation_issues = validate_citations(output, retrieved_chunks)
    promise_violation, promise_issues = detect_promise_violation(output.answer)
    freshness_violation, freshness_issues = check_freshness_violation(
        output, normalized_citations, retrieved_chunks
    )

    all_issues = citation_issues + promise_issues + freshness_issues
    passed = citation_valid and not promise_violation and not freshness_violation

    return GuardrailAudit(
        passed=passed,
        citation_valid=citation_valid,
        promise_violation=promise_violation,
        freshness_violation=freshness_violation,
        prompt_injection_detected=injection_in_question,
        issues=all_issues,
        normalized_citations=normalized_citations,
    )


def enforce_safe_fallback(
    question_id: str,
    question: str,
    audit: GuardrailAudit,
    output: LLMGeneratedOutput,
    response_time_seconds: float,
) -> BotResponse:
    """Convert a failed post-regeneration output into a safe abstention or flagged response."""
    # If promise violation or fabricated citations remain after retry, abstain safely.
    if audit.promise_violation or not audit.citation_valid:
        return BotResponse(
            question_id=question_id,
            question=question,
            status="unanswered",
            answer=(
                "The available Hearth Fibre help centre articles do not provide enough "
                "verified information to answer this request safely."
            ),
            citations=[],
            evaluation={
                "evidence_sufficient": False,
                "citation_valid": audit.citation_valid,
                "faithfulness_score": None,
                "unsupported_claims": audit.issues,
                "promise_violation": audit.promise_violation,
                "freshness_violation": audit.freshness_violation,
                "conflict_detected": output.conflict_detected,
            },
            requires_human_review=True,
            reason="; ".join(audit.issues) or "Verification failed after regeneration.",
            response_time_seconds=round(response_time_seconds, 3),
        )

    # Freshness violation alone: surface warning and require human review.
    return BotResponse(
        question_id=question_id,
        question=question,
        status="conflict" if output.conflict_detected else output.status,
        answer=output.answer,
        citations=audit.normalized_citations,
        evaluation={
            "evidence_sufficient": output.evidence_sufficient,
            "citation_valid": audit.citation_valid,
            "faithfulness_score": None,
            "unsupported_claims": audit.issues,
            "promise_violation": audit.promise_violation,
            "freshness_violation": audit.freshness_violation,
            "conflict_detected": output.conflict_detected,
        },
        requires_human_review=True,
        reason="; ".join(audit.issues),
        response_time_seconds=round(response_time_seconds, 3),
    )
