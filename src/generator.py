"""LLM client integration, grounded answer generation, and safe retry logic."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

import httpx

from src.config import Settings
from src.guardrails import (
    audit_generated_output,
    detect_prompt_injection,
    enforce_safe_fallback,
)
from src.prompts import SYSTEM_PROMPT, build_generation_prompt
from src.schemas import (
    BotResponse,
    EvaluationDetails,
    LLMGeneratedOutput,
    QuestionExecutionRecord,
    QuestionItem,
    RetrievedChunk,
    TokenUsage,
)

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)

# Approximate per-1M token pricing (USD) for optional cost estimation only.
_MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
}


@dataclass
class LLMCallResult:
    """Raw text response and token usage returned by an LLM provider."""

    content: str
    usage: TokenUsage


class LLMClient(Protocol):
    """Protocol for LLM chat completion clients (real API or test mocks)."""

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> LLMCallResult:
        ...


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> Optional[float]:
    """Estimate API cost in USD from published token rates when model rate is known."""
    lower = model.lower()
    for key, (in_rate, out_rate) in _MODEL_PRICING_PER_1M.items():
        if key in lower:
            cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
            return round(cost, 6)
    return None


def extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from an LLM response, handling optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class HTTPXLLMClient:
    """Lightweight REST client for OpenAI and Google Gemini APIs with timeout & retries."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        openai_base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model
        self.openai_base_url = openai_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

        if self.provider not in {"openai", "gemini"}:
            raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Choose 'openai' or 'gemini'.")
        if not self.api_key:
            raise ValueError(
                f"Missing API key for provider '{self.provider}'. "
                f"Set {'OPENAI_API_KEY' if self.provider == 'openai' else 'GEMINI_API_KEY'} in .env."
            )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> LLMCallResult:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.provider == "openai":
                    return self._call_openai(system_prompt, user_prompt, temperature, max_tokens)
                return self._call_gemini(system_prompt, user_prompt, temperature, max_tokens)
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                status_code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                retryable = status_code in {429, 500, 502, 503, 504} or status_code is None
                if not retryable or attempt >= self.max_retries:
                    break
                sleep_seconds = min(8.0, 1.5 * (2**attempt))
                logger.warning("Retryable LLM API error (%s); sleeping %.1fs", exc, sleep_seconds)
                time.sleep(sleep_seconds)
            except Exception as exc:
                last_exc = exc
                break

        raise RuntimeError(f"LLM API call failed after retries: {last_exc}") from last_exc

    def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMCallResult:
        url = f"{self.openai_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        raw_usage = data.get("usage", {})
        p_tok = int(raw_usage.get("prompt_tokens", 0))
        c_tok = int(raw_usage.get("completion_tokens", 0))
        t_tok = int(raw_usage.get("total_tokens", p_tok + c_tok))
        return LLMCallResult(
            content=content,
            usage=TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                estimated_cost_usd=estimate_cost_usd(self.model, p_tok, c_tok),
            ),
        )

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMCallResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        content = "".join(p.get("text", "") for p in parts)

        meta = data.get("usageMetadata", {})
        p_tok = int(meta.get("promptTokenCount", 0))
        c_tok = int(meta.get("candidatesTokenCount", 0))
        t_tok = int(meta.get("totalTokenCount", p_tok + c_tok))
        return LLMCallResult(
            content=content,
            usage=TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                estimated_cost_usd=estimate_cost_usd(self.model, p_tok, c_tok),
            ),
        )


def build_llm_client(settings: Settings, for_judge: bool = False) -> HTTPXLLMClient:
    """Construct the configured primary or judge LLM client."""
    provider = (settings.judge_provider if for_judge and settings.judge_provider else settings.llm_provider)
    model = (settings.judge_model if for_judge and settings.judge_model else settings.active_model(provider))
    api_key = settings.active_api_key(provider)
    return HTTPXLLMClient(
        provider=provider,
        api_key=api_key,
        model=model,
        openai_base_url=settings.openai_base_url,
        timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.max_api_retries,
    )


def _merge_usage(u1: TokenUsage, u2: TokenUsage) -> TokenUsage:
    cost = None
    if u1.estimated_cost_usd is not None or u2.estimated_cost_usd is not None:
        cost = round((u1.estimated_cost_usd or 0.0) + (u2.estimated_cost_usd or 0.0), 6)
    return TokenUsage(
        prompt_tokens=u1.prompt_tokens + u2.prompt_tokens,
        completion_tokens=u1.completion_tokens + u2.completion_tokens,
        total_tokens=u1.total_tokens + u2.total_tokens,
        estimated_cost_usd=cost,
    )


class AnswerGenerator:
    """Orchestrates grounded generation, guardrail verification, and single-retry regeneration."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self.llm_client = llm_client
        self.settings = settings

    def generate(
        self,
        question_item: QuestionItem,
        retrieved_chunks: List[RetrievedChunk],
    ) -> QuestionExecutionRecord:
        """Generate and verify a structured BotResponse for a customer question."""
        start_time = time.perf_counter()
        qid = question_item.question_id
        qtext = question_item.question

        retrieved_article_ids = list(
            dict.fromkeys(item.chunk.article_id for item in retrieved_chunks)
        )
        top_rrf = retrieved_chunks[0].rrf_score if retrieved_chunks else 0.0
        top_sem = max((c.semantic_score for c in retrieved_chunks), default=0.0)
        top_kw = max((c.keyword_score for c in retrieved_chunks), default=0.0)

        # If no chunks were retrieved at all, abstain immediately without hallucination risk.
        if not retrieved_chunks:
            elapsed = time.perf_counter() - start_time
            return QuestionExecutionRecord(
                response=BotResponse(
                    question_id=qid,
                    question=qtext,
                    status="unanswered",
                    answer="The available Hearth Fibre help centre articles do not provide enough information to answer this question.",
                    citations=[],
                    evaluation=EvaluationDetails(evidence_sufficient=False, citation_valid=True),
                    requires_human_review=False,
                    reason="No relevant help centre articles were retrieved.",
                    response_time_seconds=round(elapsed, 3),
                ),
                retrieved_article_ids=[],
            )

        total_usage = TokenUsage()
        regen_count = 0
        retry_feedback: Optional[str] = None
        last_error: Optional[str] = None
        prompt_injection_flag = detect_prompt_injection(qtext)

        max_attempts = 1 + max(0, self.settings.max_regeneration_attempts)
        for attempt in range(max_attempts):
            prompt = build_generation_prompt(
                question_id=qid,
                question=qtext,
                retrieved_chunks=retrieved_chunks,
                retry_feedback=retry_feedback,
            )
            try:
                raw_result = self.llm_client.complete_json(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=self.settings.llm_temperature,
                    max_tokens=self.settings.max_output_tokens,
                )
                total_usage = _merge_usage(total_usage, raw_result.usage)
                parsed_dict = extract_json_payload(raw_result.content)
                llm_output = LLMGeneratedOutput.model_validate(parsed_dict)
            except Exception as exc:
                last_error = f"Generation/JSON validation error: {exc}"
                logger.warning("Attempt %d failed for %s: %s", attempt + 1, qid, exc)
                if attempt + 1 < max_attempts:
                    regen_count += 1
                    retry_feedback = f"Previous response could not be parsed as valid JSON schema: {exc}"
                    continue
                elapsed = time.perf_counter() - start_time
                return QuestionExecutionRecord(
                    response=BotResponse(
                        question_id=qid,
                        question=qtext,
                        status="error",
                        answer="We encountered a technical issue while processing your question. Please try again or contact Hearth Fibre support.",
                        citations=[],
                        evaluation=EvaluationDetails(evidence_sufficient=False, citation_valid=True),
                        requires_human_review=True,
                        reason=last_error,
                        response_time_seconds=round(elapsed, 3),
                    ),
                    retrieved_article_ids=retrieved_article_ids,
                    top_rrf_score=top_rrf,
                    top_semantic_score=top_sem,
                    top_keyword_score=top_kw,
                    regeneration_count=regen_count,
                    token_usage=total_usage,
                )

            audit = audit_generated_output(qtext, llm_output, retrieved_chunks)
            if audit.passed:
                elapsed = time.perf_counter() - start_time
                needs_review = (
                    llm_output.requires_human_review
                    or llm_output.status == "conflict"
                    or llm_output.conflict_detected
                )
                reason = llm_output.reason
                if prompt_injection_flag and not reason:
                    reason = "Potential prompt injection detected in user input; rules enforced."

                bot_response = BotResponse(
                    question_id=qid,
                    question=qtext,
                    status=llm_output.status,
                    answer=llm_output.answer,
                    citations=audit.normalized_citations,
                    evaluation=EvaluationDetails(
                        evidence_sufficient=llm_output.evidence_sufficient,
                        citation_valid=audit.citation_valid,
                        faithfulness_score=None,
                        unsupported_claims=[],
                        promise_violation=audit.promise_violation,
                        freshness_violation=audit.freshness_violation,
                        conflict_detected=llm_output.conflict_detected or llm_output.status == "conflict",
                    ),
                    requires_human_review=needs_review,
                    reason=reason,
                    response_time_seconds=round(elapsed, 3),
                )
                return QuestionExecutionRecord(
                    response=bot_response,
                    retrieved_article_ids=retrieved_article_ids,
                    top_rrf_score=top_rrf,
                    top_semantic_score=top_sem,
                    top_keyword_score=top_kw,
                    regeneration_count=regen_count,
                    token_usage=total_usage,
                )

            # Verification failed -> regenerate once with explicit feedback.
            if attempt + 1 < max_attempts:
                regen_count += 1
                retry_feedback = "; ".join(audit.issues)
                logger.info("Regenerating %s due to guardrail issues: %s", qid, retry_feedback)
                continue

            # Exhausted regeneration attempts -> enforce safe fallback.
            elapsed = time.perf_counter() - start_time
            fallback_resp = enforce_safe_fallback(
                question_id=qid,
                question=qtext,
                audit=audit,
                output=llm_output,
                response_time_seconds=elapsed,
            )
            return QuestionExecutionRecord(
                response=fallback_resp,
                retrieved_article_ids=retrieved_article_ids,
                top_rrf_score=top_rrf,
                top_semantic_score=top_sem,
                top_keyword_score=top_kw,
                regeneration_count=regen_count,
                token_usage=total_usage,
            )

        # Unreachable safety fallback
        elapsed = time.perf_counter() - start_time
        return QuestionExecutionRecord(
            response=BotResponse(
                question_id=qid,
                question=qtext,
                status="error",
                answer="Technical error occurred while processing the request.",
                requires_human_review=True,
                reason=last_error or "Unknown generation failure.",
                response_time_seconds=round(elapsed, 3),
            ),
            retrieved_article_ids=retrieved_article_ids,
        )
