"""Rule-based and LLM-as-a-Judge evaluation plus batch summary reporting."""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional

from src.generator import LLMClient, extract_json_payload
from src.prompts import JUDGE_SYSTEM_PROMPT, build_judge_prompt
from src.schemas import (
    JudgeOutput,
    QuestionExecutionRecord,
    QuestionItem,
    RetrievedChunk,
    SummaryReport,
    TokenUsage,
)

logger = logging.getLogger(__name__)


class AnswerEvaluator:
    """Evaluates generated answers using rule-based checks and optional LLM-as-a-Judge."""

    def __init__(self, judge_client: Optional[LLMClient] = None, judge_enabled: bool = True) -> None:
        self.judge_client = judge_client
        self.judge_enabled = judge_enabled and (judge_client is not None)

    def evaluate_single(
        self,
        record: QuestionExecutionRecord,
        retrieved_chunks: List[RetrievedChunk],
    ) -> QuestionExecutionRecord:
        """Run evaluation on a single QuestionExecutionRecord and update its evaluation fields."""
        resp = record.response
        if resp.status == "error":
            return record

        # Skip LLM judge for pure unanswered abstentions when no claims were made,
        # or run judge to confirm whether abstention / answer was faithful & relevant.
        if not self.judge_enabled or self.judge_client is None:
            return record

        try:
            prompt = build_judge_prompt(resp, retrieved_chunks)
            raw = self.judge_client.complete_json(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=450,
            )
            parsed = extract_json_payload(raw.content)
            judge = JudgeOutput.model_validate(parsed)

            # Accumulate judge token usage
            u1, u2 = record.token_usage, raw.usage
            cost = None
            if u1.estimated_cost_usd is not None or u2.estimated_cost_usd is not None:
                cost = round((u1.estimated_cost_usd or 0.0) + (u2.estimated_cost_usd or 0.0), 6)
            record.token_usage = TokenUsage(
                prompt_tokens=u1.prompt_tokens + u2.prompt_tokens,
                completion_tokens=u1.completion_tokens + u2.completion_tokens,
                total_tokens=u1.total_tokens + u2.total_tokens,
                estimated_cost_usd=cost,
            )

            ev = resp.evaluation
            ev.faithfulness_score = judge.faithfulness_score
            ev.answer_relevance = judge.answer_relevance
            ev.citation_correct = judge.citation_correct and len(judge.incorrect_citations) == 0
            ev.citation_complete = judge.citation_complete
            ev.evidence_sufficient = judge.evidence_sufficient
            ev.unsupported_claims = judge.unsupported_claims
            ev.missing_conditions = judge.missing_conditions
            ev.promise_violation = ev.promise_violation or judge.unauthorized_promise
            ev.freshness_violation = ev.freshness_violation or judge.outdated_policy_used
            if not judge.conflict_handled_safely:
                ev.conflict_detected = True

            if (
                judge.unsupported_claims
                or judge.unauthorized_promise
                or judge.outdated_policy_used
                or not judge.citation_correct
                or not judge.conflict_handled_safely
                or judge.faithfulness_score < 0.7
            ):
                resp.requires_human_review = True
                if judge.notes:
                    record.judge_notes = judge.notes
                    resp.reason = resp.reason or judge.notes
        except Exception as exc:
            logger.warning("LLM judge evaluation failed for %s: %s", resp.question_id, exc)
            record.judge_notes = f"Judge evaluation skipped due to error: {exc}"

        return record


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[idx]


def build_summary_report(
    records: List[QuestionExecutionRecord],
    total_articles: int,
    total_chunks: int,
    total_execution_time_seconds: float,
    questions: Optional[List[QuestionItem]] = None,
) -> SummaryReport:
    """Aggregate mutually exclusive status counts and evaluation metrics from real execution."""
    total_q = len(records)
    answered = sum(1 for r in records if r.response.status == "answered")
    partial = sum(1 for r in records if r.response.status == "partial")
    unanswered = sum(1 for r in records if r.response.status == "unanswered")
    conflict = sum(1 for r in records if r.response.status == "conflict")
    error = sum(1 for r in records if r.response.status == "error")

    # Sanity check: all 5 mutually exclusive status counts sum to total_q.
    assert answered + partial + unanswered + conflict + error == total_q

    not_fully_answered = total_q - answered
    denom = max(1, total_q)

    non_error = [r for r in records if r.response.status != "error"]
    cite_valid_count = sum(1 for r in non_error if r.response.evaluation.citation_valid)
    cite_valid_rate = (cite_valid_count / len(non_error) * 100.0) if non_error else 0.0

    faith_scores = [
        r.response.evaluation.faithfulness_score
        for r in non_error
        if r.response.evaluation.faithfulness_score is not None
    ]
    rel_scores = [
        r.response.evaluation.answer_relevance
        for r in non_error
        if r.response.evaluation.answer_relevance is not None
    ]
    cite_correct_vals = [
        r.response.evaluation.citation_correct
        for r in non_error
        if r.response.evaluation.citation_correct is not None
    ]
    cite_complete_vals = [
        r.response.evaluation.citation_complete
        for r in non_error
        if r.response.evaluation.citation_complete is not None
    ]

    unsupported_claims_count = sum(len(r.response.evaluation.unsupported_claims) for r in records)
    promise_violations = sum(1 for r in records if r.response.evaluation.promise_violation)
    freshness_violations = sum(1 for r in records if r.response.evaluation.freshness_violation)
    conflict_issues = sum(
        1 for r in records if r.response.evaluation.conflict_detected and r.response.status != "conflict"
    )
    human_review_count = sum(1 for r in records if r.response.requires_human_review)

    latencies = [
        r.response.response_time_seconds
        for r in records
        if r.response.response_time_seconds is not None
    ]
    avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    p95_latency = round(_percentile(latencies, 0.95), 3)

    # Check whether human-reviewed ground truth was supplied.
    answer_correctness = "unverified (no human-reviewed ground truth provided)"
    refusal_accuracy = "unverified (no human-reviewed ground truth provided)"
    if questions:
        q_by_id: Dict[str, QuestionItem] = {q.question_id: q for q in questions}
        labeled_refusals = [
            (r.response.status, q_by_id[r.response.question_id].expected_status)
            for r in records
            if r.response.question_id in q_by_id and q_by_id[r.response.question_id].expected_status
        ]
        if labeled_refusals:
            matches = sum(
                1
                for got, exp in labeled_refusals
                if (got == "unanswered") == (exp == "unanswered")
            )
            refusal_accuracy = f"{matches / len(labeled_refusals) * 100.0:.1f}% ({matches}/{len(labeled_refusals)})"

    # Token usage & estimated cost
    p_tok = sum(r.token_usage.prompt_tokens for r in records)
    c_tok = sum(r.token_usage.completion_tokens for r in records)
    t_tok = sum(r.token_usage.total_tokens for r in records)
    costs = [r.token_usage.estimated_cost_usd for r in records if r.token_usage.estimated_cost_usd is not None]
    total_cost = round(sum(costs), 6) if costs else None

    return SummaryReport(
        total_articles_loaded=total_articles,
        total_chunks_generated=total_chunks,
        total_questions_processed=total_q,
        fully_answered_questions=answered,
        partially_answered_questions=partial,
        unanswered_questions=unanswered,
        unresolved_conflicts=conflict,
        technical_errors=error,
        total_questions_not_fully_answered=not_fully_answered,
        answer_coverage_percentage=round(answered / denom * 100.0, 2),
        partial_answer_rate_percentage=round(partial / denom * 100.0, 2),
        abstention_rate_percentage=round(unanswered / denom * 100.0, 2),
        citation_validity_rate_percentage=round(cite_valid_rate, 2),
        citation_correctness_rate_percentage=(
            round(sum(1 for x in cite_correct_vals if x) / len(cite_correct_vals) * 100.0, 2)
            if cite_correct_vals
            else None
        ),
        citation_completeness_rate_percentage=(
            round(sum(1 for x in cite_complete_vals if x) / len(cite_complete_vals) * 100.0, 2)
            if cite_complete_vals
            else None
        ),
        evaluated_faithfulness_score=(
            round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else None
        ),
        evaluated_relevance_score=(
            round(sum(rel_scores) / len(rel_scores), 4) if rel_scores else None
        ),
        answer_correctness=answer_correctness,
        refusal_accuracy=refusal_accuracy,
        unsupported_claims_detected=unsupported_claims_count,
        unauthorized_promises_detected=promise_violations,
        outdated_policy_violations_detected=freshness_violations,
        conflict_handling_issues_detected=conflict_issues,
        questions_requiring_human_review=human_review_count,
        average_response_time_seconds=avg_latency,
        p95_response_time_seconds=p95_latency,
        error_rate_percentage=round(error / denom * 100.0, 2),
        total_execution_time_seconds=round(total_execution_time_seconds, 3),
        token_usage=TokenUsage(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=total_cost,
        ),
    )
