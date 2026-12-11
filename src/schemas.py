"""Pydantic data models and structured response schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


AnswerStatus = Literal["answered", "partial", "unanswered", "conflict", "error"]


class Article(BaseModel):
    """Normalized representation of a Help Centre article and its metadata."""

    article_id: str
    title: str
    content: str
    raw_content: str = ""
    url: Optional[str] = None
    publication_date: Optional[str] = None
    updated_date: Optional[str] = None
    effective_date: Optional[str] = None
    version: Optional[str] = None
    supersedes: List[str] = Field(default_factory=list)
    superseded_by: List[str] = Field(default_factory=list)
    is_outdated: bool = False
    outdated_reason: Optional[str] = None
    source_path: Optional[str] = None


class ArticleChunk(BaseModel):
    """A retrievable chunk of an article with preserved metadata."""

    chunk_id: str
    article_id: str
    title: str
    text: str
    chunk_index: int
    token_count: int
    url: Optional[str] = None
    publication_date: Optional[str] = None
    updated_date: Optional[str] = None
    effective_date: Optional[str] = None
    version: Optional[str] = None
    is_outdated: bool = False
    outdated_reason: Optional[str] = None
    supersedes: List[str] = Field(default_factory=list)
    superseded_by: List[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """A chunk scored by semantic, keyword, and Reciprocal Rank Fusion retrieval."""

    chunk: ArticleChunk
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    rrf_score: float = 0.0
    semantic_rank: Optional[int] = None
    keyword_rank: Optional[int] = None


class QuestionItem(BaseModel):
    """A single customer question loaded from the dataset."""

    question_id: str
    question: str
    expected_answer: Optional[str] = None
    expected_status: Optional[str] = None


class Citation(BaseModel):
    """Citation attached to factual claims in the answer."""

    article_id: str
    title: str
    url: Optional[str] = None
    supporting_evidence: str = ""


class EvaluationDetails(BaseModel):
    """Verification and evaluation signals attached to a single answer."""

    evidence_sufficient: bool = False
    citation_valid: bool = True
    faithfulness_score: Optional[float] = None
    unsupported_claims: List[str] = Field(default_factory=list)
    promise_violation: bool = False
    freshness_violation: bool = False
    conflict_detected: bool = False
    citation_correct: Optional[bool] = None
    citation_complete: Optional[bool] = None
    answer_relevance: Optional[float] = None
    missing_conditions: List[str] = Field(default_factory=list)


class BotResponse(BaseModel):
    """Top-level structured output for a customer question (Section 8 schema)."""

    question_id: str
    question: str
    status: AnswerStatus
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    evaluation: EvaluationDetails = Field(default_factory=EvaluationDetails)
    requires_human_review: bool = False
    reason: Optional[str] = None
    response_time_seconds: Optional[float] = None

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: AnswerStatus) -> AnswerStatus:
        return value


class LLMGeneratedOutput(BaseModel):
    """Structured JSON schema expected directly from the generation LLM."""

    status: Literal["answered", "partial", "unanswered", "conflict"]
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    evidence_sufficient: bool = True
    conflict_detected: bool = False
    requires_human_review: bool = False
    reason: Optional[str] = None


class JudgeOutput(BaseModel):
    """Structured output returned by the LLM-as-a-Judge evaluator."""

    faithfulness_score: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    citation_correct: bool = True
    citation_complete: bool = True
    evidence_sufficient: bool = True
    unsupported_claims: List[str] = Field(default_factory=list)
    missing_conditions: List[str] = Field(default_factory=list)
    incorrect_citations: List[str] = Field(default_factory=list)
    outdated_policy_used: bool = False
    unauthorized_promise: bool = False
    conflict_handled_safely: bool = True
    notes: Optional[str] = None


class TokenUsage(BaseModel):
    """Cumulative token usage and cost tracking."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Optional[float] = None


class QuestionExecutionRecord(BaseModel):
    """Internal execution record combining BotResponse with retrieval & token telemetry."""

    response: BotResponse
    retrieved_article_ids: List[str] = Field(default_factory=list)
    top_rrf_score: float = 0.0
    top_semantic_score: float = 0.0
    top_keyword_score: float = 0.0
    regeneration_count: int = 0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    judge_notes: Optional[str] = None


class SummaryReport(BaseModel):
    """Aggregated summary metrics for the full batch run (Section 11)."""

    total_articles_loaded: int
    total_chunks_generated: int
    total_questions_processed: int
    fully_answered_questions: int
    partially_answered_questions: int
    unanswered_questions: int
    unresolved_conflicts: int
    technical_errors: int
    total_questions_not_fully_answered: int
    answer_coverage_percentage: float
    partial_answer_rate_percentage: float
    abstention_rate_percentage: float
    citation_validity_rate_percentage: float
    citation_correctness_rate_percentage: Optional[float] = None
    citation_completeness_rate_percentage: Optional[float] = None
    evaluated_faithfulness_score: Optional[float] = None
    evaluated_relevance_score: Optional[float] = None
    answer_correctness: str = "unverified (no human-reviewed ground truth provided)"
    refusal_accuracy: str = "unverified (no human-reviewed ground truth provided)"
    unsupported_claims_detected: int
    unauthorized_promises_detected: int
    outdated_policy_violations_detected: int
    conflict_handling_issues_detected: int
    questions_requiring_human_review: int
    average_response_time_seconds: float
    p95_response_time_seconds: float
    error_rate_percentage: float
    total_execution_time_seconds: float
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    metadata: Dict[str, Any] = Field(default_factory=dict)
