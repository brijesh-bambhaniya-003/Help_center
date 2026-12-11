"""Main batch-processing pipeline for Hearth Fibre Help Centre Answer Bot."""

from __future__ import annotations

import csv
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.config import Settings
from src.evaluation import AnswerEvaluator, build_summary_report
from src.generator import AnswerGenerator, LLMClient, build_llm_client
from src.ingestion import load_articles, load_questions
from src.preprocessing import annotate_outdated_articles, chunk_articles
from src.retrieval import EmbeddingBackend, HybridRetriever
from src.schemas import Article, ArticleChunk, QuestionExecutionRecord, QuestionItem, RetrievedChunk, SummaryReport

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hearth_fibre")


class HearthFibrePipeline:
    """End-to-end Hybrid RAG pipeline for single-question and batch execution."""

    def __init__(
        self,
        settings: Settings,
        articles: List[Article],
        chunks: List[ArticleChunk],
        retriever: HybridRetriever,
        generator: AnswerGenerator,
        evaluator: AnswerEvaluator,
    ) -> None:
        self.settings = settings
        self.articles = articles
        self.chunks = chunks
        self.retriever = retriever
        self.generator = generator
        self.evaluator = evaluator

    @classmethod
    def build(
        cls,
        settings: Settings,
        llm_client: Optional[LLMClient] = None,
        judge_client: Optional[LLMClient] = None,
        embedder: Optional[EmbeddingBackend] = None,
    ) -> "HearthFibrePipeline":
        """Load articles, preprocess, chunk, index, and initialize LLM modules."""
        articles = load_articles(settings.articles_dir)
        articles = annotate_outdated_articles(articles)
        chunks = chunk_articles(
            articles,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )
        retriever = HybridRetriever(
            chunks=chunks,
            embedder=embedder,
            embedding_model_name=settings.embedding_model,
            cache_dir=settings.cache_dir,
            semantic_top_k=settings.semantic_top_k,
            keyword_top_k=settings.keyword_top_k,
            rrf_constant=settings.rrf_constant,
            final_top_k=settings.final_top_k,
        )
        primary_llm = llm_client or build_llm_client(settings, for_judge=False)
        resolved_judge = judge_client
        if resolved_judge is None and settings.judge_enabled:
            resolved_judge = build_llm_client(settings, for_judge=True)

        generator = AnswerGenerator(llm_client=primary_llm, settings=settings)
        evaluator = AnswerEvaluator(judge_client=resolved_judge, judge_enabled=settings.judge_enabled)
        return cls(
            settings=settings,
            articles=articles,
            chunks=chunks,
            retriever=retriever,
            generator=generator,
            evaluator=evaluator,
        )

    def answer_question(
        self, question_item: QuestionItem
    ) -> Tuple[QuestionExecutionRecord, List[RetrievedChunk]]:
        """Retrieve evidence, generate grounded answer, verify guardrails, and evaluate."""
        retrieved = self.retriever.retrieve(question_item.question, top_k=self.settings.final_top_k)
        record = self.generator.generate(question_item, retrieved)
        record = self.evaluator.evaluate_single(record, retrieved)
        return record, retrieved

    def run_batch(
        self,
        questions: List[QuestionItem],
    ) -> Tuple[List[QuestionExecutionRecord], SummaryReport]:
        """Process all customer questions with configurable concurrency and export artifacts."""
        batch_start = time.perf_counter()
        results_by_index: Dict[int, QuestionExecutionRecord] = {}

        concurrency = max(1, self.settings.batch_concurrency)
        if concurrency == 1 or len(questions) <= 1:
            for idx, q_item in enumerate(questions):
                record, _ = self.answer_question(q_item)
                results_by_index[idx] = record
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                future_map = {
                    pool.submit(self.answer_question, q_item): idx
                    for idx, q_item in enumerate(questions)
                }
                for future in as_completed(future_map):
                    idx = future_map[future]
                    q_item = questions[idx]
                    try:
                        record, _ = future.result()
                        results_by_index[idx] = record
                    except Exception as exc:
                        logger.error("Unhandled failure for %s: %s", q_item.question_id, exc)
                        from src.schemas import BotResponse, EvaluationDetails

                        results_by_index[idx] = QuestionExecutionRecord(
                            response=BotResponse(
                                question_id=q_item.question_id,
                                question=q_item.question,
                                status="error",
                                answer="A technical error occurred while processing this question.",
                                citations=[],
                                evaluation=EvaluationDetails(evidence_sufficient=False, citation_valid=True),
                                requires_human_review=True,
                                reason=str(exc),
                                response_time_seconds=0.0,
                            )
                        )

        ordered_records = [results_by_index[i] for i in range(len(questions))]
        total_elapsed = time.perf_counter() - batch_start

        summary = build_summary_report(
            records=ordered_records,
            total_articles=len(self.articles),
            total_chunks=len(self.chunks),
            total_execution_time_seconds=total_elapsed,
            questions=questions,
        )
        export_outputs(ordered_records, summary, self.settings)
        return ordered_records, summary


def export_outputs(
    records: List[QuestionExecutionRecord],
    summary: SummaryReport,
    settings: Settings,
) -> None:
    """Write answers.json, answers.csv, evaluation_report.json, summary.json, and submission answers.csv."""
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. outputs/answers.json (structured BotResponse objects)
    answers_json_path = settings.outputs_dir / "answers.json"
    answers_payload = [r.response.model_dump() for r in records]
    answers_json_path.write_text(json.dumps(answers_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. outputs/answers.csv (detailed tabular export)
    detailed_rows = []
    for r in records:
        resp = r.response
        article_ids = ";".join(c.article_id for c in resp.citations)
        detailed_rows.append(
            {
                "id": resp.question_id,
                "question": resp.question,
                "status": resp.status,
                "answer": resp.answer,
                "article_ids": article_ids,
                "citation_titles": ";".join(c.title for c in resp.citations),
                "evidence_sufficient": resp.evaluation.evidence_sufficient,
                "citation_valid": resp.evaluation.citation_valid,
                "faithfulness_score": resp.evaluation.faithfulness_score,
                "promise_violation": resp.evaluation.promise_violation,
                "freshness_violation": resp.evaluation.freshness_violation,
                "conflict_detected": resp.evaluation.conflict_detected,
                "requires_human_review": resp.requires_human_review,
                "reason": resp.reason or "",
                "response_time_seconds": resp.response_time_seconds,
            }
        )
    pd.DataFrame(detailed_rows).to_csv(settings.outputs_dir / "answers.csv", index=False)

    # 3. Root submission answers.csv (`id,answer,article_ids`) matching DATA specification
    settings.submission_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.submission_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer", "article_ids"])
        for r in records:
            resp = r.response
            article_ids = ";".join(c.article_id for c in resp.citations)
            writer.writerow([resp.question_id, resp.answer, article_ids])

    # 4. outputs/evaluation_report.json
    eval_report_path = settings.outputs_dir / "evaluation_report.json"
    eval_payload = {
        "summary": summary.model_dump(),
        "per_question": [r.model_dump() for r in records],
    }
    eval_report_path.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. outputs/summary.json
    summary_path = settings.outputs_dir / "summary.json"
    summary_path.write_text(json.dumps(summary.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Exported outputs to %s and %s", settings.outputs_dir, settings.submission_csv_path)


def print_terminal_summary(summary: SummaryReport) -> None:
    """Display a readable summary report in the terminal."""
    print("\n" + "=" * 68)
    print("HEARTH FIBRE HELP CENTRE ANSWER BOT — BATCH SUMMARY REPORT")
    print("=" * 68)
    print(f"Total articles loaded:               {summary.total_articles_loaded}")
    print(f"Total chunks generated:              {summary.total_chunks_generated}")
    print(f"Total questions processed:           {summary.total_questions_processed}")
    print("-" * 68)
    print(f"Fully answered questions:            {summary.fully_answered_questions}")
    print(f"Partially answered questions:        {summary.partially_answered_questions}")
    print(f"Unanswered questions:                {summary.unanswered_questions}")
    print(f"Unresolved conflicts:                {summary.unresolved_conflicts}")
    print(f"Technical errors:                    {summary.technical_errors}")
    print(f"Total not fully answered:            {summary.total_questions_not_fully_answered}")
    print("-" * 68)
    print(f"Answer coverage:                     {summary.answer_coverage_percentage:.2f}%")
    print(f"Citation validity rate:              {summary.citation_validity_rate_percentage:.2f}%")
    print(
        "Evaluated faithfulness score:        "
        + (f"{summary.evaluated_faithfulness_score:.4f}" if summary.evaluated_faithfulness_score is not None else "N/A")
    )
    print(f"Unsupported claims detected:         {summary.unsupported_claims_detected}")
    print(f"Unauthorized promises detected:      {summary.unauthorized_promises_detected}")
    print(f"Outdated policy violations detected: {summary.outdated_policy_violations_detected}")
    print(f"Questions requiring human review:    {summary.questions_requiring_human_review}")
    print("-" * 68)
    print(f"Average latency (s):                 {summary.average_response_time_seconds:.3f}")
    print(f"P95 latency (s):                     {summary.p95_response_time_seconds:.3f}")
    print(f"Total execution time (s):            {summary.total_execution_time_seconds:.3f}")
    print(
        f"Tokens (prompt/completion/total):    "
        f"{summary.token_usage.prompt_tokens}/{summary.token_usage.completion_tokens}/{summary.token_usage.total_tokens}"
    )
    if summary.token_usage.estimated_cost_usd is not None:
        print(f"Estimated API cost (USD):            ${summary.token_usage.estimated_cost_usd:.6f}")
    print("=" * 68 + "\n")


def main() -> int:
    """CLI entrypoint for running the 60-question Hearth Fibre batch pipeline."""
    settings = Settings.from_env()
    try:
        questions = load_questions(settings.questions_path)
        pipeline = HearthFibrePipeline.build(settings)
    except Exception as exc:
        logger.error("Startup failed: %s", exc)
        print(f"\n[ERROR] Cannot start Hearth Fibre Answer Bot: {exc}", file=sys.stderr)
        return 1

    _, summary = pipeline.run_batch(questions)
    print_terminal_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
