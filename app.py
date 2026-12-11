"""Optional Streamlit UI for interactive Q&A, citation inspection, and evaluation dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import Settings
from src.ingestion import load_articles
from src.preprocessing import annotate_outdated_articles, chunk_articles
from src.retrieval import HybridRetriever
from src.generator import AnswerGenerator, build_llm_client
from src.evaluation import AnswerEvaluator
from src.schemas import QuestionItem
from main import HearthFibrePipeline


st.set_page_config(page_title="Hearth Fibre Help Centre Bot", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Loading Hearth Fibre Knowledge Base...")
def get_pipeline(articles_dir_str: str, provider: str, model: str) -> HearthFibrePipeline:
    settings = Settings.from_env()
    return HearthFibrePipeline.build(settings)


def main() -> None:
    settings = Settings.from_env()
    st.title("📡 Hearth Fibre — Trustworthy Help Centre Answer Bot")
    st.caption(
        "Hybrid RAG (all-MiniLM-L6-v2 + TF-IDF + RRF) with citation verification, "
        "freshness checks, and strict anti-promise guardrails."
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    tab_chat, tab_eval, tab_kb = st.tabs(
        ["💬 Ask Support Bot", "📊 Evaluation Dashboard", "📚 Knowledge Base Preview"]
    )

    with tab_chat:
        api_key_ready = bool(settings.active_api_key())
        articles_ready = settings.articles_dir.exists() and (
            settings.articles_dir.is_file() or any(settings.articles_dir.glob("*.md"))
        )
        if not articles_ready:
            st.warning(
                f"No help centre articles found in `{settings.articles_dir}`. "
                "Add the 40 Markdown articles (`A01`–`A40`) to `data/articles/` to enable live Q&A."
            )
        if not api_key_ready:
            st.warning(
                f"No API key configured for `{settings.llm_provider}`. "
                "Set `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env`."
            )

        query = st.text_input(
            "Ask a Hearth Fibre customer question:",
            placeholder="e.g., How much is the 300 Mbps plan? / Can I downgrade mid-prepaid plan?",
        )
        if st.button("Get Grounded Answer", type="primary", disabled=not (articles_ready and api_key_ready and query.strip())):
            pipeline = get_pipeline(str(settings.articles_dir), settings.llm_provider, settings.active_model())
            q_item = QuestionItem(question_id=f"UI_{len(st.session_state.history) + 1:03d}", question=query.strip())
            with st.spinner("Retrieving articles and verifying answer..."):
                record, retrieved = pipeline.answer_question(q_item)
            st.session_state.history.insert(0, (record, retrieved))

        for record, retrieved in st.session_state.history:
            resp = record.response
            badge = {
                "answered": "🟢 ANSWERED",
                "partial": "🟡 PARTIAL",
                "unanswered": "⚪ UNANSWERED",
                "conflict": "🟠 CONFLICT",
                "error": "🔴 ERROR",
            }.get(resp.status, resp.status.upper())

            with st.container(border=True):
                st.markdown(f"**{resp.question}** — `{badge}` ({resp.response_time_seconds}s)")
                st.write(resp.answer)
                if resp.requires_human_review:
                    st.info(f"Flagged for human review: {resp.reason or 'Policy or safety check flagged.'}")

                with st.expander(f"Citations ({len(resp.citations)}) & Retrieved Evidence ({len(retrieved)} chunks)"):
                    if resp.citations:
                        for c in resp.citations:
                            st.markdown(f"- **[{c.article_id}] {c.title}**" + (f" ({c.url})" if c.url else ""))
                            if c.supporting_evidence:
                                st.caption(f"Evidence: \"{c.supporting_evidence}\"")
                    else:
                        st.caption("No citations attached.")
                    st.divider()
                    for item in retrieved:
                        ch = item.chunk
                        outdated_tag = " [OUTDATED]" if ch.is_outdated else ""
                        st.markdown(
                            f"**{ch.article_id}{outdated_tag}** — {ch.title} "
                            f"(RRF: `{item.rrf_score:.4f}`, Cos: `{item.semantic_score:.3f}`, TF-IDF: `{item.keyword_score:.3f}`)"
                        )
                        st.caption(ch.text[:300] + ("..." if len(ch.text) > 300 else ""))

    with tab_eval:
        summary_path = settings.outputs_dir / "summary.json"
        answers_csv_path = settings.outputs_dir / "answers.csv"
        eval_json_path = settings.outputs_dir / "evaluation_report.json"

        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Questions Processed", summary["total_questions_processed"])
            c2.metric("Answer Coverage", f"{summary['answer_coverage_percentage']}%")
            c3.metric("Citation Validity", f"{summary['citation_validity_rate_percentage']}%")
            c4.metric("Human Review Flags", summary["questions_requiring_human_review"])

            st.subheader("Status Breakdown")
            breakdown_df = pd.DataFrame(
                {
                    "Status": ["Answered", "Partial", "Unanswered", "Conflict", "Error"],
                    "Count": [
                        summary["fully_answered_questions"],
                        summary["partially_answered_questions"],
                        summary["unanswered_questions"],
                        summary["unresolved_conflicts"],
                        summary["technical_errors"],
                    ],
                }
            )
            st.bar_chart(breakdown_df.set_index("Status"))

            if eval_json_path.exists():
                st.download_button(
                    "Download Full Evaluation Report (JSON)",
                    data=eval_json_path.read_bytes(),
                    file_name="evaluation_report.json",
                    mime="application/json",
                )
            if answers_csv_path.exists():
                st.subheader("Processed Answers")
                st.dataframe(pd.read_csv(answers_csv_path), use_container_width=True)
        else:
            st.info("No batch evaluation results found yet. Run `python main.py` to generate `outputs/summary.json`.")

    with tab_kb:
        if settings.articles_dir.exists() and (
            settings.articles_dir.is_file() or any(settings.articles_dir.glob("*.md"))
        ):
            articles = annotate_outdated_articles(load_articles(settings.articles_dir))
            st.write(f"Loaded **{len(articles)}** articles.")
            selected_id = st.selectbox("Inspect Article", [f"{a.article_id} — {a.title}" for a in articles])
            aid = selected_id.split(" — ")[0]
            art = next(a for a in articles if a.article_id == aid)
            st.markdown(f"### {art.article_id}: {art.title}")
            st.caption(
                f"Updated: {art.updated_date or 'N/A'} | Effective: {art.effective_date or 'N/A'} | "
                f"Version: {art.version or 'N/A'} | Outdated: {art.is_outdated}"
            )
            st.markdown(art.content)
        else:
            st.info(f"Add Markdown articles to `{settings.articles_dir}` to preview them here.")


if __name__ == "__main__":
    main()
