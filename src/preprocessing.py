"""Preprocessing, outdated policy detection, and overlapping chunking."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src.schemas import Article, ArticleChunk

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_OUTDATED_PHRASES_RE = re.compile(
    r"(?:\bthis\s+(?:article|policy|page|plan|offer)\s+(?:is\s+)?(?:outdated|deprecated|superseded|archived|no\s+longer\s+(?:valid|applicable|active|offered))\b"
    r"|\bsuperseded\s+by\s+(?:article\s+)?(A\d{2,4})\b"
    r"|\breplaced\s+by\s+(?:article\s+)?(A\d{2,4})\b"
    r"|\barchived\s+policy\b"
    r"|\blegacy\s+policy\b"
    r"|\bdiscontinued\s+(?:effective|from|on)\b)",
    re.IGNORECASE,
)
_SUPERSESSION_LINK_RE = re.compile(
    r"(?:supersedes|replaces|updates)\s+(?:article\s+)?(A\d{2,4})",
    re.IGNORECASE,
)
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
)


def parse_date_safe(date_str: Optional[str]) -> Optional[datetime]:
    """Attempt to parse common date strings without inventing missing dates."""
    if not date_str:
        return None
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", date_str.strip(), flags=re.IGNORECASE)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def clean_article_text(text: str) -> str:
    """Clean formatting noise while preserving policy numbers, dates, tables, and conditions."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _TRAILING_SPACE_RE.sub("\n", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def annotate_outdated_articles(articles: List[Article]) -> List[Article]:
    """Identify outdated or superseded policies from explicit metadata and content markers."""
    by_id: Dict[str, Article] = {a.article_id.upper(): a for a in articles}

    # First pass: inspect content for explicit outdated/supersession statements.
    for article in articles:
        article.content = clean_article_text(article.content)
        text_for_scan = f"{article.title}\n{article.content}"

        for match in _SUPERSESSION_LINK_RE.finditer(text_for_scan):
            target_id = match.group(1).upper()
            if target_id != article.article_id and target_id not in article.supersedes:
                article.supersedes.append(target_id)

        outdated_match = _OUTDATED_PHRASES_RE.search(text_for_scan)
        if outdated_match and not article.is_outdated:
            article.is_outdated = True
            target = outdated_match.group(1) or outdated_match.group(2)
            if target:
                target = target.upper()
                if target not in article.superseded_by:
                    article.superseded_by.append(target)
                article.outdated_reason = f"Content states policy is superseded/replaced by {target}."
            else:
                article.outdated_reason = f"Content contains outdated policy indicator: '{outdated_match.group(0)}'."

    # Second pass: propagate explicit supersedes -> superseded_by links.
    for article in articles:
        for older_id in article.supersedes:
            older = by_id.get(older_id.upper())
            if older:
                if article.article_id not in older.superseded_by:
                    older.superseded_by.append(article.article_id)
                older.is_outdated = True
                older.outdated_reason = older.outdated_reason or (
                    f"Superseded by {article.article_id} ({article.title})."
                )

    outdated_count = sum(1 for a in articles if a.is_outdated)
    logger.info("Annotated %d potentially outdated/superseded articles out of %d", outdated_count, len(articles))
    return articles


def estimate_tokens(text: str) -> int:
    """Lightweight deterministic token approximation (~1 word ≈ 1.3 tokens)."""
    words = text.split()
    return max(1, int(round(len(words) * 1.3))) if words else 0


def _split_into_segments(text: str, max_words: int) -> List[str]:
    """Split text along markdown headings, paragraphs, or sentences to respect max_words."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    segments: List[str] = []

    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            segments.append(para)
            continue

        # Split oversized paragraphs by sentence boundaries first, then word slices.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", para) if s.strip()]
        current: List[str] = []
        current_words = 0
        for sent in sentences:
            sent_words = len(sent.split())
            if sent_words > max_words:
                if current:
                    segments.append(" ".join(current))
                    current = []
                    current_words = 0
                raw_words = sent.split()
                for i in range(0, len(raw_words), max_words):
                    segments.append(" ".join(raw_words[i : i + max_words]))
            elif current_words + sent_words > max_words and current:
                segments.append(" ".join(current))
                current = [sent]
                current_words = sent_words
            else:
                current.append(sent)
                current_words += sent_words
        if current:
            segments.append(" ".join(current))

    return segments


def chunk_articles(
    articles: List[Article],
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 50,
) -> List[ArticleChunk]:
    """Split articles into overlapping, metadata-rich chunks."""
    # Convert token targets to word budgets using inverse of ~1.3 tokens/word.
    max_words = max(50, int(chunk_size_tokens / 1.3))
    overlap_words = max(0, min(max_words // 2, int(chunk_overlap_tokens / 1.3)))

    chunks: List[ArticleChunk] = []
    for article in articles:
        segments = _split_into_segments(article.content, max_words=max_words)
        if not segments:
            segments = [article.title]

        grouped_texts: List[str] = []
        current_segs: List[str] = []
        current_word_count = 0

        for seg in segments:
            seg_words = len(seg.split())
            if current_segs and current_word_count + seg_words > max_words:
                grouped_texts.append("\n\n".join(current_segs))
                # Carry trailing overlap words into the next chunk.
                if overlap_words > 0:
                    tail_words = " ".join(current_segs).split()[-overlap_words:]
                    overlap_prefix = " ".join(tail_words)
                    current_segs = [overlap_prefix, seg] if overlap_prefix else [seg]
                    current_word_count = len(tail_words) + seg_words
                else:
                    current_segs = [seg]
                    current_word_count = seg_words
            else:
                current_segs.append(seg)
                current_word_count += seg_words

        if current_segs:
            grouped_texts.append("\n\n".join(current_segs))

        for idx, chunk_text in enumerate(grouped_texts):
            chunks.append(
                ArticleChunk(
                    chunk_id=f"{article.article_id}_C{idx + 1:02d}",
                    article_id=article.article_id,
                    title=article.title,
                    text=chunk_text,
                    chunk_index=idx,
                    token_count=estimate_tokens(chunk_text),
                    url=article.url,
                    publication_date=article.publication_date,
                    updated_date=article.updated_date,
                    effective_date=article.effective_date,
                    version=article.version,
                    is_outdated=article.is_outdated,
                    outdated_reason=article.outdated_reason,
                    supersedes=list(article.supersedes),
                    superseded_by=list(article.superseded_by),
                )
            )

    logger.info("Generated %d chunks from %d articles", len(chunks), len(articles))
    return chunks
