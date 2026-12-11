"""Dataset ingestion for Hearth Fibre help centre articles and customer questions."""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.schemas import Article, QuestionItem

logger = logging.getLogger(__name__)

_META_LINE_RE = re.compile(
    r"^\*{0,2}(?P<key>article[_\s-]*id|article|id|title|url|link|published|publication[_\s-]*date|"
    r"updated|last[_\s-]*updated|updated[_\s-]*date|effective[_\s-]*date|effective[_\s-]*from|"
    r"version|status|supersedes|superseded[_\s-]*by)\*{0,2}\s*:\s*(?P<val>.+?)\s*$",
    re.IGNORECASE,
)
_ARTICLE_ID_RE = re.compile(r"\b(A\d{2,4})\b", re.IGNORECASE)
_INLINE_PIPE_META_RE = re.compile(
    r"(A\d{2,4})\s*[|\-·•]\s*(?:Last\s+Updated|Updated|Date)?\s*:?\s*(\d{4}-\d{2}-\d{2}|\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{1,2},?\s+\d{4})",
    re.IGNORECASE,
)


def _parse_yaml_frontmatter(raw_text: str) -> Tuple[Dict[str, str], str]:
    """Extract simple key-value YAML frontmatter if present at the top of a Markdown file."""
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw_text

    meta: Dict[str, str] = {}
    end_idx = None
    for idx in range(1, len(lines)):
        line = lines[idx].strip()
        if line == "---":
            end_idx = idx
            break
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower().replace(" ", "_").replace("-", "_")] = v.strip().strip('"').strip("'")

    if end_idx is None:
        return {}, raw_text
    body = "\n".join(lines[end_idx + 1 :]).lstrip()
    return meta, body


def _split_list_field(raw_val: Optional[str]) -> List[str]:
    if not raw_val:
        return []
    matches = _ARTICLE_ID_RE.findall(raw_val)
    if matches:
        return [m.upper() for m in matches]
    return [part.strip() for part in re.split(r"[,;]", raw_val) if part.strip()]


def parse_markdown_article(path: Path) -> Article:
    """Parse a single Markdown help-centre article and preserve its metadata."""
    raw_text = path.read_text(encoding="utf-8")
    fm_meta, body = _parse_yaml_frontmatter(raw_text)

    title = fm_meta.get("title", "").strip()
    article_id = fm_meta.get("article_id") or fm_meta.get("id") or ""
    url = fm_meta.get("url") or fm_meta.get("link")
    publication_date = fm_meta.get("publication_date") or fm_meta.get("published")
    updated_date = (
        fm_meta.get("updated_date")
        or fm_meta.get("last_updated")
        or fm_meta.get("updated")
    )
    effective_date = fm_meta.get("effective_date") or fm_meta.get("effective_from")
    version = fm_meta.get("version")
    status_flag = fm_meta.get("status", "")
    supersedes = _split_list_field(fm_meta.get("supersedes"))
    superseded_by = _split_list_field(fm_meta.get("superseded_by"))

    lines = body.splitlines()
    content_start_idx = 0
    header_scan_limit = min(len(lines), 15)

    for idx in range(header_scan_limit):
        stripped = lines[idx].strip()
        if not stripped:
            content_start_idx = idx + 1
            continue

        if stripped.startswith("#") and not title:
            title = stripped.lstrip("#").strip()
            content_start_idx = idx + 1
            continue

        pipe_match = _INLINE_PIPE_META_RE.search(stripped)
        if pipe_match and not article_id:
            article_id = pipe_match.group(1).upper()
            if not updated_date:
                updated_date = pipe_match.group(2).strip()
            content_start_idx = idx + 1
            continue

        kv_match = _META_LINE_RE.match(stripped)
        if kv_match:
            key = kv_match.group("key").lower().replace(" ", "_").replace("-", "_")
            val = kv_match.group("val").strip()
            if key in {"article_id", "article", "id"} and not article_id:
                id_match = _ARTICLE_ID_RE.search(val)
                article_id = id_match.group(1).upper() if id_match else val
            elif key == "title" and not title:
                title = val
            elif key in {"url", "link"} and not url:
                url = val
            elif key in {"published", "publication_date"} and not publication_date:
                publication_date = val
            elif key in {"updated", "last_updated", "updated_date"} and not updated_date:
                updated_date = val
            elif key in {"effective_date", "effective_from"} and not effective_date:
                effective_date = val
            elif key == "version" and not version:
                version = val
            elif key == "status" and not status_flag:
                status_flag = val
            elif key == "supersedes":
                supersedes.extend(_split_list_field(val))
            elif key == "superseded_by":
                superseded_by.extend(_split_list_field(val))
            content_start_idx = idx + 1
            continue

        # Fallback: first non-empty non-heading line could be plain-text title if title still empty
        if not title and idx == 0:
            title = stripped
            content_start_idx = idx + 1
            continue

        # Once we reach regular body prose after header metadata, stop consuming header lines
        if title and (article_id or idx >= 4):
            break

    if not article_id:
        stem_match = _ARTICLE_ID_RE.search(path.stem)
        if stem_match:
            article_id = stem_match.group(1).upper()
        else:
            head_match = _ARTICLE_ID_RE.search("\n".join(lines[:10]))
            article_id = head_match.group(1).upper() if head_match else path.stem

    if not title:
        title = path.stem.replace("_", " ").replace("-", " ").strip()

    body_text = "\n".join(lines[content_start_idx:]).strip() or body.strip()

    is_outdated = False
    outdated_reason: Optional[str] = None
    if status_flag and any(tok in status_flag.lower() for tok in ("deprecated", "superseded", "outdated", "archived", "retired")):
        is_outdated = True
        outdated_reason = f"Article header status marked as '{status_flag}'."
    elif superseded_by:
        is_outdated = True
        outdated_reason = f"Explicitly superseded by {', '.join(sorted(set(superseded_by)))}."

    return Article(
        article_id=article_id.upper(),
        title=title,
        content=body_text,
        raw_content=raw_text,
        url=url or None,
        publication_date=publication_date or None,
        updated_date=updated_date or None,
        effective_date=effective_date or None,
        version=version or None,
        supersedes=sorted(set(supersedes)),
        superseded_by=sorted(set(superseded_by)),
        is_outdated=is_outdated,
        outdated_reason=outdated_reason,
        source_path=str(path),
    )


def _article_from_dict(item: Dict[str, Any], index: int) -> Article:
    """Convert a JSON/dict article record into a normalized Article model."""
    article_id = str(item.get("article_id") or item.get("id") or f"A{index + 1:02d}").upper()
    title = str(item.get("title") or article_id).strip()
    content = str(item.get("content") or item.get("body") or item.get("text") or "").strip()
    supersedes = item.get("supersedes") or []
    if isinstance(supersedes, str):
        supersedes = _split_list_field(supersedes)
    superseded_by = item.get("superseded_by") or []
    if isinstance(superseded_by, str):
        superseded_by = _split_list_field(superseded_by)

    status_flag = str(item.get("status") or "")
    is_outdated = bool(item.get("is_outdated", False))
    outdated_reason = item.get("outdated_reason")
    if status_flag and any(tok in status_flag.lower() for tok in ("deprecated", "superseded", "outdated", "archived")):
        is_outdated = True
        outdated_reason = outdated_reason or f"Status marked as '{status_flag}'."

    return Article(
        article_id=article_id,
        title=title,
        content=content,
        raw_content=content,
        url=item.get("url"),
        publication_date=item.get("publication_date") or item.get("published_date"),
        updated_date=item.get("updated_date") or item.get("last_updated"),
        effective_date=item.get("effective_date"),
        version=str(item.get("version")) if item.get("version") is not None else None,
        supersedes=[str(x).upper() for x in supersedes],
        superseded_by=[str(x).upper() for x in superseded_by],
        is_outdated=is_outdated,
        outdated_reason=outdated_reason,
        source_path=item.get("source_path"),
    )


def load_articles(articles_source: Path) -> List[Article]:
    """Load help-centre articles from a directory of Markdown files or a JSON file."""
    if not articles_source.exists():
        raise FileNotFoundError(
            f"Articles source not found at '{articles_source}'. "
            "Place the 40 Markdown articles (A01-A40) in data/articles/ or set ARTICLES_DIR."
        )

    articles: List[Article] = []
    if articles_source.is_file() and articles_source.suffix.lower() == ".json":
        data = json.loads(articles_source.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "articles" in data:
            data = data["articles"]
        if not isinstance(data, list):
            raise ValueError(f"Unsupported JSON structure in {articles_source}")
        for idx, item in enumerate(data):
            articles.append(_article_from_dict(item, idx))
    elif articles_source.is_dir():
        md_files = sorted(
            [p for p in articles_source.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt"}]
        )
        if not md_files:
            json_fallback = articles_source / "articles.json"
            if json_fallback.exists():
                return load_articles(json_fallback)
            raise FileNotFoundError(
                f"No Markdown article files found in '{articles_source}'. "
                "Add the 40 Hearth Fibre help centre .md files to this directory."
            )
        for path in md_files:
            articles.append(parse_markdown_article(path))
    else:
        raise ValueError(f"Unsupported articles source: {articles_source}")

    articles.sort(key=lambda a: a.article_id)
    logger.info("Loaded %d articles from %s", len(articles), articles_source)
    return articles


def load_questions(questions_path: Path) -> List[QuestionItem]:
    """Load customer questions from CSV or JSON."""
    if not questions_path.exists():
        raise FileNotFoundError(f"Questions file not found at '{questions_path}'.")

    items: List[QuestionItem] = []
    if questions_path.suffix.lower() == ".json":
        raw = json.loads(questions_path.read_text(encoding="utf-8"))
        for idx, row in enumerate(raw):
            items.append(
                QuestionItem(
                    question_id=str(row.get("question_id") or row.get("id") or f"Q{idx + 1:02d}"),
                    question=str(row["question"]).strip(),
                    expected_answer=row.get("expected_answer"),
                    expected_status=row.get("expected_status"),
                )
            )
        return items

    with questions_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Questions CSV '{questions_path}' has no header row.")
        for idx, row in enumerate(reader):
            qid = (row.get("question_id") or row.get("id") or f"Q{idx + 1:02d}").strip()
            qtext = (row.get("question") or "").strip()
            if not qtext:
                continue
            items.append(
                QuestionItem(
                    question_id=qid,
                    question=qtext,
                    expected_answer=(row.get("expected_answer") or "").strip() or None,
                    expected_status=(row.get("expected_status") or "").strip() or None,
                )
            )

    logger.info("Loaded %d questions from %s", len(items), questions_path)
    return items
