"""Configuration management for the Hearth Fibre Help Centre Answer Bot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(raw: Optional[str], default_rel: str) -> Path:
    """Resolve a path relative to PROJECT_ROOT unless already absolute."""
    value = raw or default_rel
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


@dataclass
class Settings:
    """Runtime settings loaded from environment variables and defaults."""

    # LLM provider
    llm_provider: str = "gemini"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Judge settings
    judge_enabled: bool = True
    judge_provider: Optional[str] = None
    judge_model: Optional[str] = None

    # Retrieval & chunking
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 50
    semantic_top_k: int = 10
    keyword_top_k: int = 10
    rrf_constant: int = 60
    final_top_k: int = 6
    min_rrf_score: float = 0.015
    min_semantic_score: float = 0.22
    min_keyword_score: float = 0.05

    # Generation & reliability
    llm_temperature: float = 0.0
    max_output_tokens: int = 500
    max_regeneration_attempts: int = 1
    request_timeout_seconds: float = 30.0
    max_api_retries: int = 2
    batch_concurrency: int = 4

    # Paths
    articles_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "articles")
    questions_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "questions.csv")
    cache_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "cache")
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    submission_csv_path: Path = field(default_factory=lambda: PROJECT_ROOT / "answers.csv")

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "Settings":
        """Load settings from `.env` and environment variables."""
        load_dotenv(dotenv_path=env_path or (PROJECT_ROOT / ".env"), override=False)

        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        judge_provider = os.getenv("JUDGE_PROVIDER", "").strip().lower() or None
        judge_model = os.getenv("JUDGE_MODEL", "").strip() or None

        articles_dir = _resolve_path(os.getenv("ARTICLES_DIR"), "data/articles")
        # Fallback to root `articles/` if `data/articles` has no files and `articles/` exists.
        if not os.getenv("ARTICLES_DIR"):
            root_articles = PROJECT_ROOT / "articles"
            data_articles_json = PROJECT_ROOT / "data" / "articles.json"
            if (not articles_dir.exists() or not any(articles_dir.glob("*.md"))) and root_articles.exists():
                articles_dir = root_articles
            elif (not articles_dir.exists() or not any(articles_dir.glob("*.md"))) and data_articles_json.exists():
                articles_dir = data_articles_json

        questions_path = _resolve_path(os.getenv("QUESTIONS_PATH"), "data/questions.csv")
        if not os.getenv("QUESTIONS_PATH") and not questions_path.exists():
            root_q = PROJECT_ROOT / "questions.csv"
            if root_q.exists():
                questions_path = root_q

        return cls(
            llm_provider=provider,
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            judge_enabled=_env_bool("JUDGE_ENABLED", True),
            judge_provider=judge_provider,
            judge_model=judge_model,
            embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
            embedding_dim=_env_int("EMBEDDING_DIM", 384),
            chunk_size_tokens=_env_int("CHUNK_SIZE_TOKENS", 400),
            chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 50),
            semantic_top_k=_env_int("SEMANTIC_TOP_K", 10),
            keyword_top_k=_env_int("KEYWORD_TOP_K", 10),
            rrf_constant=_env_int("RRF_CONSTANT", 60),
            final_top_k=_env_int("FINAL_TOP_K", 6),
            min_rrf_score=_env_float("MIN_RRF_SCORE", 0.015),
            min_semantic_score=_env_float("MIN_SEMANTIC_SCORE", 0.22),
            min_keyword_score=_env_float("MIN_KEYWORD_SCORE", 0.05),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
            max_output_tokens=_env_int("MAX_OUTPUT_TOKENS", 500),
            max_regeneration_attempts=_env_int("MAX_REGENERATION_ATTEMPTS", 1),
            request_timeout_seconds=_env_float("REQUEST_TIMEOUT_SECONDS", 30.0),
            max_api_retries=_env_int("MAX_API_RETRIES", 2),
            batch_concurrency=_env_int("BATCH_CONCURRENCY", 4),
            articles_dir=articles_dir,
            questions_path=questions_path,
            cache_dir=_resolve_path(os.getenv("CACHE_DIR"), "cache"),
            outputs_dir=_resolve_path(os.getenv("OUTPUTS_DIR"), "outputs"),
            submission_csv_path=_resolve_path(os.getenv("SUBMISSION_CSV_PATH"), "answers.csv"),
        )

    def active_api_key(self, provider: Optional[str] = None) -> str:
        """Return the API key for the requested or configured provider."""
        target = (provider or self.llm_provider).lower()
        if target == "openai":
            return self.openai_api_key
        if target == "gemini":
            return self.gemini_api_key
        return ""

    def active_model(self, provider: Optional[str] = None) -> str:
        """Return the model name for the requested or configured provider."""
        target = (provider or self.llm_provider).lower()
        if target == "openai":
            return self.openai_model
        if target == "gemini":
            return self.gemini_model
        return ""
