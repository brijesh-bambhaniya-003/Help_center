"""Hybrid RAG retrieval engine: Sentence Transformers + TF-IDF + Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schemas import ArticleChunk, RetrievedChunk

logger = logging.getLogger(__name__)


class EmbeddingBackend(Protocol):
    """Protocol for embedding models to support both SentenceTransformer and test fakes."""

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (N, D)."""
        ...


class SentenceTransformerBackend:
    """Wrapper around SentenceTransformers (`all-MiniLM-L6-v2`) with local-cache fallback."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        emb = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)


class HybridRetriever:
    """In-memory hybrid retriever combining cosine similarity and TF-IDF via RRF."""

    def __init__(
        self,
        chunks: List[ArticleChunk],
        embedder: Optional[EmbeddingBackend] = None,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        cache_dir: Optional[Path] = None,
        semantic_top_k: int = 10,
        keyword_top_k: int = 10,
        rrf_constant: int = 60,
        final_top_k: int = 6,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder or SentenceTransformerBackend(embedding_model_name)
        self.embedding_model_name = embedding_model_name
        self.cache_dir = cache_dir
        self.semantic_top_k = semantic_top_k
        self.keyword_top_k = keyword_top_k
        self.rrf_constant = rrf_constant
        self.final_top_k = final_top_k

        self._corpus_texts = [self._format_index_text(c) for c in chunks]
        self.embeddings = self._load_or_build_embeddings()
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.tfidf_matrix = (
            self.vectorizer.fit_transform(self._corpus_texts)
            if self._corpus_texts
            else None
        )

    @staticmethod
    def _format_index_text(chunk: ArticleChunk) -> str:
        return f"{chunk.article_id} {chunk.title}\n{chunk.text}"

    def _corpus_fingerprint(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(self.embedding_model_name.encode("utf-8"))
        for chunk in self.chunks:
            hasher.update(chunk.chunk_id.encode("utf-8"))
            hasher.update(chunk.title.encode("utf-8"))
            hasher.update(chunk.text.encode("utf-8"))
        return hasher.hexdigest()

    def _load_or_build_embeddings(self) -> np.ndarray:
        if not self.chunks:
            return np.zeros((0, 384), dtype=np.float32)

        fingerprint = self._corpus_fingerprint()
        npy_path = self.cache_dir / "embeddings.npy" if self.cache_dir else None
        meta_path = self.cache_dir / "embeddings_meta.json" if self.cache_dir else None

        if npy_path and meta_path and npy_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("fingerprint") == fingerprint and meta.get("count") == len(self.chunks):
                    cached = np.load(npy_path)
                    if cached.shape[0] == len(self.chunks):
                        logger.info("Loaded cached embeddings from %s", npy_path)
                        return np.asarray(cached, dtype=np.float32)
            except Exception as exc:
                logger.warning("Failed to load cached embeddings, recomputing: %s", exc)

        embeddings = self.embedder.encode(self._corpus_texts)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        embeddings = (embeddings / norms).astype(np.float32)

        if self.cache_dir and npy_path and meta_path:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(npy_path, embeddings)
            meta_path.write_text(
                json.dumps(
                    {
                        "fingerprint": fingerprint,
                        "model": self.embedding_model_name,
                        "count": len(self.chunks),
                        "dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.info("Cached %d embeddings to %s", len(self.chunks), npy_path)

        return embeddings

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Run hybrid retrieval (cosine + TF-IDF) fused via Reciprocal Rank Fusion."""
        if not self.chunks or not query.strip():
            return []

        k_final = top_k or self.final_top_k
        q_emb = self.embedder.encode([query])
        q_norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_norm = np.where(q_norm == 0, 1.0, q_norm)
        q_emb = (q_emb / q_norm).astype(np.float32)

        # Cosine similarity on normalized vectors = dot product.
        sem_scores = np.dot(self.embeddings, q_emb[0])
        sem_order = np.argsort(-sem_scores)[: self.semantic_top_k]

        if self.tfidf_matrix is not None:
            q_vec = self.vectorizer.transform([query])
            kw_scores = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        else:
            kw_scores = np.zeros(len(self.chunks), dtype=np.float32)
        kw_order = np.argsort(-kw_scores)[: self.keyword_top_k]

        sem_ranks: Dict[int, int] = {int(idx): rank + 1 for rank, idx in enumerate(sem_order)}
        kw_ranks: Dict[int, int] = {
            int(idx): rank + 1
            for rank, idx in enumerate(kw_order)
            if kw_scores[int(idx)] > 0.0
        }

        candidate_indices = set(sem_ranks.keys()) | set(kw_ranks.keys())
        scored: List[RetrievedChunk] = []

        for idx in candidate_indices:
            rrf = 0.0
            s_rank = sem_ranks.get(idx)
            k_rank = kw_ranks.get(idx)
            if s_rank is not None:
                rrf += 1.0 / (self.rrf_constant + s_rank)
            if k_rank is not None:
                rrf += 1.0 / (self.rrf_constant + k_rank)

            scored.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    semantic_score=float(sem_scores[idx]),
                    keyword_score=float(kw_scores[idx]),
                    rrf_score=float(rrf),
                    semantic_rank=s_rank,
                    keyword_rank=k_rank,
                )
            )

        # Sort by RRF descending, preferring current (non-outdated) chunks on near-ties.
        scored.sort(
            key=lambda item: (
                round(item.rrf_score, 6),
                0 if item.chunk.is_outdated else 1,
                item.semantic_score,
            ),
            reverse=True,
        )

        # Deduplicate exact/near-identical chunk texts while keeping multi-article coverage.
        selected: List[RetrievedChunk] = []
        seen_texts = set()
        for item in scored:
            norm_text = " ".join(item.chunk.text.lower().split())
            if norm_text in seen_texts:
                continue
            seen_texts.add(norm_text)
            selected.append(item)
            if len(selected) >= k_final:
                break

        return selected
