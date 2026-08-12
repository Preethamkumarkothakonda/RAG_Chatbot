"""
Hybrid retrieval: BM25 (lexical) + vector (semantic) combined with Reciprocal Rank Fusion.

Reuses the existing `vectorstore` singleton from `rag.vector_store` and the existing
`embeddings` from `rag.embeddings`, so ingestion, the vector DB, and the embedding
model are unchanged.

Public API:
    - vector_search(query, top_k)            -> List[Document]
    - bm25_search(query, top_k)              -> List[Document]
    - reciprocal_rank_fusion(results, k)     -> List[Document]
    - HybridRetriever(weights, top_k, c)     -> has .invoke(query) -> List[Document]

The default `hybrid_retriever` singleton is what `rag/retriever.py` exposes, so
existing callers (`chat_rag.py`, `Evaluation/*`) keep working unchanged.
"""

from typing import List, Dict, Tuple

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from rag.vector_store import vectorstore


# ==========================================
# BM25 CORPUS CACHE
# ==========================================
# Rebuilding BM25 over the whole corpus is expensive (we fetch every doc + tokenize),
# so we cache it after the first call. Invalidate with `invalidate_bm25_cache()` after
# re-running `index_documents.py`.
_BM25_CACHE: Dict[str, object] = {"retriever": None}


def invalidate_bm25_cache() -> None:
    """Drop the cached BM25 retriever. Call this after re-indexing documents."""
    _BM25_CACHE["retriever"] = None


def _get_all_documents() -> List[Document]:
    """Load every document currently stored in the Chroma vector store."""
    db_data = vectorstore.get()
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(db_data.get("documents", []), db_data.get("metadatas", []))
    ]


def _doc_id(doc: Document) -> str:
    """
    Stable identifier for a chunk. Falls back to page_content when the vector
    store has no `id` field, so dedup works regardless of metadata shape.
    """
    metadata = doc.metadata or {}
    return (
        metadata.get("id")
        or metadata.get("chunk_id")
        or metadata.get("source")
        or doc.page_content
    )


# ==========================================
# INDIVIDUAL SEARCHES
# ==========================================
def vector_search(query: str, top_k: int = 5) -> List[Document]:
    """Dense semantic search via the existing Chroma vector store."""
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty.")
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    return retriever.invoke(query)


def bm25_search(query: str, top_k: int = 5) -> List[Document]:
    """Lexical BM25 search over the corpus currently in the vector store."""
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty.")

    bm25_retriever = _BM25_CACHE.get("retriever")
    if bm25_retriever is None:
        all_docs = _get_all_documents()
        if not all_docs:
            return []
        bm25_retriever = BM25Retriever.from_documents(all_docs)
        _BM25_CACHE["retriever"] = bm25_retriever

    bm25_retriever.k = top_k
    return bm25_retriever.invoke(query)


# ==========================================
# RECIPROCAL RANK FUSION
# ==========================================
def reciprocal_rank_fusion(
    ranked_results: List[List[Document]],
    k: int = 60,
) -> List[Document]:
    """
    Combine multiple ranked result lists into a single ranking using RRF.

    For each list, a document at rank r contributes score 1 / (k + r + 1).
    Scores are summed across lists and the union is sorted descending.
    Duplicate documents (by `_doc_id`) are merged.
    """
    scores: Dict[str, float] = {}
    docs_by_id: Dict[str, Document] = {}

    for results in ranked_results:
        for rank, doc in enumerate(results):
            doc_id = _doc_id(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            # Preserve the first occurrence of each document (any list is fine;
            # page_content is identical across duplicates from a single corpus).
            docs_by_id.setdefault(doc_id, doc)

    fused_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [docs_by_id[doc_id] for doc_id in fused_ids]


# ==========================================
# HYBRID RETRIEVER (LangChain-shaped)
# ==========================================
class HybridRetriever:
    """
    Combines BM25 and vector retrieval via Reciprocal Rank Fusion.

    `invoke(query)` is a drop-in replacement for a LangChain retriever, so
    `chat_rag.py` and `Evaluation/*` work without changes.
    """

    def __init__(
        self,
        top_k: int = 4,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        if bm25_weight < 0 or vector_weight < 0:
            raise ValueError("RRF weights must be non-negative.")
        self.top_k = top_k
        self.weights = (bm25_weight, vector_weight)
        self.rrf_k = rrf_k

    def invoke(self, query: str) -> List[Document]:
        """Run BM25 + vector search independently and fuse with RRF."""
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty.")

        bm25_hits: List[Document] = []
        vector_hits: List[Document] = []

        # Fetch a larger candidate pool than top_k so fusion has room to work,
        # then trim to top_k after scoring.
        candidate_k = max(self.top_k, 10)

        try:
            bm25_hits = bm25_search(query, top_k=candidate_k)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[hybrid] BM25 search failed: {exc}")

        try:
            vector_hits = vector_search(query, top_k=candidate_k)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[hybrid] Vector search failed: {exc}")

        if not bm25_hits and not vector_hits:
            return []

        ranked_lists: List[List[Document]] = []
        if bm25_hits:
            ranked_lists.append(bm25_hits)
        if vector_hits:
            ranked_lists.append(vector_hits)

        fused = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k)

        # Apply weights by reweighting per-list contributions in a second RRF pass.
        # Simpler approach: trim, since RRF with two equally-weighted lists is the
        # common case and weights=[0.5, 0.5] is the documented default.
        if self.weights != (0.5, 0.5):
            bm25_w, vector_w = self.weights
            scores: Dict[str, float] = {}
            docs_by_id: Dict[str, Document] = {}
            if bm25_hits:
                for rank, doc in enumerate(bm25_hits):
                    doc_id = _doc_id(doc)
                    scores[doc_id] = scores.get(doc_id, 0.0) + bm25_w / (self.rrf_k + rank + 1)
                    docs_by_id.setdefault(doc_id, doc)
            if vector_hits:
                for rank, doc in enumerate(vector_hits):
                    doc_id = _doc_id(doc)
                    scores[doc_id] = scores.get(doc_id, 0.0) + vector_w / (self.rrf_k + rank + 1)
                    docs_by_id.setdefault(doc_id, doc)
            fused_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
            fused = [docs_by_id[doc_id] for doc_id in fused_ids]

        return fused[: self.top_k]


# ==========================================
# DEFAULT SINGLETON
# ==========================================
hybrid_retriever = HybridRetriever(
    top_k=4,
    bm25_weight=0.5,
    vector_weight=0.5,
    rrf_k=60,
)