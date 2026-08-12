from rag.hybrid_search import hybrid_retriever

# Drop-in retriever for chat_rag.py and Evaluation/*. Combines BM25 (lexical)
# + vector (semantic) search via Reciprocal Rank Fusion. See rag/hybrid_search.py
# for the underlying functions and tuning knobs.
retriever = hybrid_retriever