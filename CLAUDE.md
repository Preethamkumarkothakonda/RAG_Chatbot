# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**AI Customer Support Copilot** — An Agentic Retrieval-Augmented Generation (RAG) system for IRCTC (Indian Railway Catering and Tourism Corporation) customer support. Documents are grounded in three PDFs under `data/`:
- `IRCTC_Train_Salient_Features.pdf`
- `Terms_and_conditions.pdf`
- `refundrules.pdf`

The system uses semantic search (ChromaDB), BM25 lexical search, Reciprocal Rank Fusion (RRF) hybrid retrieval, Gemini 2.5 Flash for generation, and LangSmith for evaluation/tracing. LangGraph state-machine orchestration is on the roadmap but not yet wired in.

## Environment Setup

Python venv (Windows): `python -m venv venv && venv\Scripts\activate` (Linux/Mac: `source venv/bin/activate`).

There is **no `requirements.txt`, `pyproject.toml`, or `setup.py`** checked in. To derive dependencies, inspect imports across the codebase — the packages in use are:
- `langchain`, `langchain-core`, `langchain-community`, `langchain-chroma`, `langchain-google-genai`, `langchain-text-splitters`, `langsmith`
- `chromadb` (transitive via `langchain-chroma`)
- `pypdf`
- `google-genai` (raw SDK used in `app.py`, `inspect_models.py`, `list_models*.py`)
- `python-dotenv`

`.env` must contain: `GEMINI_API_KEY`, `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true`, `LANGCHAIN_PROJECT` (e.g. `RAG`). The `.env` is not git-ignored content-wise but the file is the only place secrets live; do not commit additional secrets.

## Common Commands

- **Index documents into ChromaDB** (reads every PDF in `data/`, chunks at 500/100 overlap, embeds, stores):
  ```
  python index_documents.py
  ```
- **Run the interactive RAG chat CLI** (loop: prompt → retrieve → answer):
  ```
  python chat_rag.py
  ```
- **Smoke-test the Gemini API directly** (no retrieval):
  ```
  python app.py
  ```
- **Probe available Gemini models** (handy when picking model IDs for `embeddings.py` / `chain.py`):
  ```
  python list_models.py
  python list_models_v2.py
  python inspect_models.py
  ```
- **Sanity-check embeddings work end-to-end**:
  ```
  python -m rag.test_embed
  ```
- **LangSmith evaluation runs** (read dataset, run predictions, log to project `RAG`):
  ```
  python Evaluation/create_dataset.py              # one-time: creates "RAG Evaluation Dataset" + "RAG Edge Case Dataset"
  python Evaluation/evaluate_rag.py                # 5-question general dataset, word-overlap evaluator
  python Evaluation/evaluate_edge_cases.py         # 10 edge cases with keyword-match evaluator
  python Evaluation/evaluate_hybrid_vs_vector.py   # 10 lexical-heavy questions; runs HYBRID vs VECTOR-ONLY in parallel, scored by source-PDF Recall@k
  ```

  The hybrid-vs-vector eval is the script that proves the new `HybridRetriever` is doing real work: it creates dataset `RAG Hybrid Eval` on first run, then submits two experiments (`Hybrid-Retrieval`, `Vector-Only`) to LangSmith. The evaluator checks whether each gold-source PDF appears in the retrieved chunks' metadata. Compare the two mean scores in the LangSmith dashboard to see if RRF actually changes retrieval on lexical-heavy queries.

There is no test runner, linter, or formatter configured in-repo — no `pytest`, `ruff`, `black`, `flake8`, `Makefile`, or CI. Treat `rag/test_embed.py` as a manual smoke test rather than part of a suite.

## Architecture

The data path is `PDF → load → chunk → embed → store → retrieve → chain → answer`. The control path for the chat CLI is `chat_rag.py → rag.retriever.retriever → rag.chain.chain`. Retrieval is **hybrid** (BM25 + vector) fused with Reciprocal Rank Fusion.

### Module map (`rag/`)

- **`pdf_loader.py`** — `load_pdf(path)` returns concatenated text from a single PDF via `pypdf.PdfReader`. Not used by the indexer (it loads `load_all_pdfs` instead).
- **`load_all_pdfs.py`** — `load_all_pdfs(folder)` walks `data/`, returns `[{"source": filename, "text": "..."}]`. Skips non-`.pdf` files. This is the canonical loader used by `index_documents.py`.
- **`chunker.py`** — `create_chunks(text)` uses `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)`. Returns a list of strings (not LangChain `Document`s), which means the `source` filename has to be re-attached as metadata by the caller.
- **`embeddings.py`** — Singleton `GoogleGenerativeAIEmbeddings` using `models/gemini-embedding-001`, 768-dim, cosine similarity. **Note:** `rag/test_embed.py` instantiates a *separate* embeddings object using `models/gemini-embedding-2` — don't let that drift into production code.
- **`vector_store.py`** — `Chroma` at `./chroma_db` (default collection). `store_chunks(chunks, source)` adds text with `{"source": filename}` metadata. The `vectorstore` object is a module-level singleton — importing this module opens the persistent DB.
- **`retriever.py`** — Thin shim that exposes `hybrid_retriever` under the name `retriever`, so `from rag.retriever import retriever` keeps working in `chat_rag.py` and `Evaluation/*`. The actual logic lives in `hybrid_search.py`.
- **`hybrid_search.py`** — Hybrid retrieval (BM25 + vector) fused with Reciprocal Rank Fusion. Public API: `vector_search(query, top_k)`, `bm25_search(query, top_k)`, `reciprocal_rank_fusion(ranked_lists, k=60)`, and a `HybridRetriever` class with an `invoke(query) -> List[Document]` signature compatible with LangChain retrievers. Reuses the existing `vectorstore` from `rag.vector_store` and caches the BM25 index across calls (call `invalidate_bm25_cache()` after re-running `index_documents.py`). The module-level `hybrid_retriever` singleton has `top_k=4`, equal weights `(0.5, 0.5)`, `rrf_k=60` — all configurable via `HybridRetriever(...)` kwargs.
- **`prompts.py`** — `RAG_PROMPT` (a `ChatPromptTemplate`). The prompt is the hallucination guardrail: it explicitly forbids outside knowledge, mandates "I could not find this information in the provided documents." when context is insufficient, and asks for source citation.
- **`chain.py`** — LCEL chain `RAG_PROMPT | ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0) | StrOutputParser()`. Accepts `{"context", "question"}` dicts.

### Top-level scripts

- **`index_documents.py`** — Three-line pipeline: `load_all_pdfs("data") → create_chunks → store_chunks` for each document. Run after adding new PDFs.
- **`chat_rag.py`** — REPL. Retrieves top-k, joins `page_content` with `\n\n`, invokes the chain. Empty retrieval yields a hardcoded fallback rather than calling the LLM.
- **`app.py`** — Bare Gemini smoke test, no RAG.

### Evaluation directory (`Evaluation/`)

Each script is independently runnable; they don't share a CLI. They share a dataset pattern (try `read_dataset`, on `Exception` create + populate) so running `create_dataset.py` is effectively a no-op after the first run.

- `create_dataset.py` — creates both `RAG Evaluation Dataset` and `RAG Edge Case Dataset` in LangSmith.
- `evaluate_rag.py` — `predict_rag` builds context identically to `chat_rag.py`. Evaluator: `semantic_similarity_evaluator` (token-set overlap vs reference, no LLM judge).
- `evaluate_edge_cases.py` — Same `predict_rag`; evaluator `keyword_match_evaluator` maps question keywords to required phrases (e.g. `"tatkal" + "refund" + "confirmed"` → must contain `"no refund"` and `"except"`).

Both eval scripts prepend `project_root` to `sys.path` so `from rag.retriever import retriever` works when running as `python Evaluation/evaluate_rag.py`. They also map `LANGSMITH_API_KEY` → `LANGCHAIN_API_KEY` if needed and force `LANGCHAIN_TRACING_V2=true`.

### Hallucination reduction

Three layers, all in the prompt + retrieval path:
1. **`prompts.py`** forbids outside knowledge and forces a fixed refusal string.
2. **`chat_rag.py`** skips the LLM entirely when retrieval returns nothing.
3. **`chain.py`** uses `temperature=0` on the LLM.

The README also references a LangGraph "Validate Context" node, but it isn't implemented yet.

### Data on disk

- `chroma_db/` — vector store used by both `vector_search` and `bm25_search` (BM25 reads from the same corpus). Contains `chroma.sqlite3` plus per-collection directories. Safe to delete and re-run `index_documents.py`; afterwards call `from rag.hybrid_search import invalidate_bm25_cache; invalidate_bm25_cache()` so the next query rebuilds the BM25 index.

## Conventions / Gotchas

- Module-level singletons (`embeddings`, `vectorstore`, `llm`, `chain`, `retriever`) — instantiating a LangChain component at import time means `import` has side effects (reads `.env`, opens ChromaDB). Don't reorder imports to put these above `load_dotenv()`.
- `create_chunks` returns strings, not `Document`s — `hybrid_search.ingest_documents` expects `Document`s, so the two ingest flows are not interchangeable.
- The model name `models/gemini-embedding-001` is what `embeddings.py` uses; `rag/test_embed.py` uses `models/gemini-embedding-2` separately — don't confuse them.
- PDFs live in `data/`; new PDFs require re-running `python index_documents.py` (existing chunks are not auto-updated), then `from rag.hybrid_search import invalidate_bm25_cache; invalidate_bm25_cache()` to drop the stale BM25 index.
- The BM25 index is built from the corpus currently in the vector store on first use, then cached. It does not auto-refresh — call `invalidate_bm25_cache()` after re-ingesting.
- `HybridRetriever` is invoked with `.invoke(query)` (LangChain-retriever-shaped). It tolerates either BM25 or vector search failing independently and returns whatever the other produced.
- README mentions `index_all_documents.py` and `graph.py`, but the actual files are `index_documents.py` and the graph workflow is not implemented.