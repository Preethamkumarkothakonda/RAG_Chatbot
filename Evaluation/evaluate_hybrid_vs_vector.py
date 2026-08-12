"""
LangSmith evaluation: does the hybrid (BM25 + vector + RRF) retriever actually
out-perform a pure-vector retriever on lexical-heavy IRCTC questions?

Two predict functions are run against the same dataset as separate LangSmith
experiments:
    - predict_hybrid   -> uses rag.retriever.retriever (HybridRetriever)
    - predict_vector   -> uses vectorstore.as_retriever(...) directly (BM25-free)

Scoring: for each question, check whether ANY retrieved chunk's metadata.source
matches the gold source PDFs. Score = #hits / top_k. This is Recall@k on the
source-document level — directly answers "is retrieval hitting the right PDFs?".

Run:
    python Evaluation/evaluate_hybrid_vs_vector.py

Output:
    - A new LangSmith dataset "RAG Hybrid Eval" (created on first run).
    - Two experiments: "Hybrid-Retrieval" and "Vector-Only".
    - Per-example and aggregate source-match scores visible in LangSmith.

Requires .env to have GEMINI_API_KEY and LANGSMITH_API_KEY set (the existing
project setup is enough; no other env changes needed).
"""

import os
import sys
from dotenv import load_dotenv

# Load env variables BEFORE importing langchain components
load_dotenv()

# Make `rag.*` imports work when running as `python Evaluation/evaluate_xxx.py`
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

# Force LangChain/LangSmith tracing for this run
os.environ["LANGCHAIN_TRACING_V2"] = "true"
if "LANGSMITH_API_KEY" in os.environ and "LANGCHAIN_API_KEY" not in os.environ:
    os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]

from typing import List, Dict
from langchain_core.documents import Document
from langsmith import Client
from langsmith.evaluation import evaluate

from rag.retriever import retriever            # HybridRetriever (BM25 + vector + RRF)
from rag.vector_store import vectorstore        # pure-vector retriever source


# ==========================================
# DATASET
# ==========================================
DATASET_NAME = "RAG Hybrid Eval"

# Lexical-heavy questions, each tagged with the gold source PDF(s).
# "Gold source" = which PDF the correct answer must come from.
DATASET: List[Dict] = [
    {
        "inputs": {"question": "What is TDR and when should I file it for a cancelled e-ticket?"},
        "outputs": {"gold_sources": ["refundrules.pdf"]},
    },
    {
        "inputs": {"question": "Can I get a refund if I cancel a confirmed Tatkal ticket?"},
        "outputs": {"gold_sources": ["refundrules.pdf"]},
    },
    {
        "inputs": {"question": "What happens to my RAC ticket if the chart is already prepared?"},
        "outputs": {"gold_sources": ["refundrules.pdf"]},
    },
    {
        "inputs": {"question": "Is a duplicate ticket issued if I lose my waitlisted ticket?"},
        "outputs": {"gold_sources": ["refundrules.pdf"]},
    },
    {
        "inputs": {"question": "What is the rule for refund on Shatabdi trains if I break journey midway?"},
        "outputs": {"gold_sources": ["refundrules.pdf"]},
    },
    {
        "inputs": {"question": "Tell me about the Bharat Gaurav trains operated by IRCTC."},
        "outputs": {"gold_sources": ["IRCTC_Train_Salient_Features.pdf"]},
    },
    {
        "inputs": {"question": "Which insurance company handles travel claims for IRCTC e-tickets?"},
        "outputs": {"gold_sources": ["IRCTC_Train_Salient_Features.pdf"]},
    },
    {
        "inputs": {"question": "What is the IRCTC customer care helpline number for callers outside India?"},
        # Spans salient features (claims/insurance) and T&C (helpline). Either PDF
        # should count as a hit — that's the lexical-spread test.
        "outputs": {"gold_sources": [
            "IRCTC_Train_Salient_Features.pdf",
            "Terms_and_conditions.pdf",
        ]},
    },
    {
        "inputs": {"question": "What documents are required for general user registration on IRCTC?"},
        "outputs": {"gold_sources": ["Terms_and_conditions.pdf"]},
    },
    {
        "inputs": {"question": "How is the IRCTC eWallet account funded and what are its limits?"},
        "outputs": {"gold_sources": ["Terms_and_conditions.pdf"]},
    },
]


# ==========================================
# PREDICT FUNCTIONS
# ==========================================
def _serialize(docs: List[Document]) -> List[Dict]:
    """Make retrieved docs JSON-friendly for LangSmith trace inputs/outputs."""
    return [
        {
            "page_content": doc.page_content,
            "metadata": doc.metadata or {},
        }
        for doc in docs
    ]


def predict_hybrid(inputs: dict) -> dict:
    """Hybrid retriever (BM25 + vector + RRF)."""
    question = inputs["question"]
    docs = retriever.invoke(question)
    return {
        "answer": "\n\n".join(doc.page_content for doc in docs),
        "retrieved": _serialize(docs),
    }


def predict_vector(inputs: dict) -> dict:
    """Pure-vector baseline (no BM25, no RRF)."""
    question = inputs["question"]
    pure_vector = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    docs = pure_vector.invoke(question)
    return {
        "answer": "\n\n".join(doc.page_content for doc in docs),
        "retrieved": _serialize(docs),
    }


# ==========================================
# EVALUATOR
# ==========================================
def source_match_evaluator(run, example) -> dict:
    """
    Recall@k on source PDFs: what fraction of gold source PDFs appear in the
    retrieved chunks' metadata.source?

    Score is in [0.0, 1.0]. Higher is better. If the dataset entry lists
    multiple gold sources (e.g. an answer that legitimately spans two PDFs),
    we average across them.
    """
    gold = example.outputs.get("gold_sources") or []
    if not gold:
        return {"key": "source_match", "score": 1.0}

    retrieved_sources = {
        item.get("metadata", {}).get("source", "")
        for item in (run.outputs or {}).get("retrieved", [])
    }
    # Strip empty strings
    retrieved_sources = {s for s in retrieved_sources if s}

    hits = sum(1 for g in gold if g in retrieved_sources)
    return {"key": "source_match", "score": hits / len(gold)}


# ==========================================
# MAIN
# ==========================================
def _ensure_dataset(client: Client):
    """Create the dataset if it doesn't exist yet."""
    try:
        client.read_dataset(dataset_name=DATASET_NAME)
        print(f"Dataset '{DATASET_NAME}' found.")
        return
    except Exception:
        print(f"Dataset '{DATASET_NAME}' not found. Creating...")

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Lexical-heavy IRCTC questions for hybrid vs vector retrieval comparison.",
    )
    client.create_examples(
        inputs=[d["inputs"] for d in DATASET],
        outputs=[d["outputs"] for d in DATASET],
        dataset_id=dataset.id,
    )
    print(f"Dataset '{DATASET_NAME}' created with {len(DATASET)} examples.")


def _summarize(label: str, results) -> None:
    """Pretty-print the mean source-match score from an evaluate() run."""
    try:
        scores = []
        for r in results:
            for fr in (r.evaluation_results or {}).get("results", []):
                if fr.key == "source_match":
                    scores.append(fr.score)
        if scores:
            print(f"  {label}: mean source_match = {sum(scores)/len(scores):.3f} over {len(scores)} examples")
        else:
            print(f"  {label}: no source_match scores found (check LangSmith dashboard)")
    except Exception as exc:
        print(f"  {label}: could not summarize ({exc}); check LangSmith dashboard")


def main() -> None:
    client = Client()
    _ensure_dataset(client)

    print("\nRunning HYBRID experiment (BM25 + vector + RRF)...")
    try:
        hybrid_results = evaluate(
            predict_hybrid,
            data=DATASET_NAME,
            evaluators=[source_match_evaluator],
            experiment_prefix="Hybrid-Retrieval",
            max_concurrency=2,
        )
        _summarize("Hybrid-Retrieval", hybrid_results)
    except Exception as exc:
        print(f"  Hybrid experiment failed: {exc}")

    print("\nRunning VECTOR-ONLY experiment (no BM25, no RRF)...")
    try:
        vector_results = evaluate(
            predict_vector,
            data=DATASET_NAME,
            evaluators=[source_match_evaluator],
            experiment_prefix="Vector-Only",
            max_concurrency=2,
        )
        _summarize("Vector-Only", vector_results)
    except Exception as exc:
        print(f"  Vector-Only experiment failed: {exc}")

    print("\nDone. Compare the two experiments in LangSmith:")
    print("  https://smith.langchain.com/")
    print("Project:", os.environ.get("LANGCHAIN_PROJECT", "default"))


if __name__ == "__main__":
    main()
