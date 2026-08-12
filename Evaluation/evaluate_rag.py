import os
import sys
from dotenv import load_dotenv

# Load env variables before importing langchain components
load_dotenv()

# Append project root to sys.path to find 'rag' module
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

# Set LangChain environment variables to enable tracing for this run
os.environ["LANGCHAIN_TRACING_V2"] = "true"
if "LANGSMITH_API_KEY" in os.environ and "LANGCHAIN_API_KEY" not in os.environ:
    os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]

from langsmith import Client
from langsmith.evaluation import evaluate
from rag.retriever import retriever
from rag.chain import chain

# Initialize LangSmith client
client = Client()

dataset_name = "RAG Evaluation Dataset"

# Define prediction function for evaluation
def predict_rag(inputs: dict) -> dict:
    """
    RAG Prediction pipeline function for LangSmith evaluation.
    Takes input dict containing the 'question', retrieves context,
    and runs the RAG chain.
    """
    question = inputs["question"]
    
    # Retrieve documents
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    
    # Generate answer
    answer = chain.invoke({
        "context": context,
        "question": question
    })
    
    return {
        "answer": answer,
        "context": context
    }

# Define a custom evaluation helper
def semantic_similarity_evaluator(run, example) -> dict:
    """
    Simple word-overlap correctness evaluator checking token similarity
    between the expected reference answer and LLM generated answer.
    """
    reference = example.outputs.get("answer", "")
    prediction = run.outputs.get("answer", "")
    
    import re
    ref_words = set(re.findall(r'\w+', reference.lower()))
    pred_words = set(re.findall(r'\w+', prediction.lower()))
    
    if not ref_words:
        return {"key": "answer_similarity", "score": 0.0}
        
    intersection = ref_words.intersection(pred_words)
    score = len(intersection) / len(ref_words)
    
    return {
        "key": "answer_similarity",
        "score": score
    }

def main():
    print(f"Checking for dataset '{dataset_name}' in LangSmith...")
    
    # Ensure dataset exists, if not, create it
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
        print(f"Dataset '{dataset_name}' found.")
    except Exception:
        print(f"Dataset '{dataset_name}' not found. Initializing dataset...")
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Evaluation dataset for the RAG chatbot containing common IRCTC queries."
        )
        client.create_examples(
            inputs=[
                {"question": "How can I cancel my train ticket?"},
                {"question": "What is the refund policy for a confirmed ticket?"},
                {"question": "Can I change the boarding station after booking?"},
                {"question": "How do I book a Tatkal ticket?"},
                {"question": "What documents are required while travelling?"},
            ],
            outputs=[
                {"answer": "Train tickets can be cancelled through the IRCTC website or mobile app before the chart is prepared."},
                {"answer": "Refund depends on the ticket type, cancellation time, and IRCTC refund rules."},
                {"answer": "Yes, passengers can change the boarding station before the specified deadline through IRCTC."},
                {"answer": "Tatkal tickets can be booked one day before the journey according to IRCTC booking timings."},
                {"answer": "Passengers should carry a valid government-issued photo ID while travelling."},
            ],
            dataset_id=dataset.id,
        )
        print("Dataset created and populated with sample examples.")

    print("\nStarting LangSmith RAG Evaluation...")
    print("This will run predictions, score them, and log traces to your LangSmith project.")
    
    try:
        evaluation_results = evaluate(
            predict_rag,
            data=dataset_name,
            evaluators=[semantic_similarity_evaluator],
            experiment_prefix="RAG-Bot-Evaluation",
        )
        print("\nEvaluation successfully submitted to LangSmith!")
        print(f"View results in LangSmith: https://smith.langchain.com/")
    except Exception as e:
        print(f"\nError running LangSmith evaluation: {e}")

if __name__ == "__main__":
    main()
