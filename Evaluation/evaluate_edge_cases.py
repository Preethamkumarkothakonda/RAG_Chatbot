import os
import sys
import re
from dotenv import load_dotenv

# Load env variables before importing langchain components
load_dotenv()

# Append project root to sys.path to find 'rag' module
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

# Set LangChain environment variables to enable tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
if "LANGSMITH_API_KEY" in os.environ and "LANGCHAIN_API_KEY" not in os.environ:
    os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]

from langsmith import Client
from langsmith.evaluation import evaluate
from rag.retriever import retriever
from rag.chain import chain

# Initialize LangSmith client
client = Client()

dataset_name = "RAG Edge Case Dataset"

# Define prediction function for evaluation
def predict_rag(inputs: dict) -> dict:
    """
    RAG Prediction pipeline function for LangSmith evaluation.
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

# Define edge-case specific evaluators
def keyword_match_evaluator(run, example) -> dict:
    """
    Checks if key critical terms required for the edge case are present in the answer.
    """
    prediction = run.outputs.get("answer", "").lower()
    question = example.inputs.get("question", "").lower()
    
    # Define mapping of questions to key mandatory words that must be present
    required_keywords = []
    
    if "tatkal" in question and "refund" in question and "confirmed" in question:
        required_keywords = ["no refund", "except"]
    elif " tatkal" in question and "partially" in question:
        required_keywords = ["wait listed", "waitlisted"]
    elif "duplicate" in question and "tatkal" in question:
        required_keywords = ["no refund", "duplicate"]
    elif "4-year-old" in question or "below 5" in question:
        required_keywords = ["exempt", "no seat" or "not appear" or "with their parents"]
    elif "ac" in question and "not working" in question:
        required_keywords = ["difference", "tte", "20 hours"]
    elif "shatabdi" in question and "partially used" in question:
        required_keywords = ["no refund", "break of journey"]
    elif "delayed" in question or "late running" in question:
        required_keywords = ["full refund", "3 hours"]
    elif "lost" in question and "waitlisted" in question:
        required_keywords = ["no duplicate", "not be issued"]
    elif "lost" in question and "rac" in question and "chart" in question:
        required_keywords = ["cannot be issued", "no duplicate"]
    elif "night train" in question or "11 pm" in question:
        required_keywords = ["within 4 hours", "opening"]

    if not required_keywords:
        return {"key": "keyword_match", "score": 1.0} # default if no match rules defined

    matches = [kw in prediction for kw in required_keywords]
    score = sum(matches) / len(required_keywords)
    
    return {
        "key": "keyword_match",
        "score": score
    }

def main():
    print(f"Checking for dataset '{dataset_name}' in LangSmith...")
    
    # Ensure dataset exists, if not, create it
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
        print(f"Dataset '{dataset_name}' found.")
    except Exception:
        print(f"Dataset '{dataset_name}' not found. Initializing edge cases...")
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Edge cases derived from IRCTC refund rules and salient features PDFs."
        )
        
        # Defining the edge cases based strictly on details in the PDFs
        edge_cases = [
            {
                "inputs": {"question": "Can a 4-year-old child travel for free, and do they get a seat?"},
                "outputs": {"answer": "Children below 5 years are exempted from fare and are booked with their parents. Their names do not appear on the chart and they are not provided with a seat."}
            },
            {
                "inputs": {"question": "Can I get a refund if I cancel my confirmed Tatkal ticket?"},
                "outputs": {"answer": "No refund is granted on cancellation of confirmed Tatkal tickets except in exceptional circumstances like disruption of railway services."}
            },
            {
                "inputs": {"question": "If we cancel a partially confirmed Tatkal ticket, who gets the refund?"},
                "outputs": {"answer": "Refund is given only for the waitlisted passengers in a partially confirmed Tatkal ticket."}
            },
            {
                "inputs": {"question": "Will I get a refund for a duplicate Tatkal ticket if the original ticket is found?"},
                "outputs": {"answer": "No refund will be given for duplicate Tatkal tickets even if the original ticket is found."}
            },
            {
                "inputs": {"question": "What happens if the AC is not working in an Executive Class coach, and how do I claim a refund?"},
                "outputs": {"answer": "Refund will be the difference between the Executive Class fare and the First Class fare (Mail/Express) for the distance AC was not working. You must get a certificate from the TTE and claim within 20 hours of arrival."}
            },
            {
                "inputs": {"question": "Can I get a refund for a partially used ticket if I terminate my journey early on a Shatabdi train?"},
                "outputs": {"answer": "No refund is given for partially used tickets on Rajdhani/Shatabdi/Jan Shatabdi trains since break of journey is not allowed."}
            },
            {
                "inputs": {"question": "If my train commences late by 4 hours, can I get a full refund?"},
                "outputs": {"answer": "Yes, if the train runs late by more than 3 hours at the journey commencing station, you can surrender the ticket and get a full refund without any deduction."}
            },
            {
                "inputs": {"question": "Can I get a duplicate ticket issued for a lost waitlisted ticket?"},
                "outputs": {"answer": "No duplicate ticket will be issued in case of lost or mutilated waitlisted tickets."}
            },
            {
                "inputs": {"question": "Can I get a duplicate ticket for a lost RAC ticket after the reservation chart is prepared?"},
                "outputs": {"answer": "No, duplicate tickets cannot be issued for RAC tickets after the preparation of the charts."}
            },
            {
                "inputs": {"question": "When can I claim a refund at the station for a night train departing at 11 PM?"},
                "outputs": {"answer": "For night trains departing between 21:00 and 06:00 hours, refund is granted at the station either within the specified time limit or within 4 hours of the opening of Reservation Offices, whichever is later."}
            }
        ]
        
        client.create_examples(
            inputs=[ec["inputs"] for ec in edge_cases],
            outputs=[ec["outputs"] for ec in edge_cases],
            dataset_id=dataset.id
        )
        print("Edge case dataset created with 10 detailed examples.")

    print("\nStarting RAG Edge Cases Evaluation in LangSmith...")
    
    try:
        evaluation_results = evaluate(
            predict_rag,
            data=dataset_name,
            evaluators=[keyword_match_evaluator],
            experiment_prefix="RAG-Edge-Cases-Eval",
        )
        print("\nEdge Case Evaluation successfully submitted to LangSmith!")
        print("Check your dashboard to view the results.")
    except Exception as e:
        print(f"\nError running edge case evaluation: {e}")

if __name__ == "__main__":
    main()
