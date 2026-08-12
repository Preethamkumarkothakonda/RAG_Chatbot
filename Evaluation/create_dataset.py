from dotenv import load_dotenv
load_dotenv()

from langsmith import Client

client = Client()

dataset_name = "RAG Evaluation Dataset"

try:
    dataset = client.read_dataset(dataset_name=dataset_name)
    print(f"Dataset '{dataset_name}' already exists.")
except Exception:
    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Evaluation dataset for my RAG chatbot"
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
            {
                "answer": "Train tickets can be cancelled through the IRCTC website or mobile app before the chart is prepared."
            },
            {
                "answer": "Refund depends on the ticket type, cancellation time, and IRCTC refund rules."
            },
            {
                "answer": "Yes, passengers can change the boarding station before the specified deadline through IRCTC."
            },
            {
                "answer": "Tatkal tickets can be booked one day before the journey according to IRCTC booking timings."
            },
            {
                "answer": "Passengers should carry a valid government-issued photo ID while travelling."
            },
        ],
        dataset_id=dataset.id,
    )
    print(f"Dataset '{dataset_name}' created successfully with examples.")
