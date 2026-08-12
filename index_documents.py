from rag.load_all_pdfs import load_all_pdfs
from rag.chunker import create_chunks
from rag.vector_store import store_chunks

documents = load_all_pdfs("data")

for doc in documents:

    chunks = create_chunks(
        doc["text"]
    )

    store_chunks(
        chunks,
        doc["source"]
    )

print("All PDFs Indexed")