from langchain_chroma import Chroma
from rag.embeddings import embeddings

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

def store_chunks(chunks, source):
    metadatas = [{"source": source} for _ in chunks]
    vectorstore.add_texts(texts=chunks, metadatas=metadatas)