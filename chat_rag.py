from rag.retriever import retriever
from rag.chain import chain

while True:

    question = input("\nAsk Question: ")

    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)

    if not docs:
        print(
            "I could not find relevant information."
        )
        continue

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    answer = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    print("\nAnswer:")
    print(answer)