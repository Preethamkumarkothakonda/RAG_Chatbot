import os
from pypdf import PdfReader

def load_all_pdfs(folder_path):

    documents = []

    for file in os.listdir(folder_path):

        if file.endswith(".pdf"):

            pdf_path = os.path.join(folder_path, file)

            reader = PdfReader(pdf_path)

            text = ""

            for page in reader.pages:

                extracted = page.extract_text()

                if extracted:
                    text += extracted + "\n"

            documents.append({
                "source": file,
                "text": text
            })

    return documents