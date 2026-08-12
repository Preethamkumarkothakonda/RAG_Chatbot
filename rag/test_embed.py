from dotenv import load_dotenv
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    print('GEMINI_API_KEY not set')
    raise SystemExit(1)

emb = GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-2', google_api_key=api_key)
print('Embedding a sample query...')
vec = emb.embed_query('Hello world')
print('Length:', len(vec))
print('Sample values:', vec[:5])
