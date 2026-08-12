from dotenv import load_dotenv
import os
import google.genai as genai

load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    print('GEMINI_API_KEY not set in environment')
    raise SystemExit(1)

client = genai.Client(api_key=api_key)
models = client.models.list()

for m in models:
    name = getattr(m, 'name', None)
    methods = getattr(m, 'supported_methods', None)
    # If supported_methods isn't present, try to infer from attributes
    if methods is None:
        methods = []
        for a in dir(m):
            if 'embed' in a or 'embed' in str(getattr(m, a, '')).lower():
                methods.append(a)
    if methods:
        print('---')
        print('name:', name)
        print('supported_methods:', methods)
    
# Print a few known model names for manual selection
print('\nSome model candidates to try:')
print('textembedding-gecko-001')
print('textembedding-gecko-002')
print('textembedding-bison-001')
print('embedding-gecko-v1')
print('embedding-ada-002')
