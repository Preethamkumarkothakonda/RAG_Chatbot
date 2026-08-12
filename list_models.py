from dotenv import load_dotenv
import os
import google.genai as genai

load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    print('GEMINI_API_KEY not set in environment')
    raise SystemExit(1)

client = genai.Client(api_key=api_key)
models = client.models.list_models()

for m in models:
    # The model object may have different attributes depending on client version
    attrs = {k: getattr(m, k) for k in dir(m) if not k.startswith('_') and k.islower()}
    print('---')
    print('name:', getattr(m, 'name', None))
    print('id:', getattr(m, 'id', None))
    print('display_name:', getattr(m, 'display_name', None))
    print('supported_methods:', getattr(m, 'supported_methods', None))
    print('raw:', m)
