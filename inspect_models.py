from dotenv import load_dotenv
import os
import google.genai as genai

load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    print('GEMINI_API_KEY not set')
    raise SystemExit(1)

client = genai.Client(api_key=api_key)
print('Client attributes:')
print([a for a in dir(client) if not a.startswith('_')])

print('\nclient.models type:')
print(type(client.models))

print('\nclient.models attributes:')
print([a for a in dir(client.models) if not a.startswith('_')])

# Introspect potential list method names
for name in ['list_models', 'list', 'list_all', 'all_models', 'get_models', 'models.list_models']:
    print('has', name, ':', hasattr(client.models, name))

# Try common call patterns safely
for attr in dir(client.models):
    if 'list' in attr or 'models' in attr:
        print('->', attr)
