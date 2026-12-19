# Flow: Load .env -> initialize Groq client -> fetch and print available model IDs sorted alphabetically.

import os
from dotenv import load_dotenv
from groq import Groq

# Load GROQ_API_KEY from .env
load_dotenv()

# Initialize client and fetch available models
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
models = client.models.list()

# Print model IDs in alphabetical order
for m in sorted(models.data, key=lambda x: x.id):
    print(m.id)
