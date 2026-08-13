import os
import requests
from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

response = requests.get(
    "https://openrouter.ai/api/v1/models",
    headers={
        "Authorization": f"Bearer {api_key}"
    }
)

models = response.json()["data"]

print("Models found:", len(models))
print("\nFirst model structure:\n")

pprint(models[0])