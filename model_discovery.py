import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

URL = "https://openrouter.ai/api/v1/models"


def get_models():
    response = requests.get(
        URL,
        headers={
            "Authorization": f"Bearer {API_KEY}"
        }
    )

    response.raise_for_status()

    return response.json()["data"]


if __name__ == "__main__":
    models = get_models()

    print(f"Models found: {len(models)}")

    for model in models[:10]:
        print(
            model["id"],
            "|",
            "context:", model["context_length"],
            "|",
            "input:", model["architecture"]["input_modalities"],
            "|",
            "output:", model["architecture"]["output_modalities"],
            "|",
            "prompt $:", model["pricing"]["prompt"],
            "|",
            "completion $:", model["pricing"]["completion"],
        )