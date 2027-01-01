
import os
import requests

BASE_URL = "http://localhost:11434"

LLM_MODEL = os.getenv(
    "LLM_MODEL", "qwen2.5:3b"
)

EMBEDDING_MODEL = "nomic-embed-text"


def generate_embeddings(texts):
    response = requests.post(
        f"{BASE_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts,
        },
        timeout=120,
    )

    response.raise_for_status()

    return response.json()["embeddings"]


def generate_answer(prompt):
    response = requests.post(
        f"{BASE_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 200,
            },
        },
        timeout=180,
    )

    response.raise_for_status() # HTTPError are surfaced instead of silently treating as successful response

    return response.json()["response"]
