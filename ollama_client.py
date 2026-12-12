# Talks to the local Ollama server
import requests

from config import OLLAMA


def ollama_online():
    try:
        return requests.get(f"{OLLAMA}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


def generate(model, prompt, temperature, top_k, top_p, max_tokens):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "num_predict": int(max_tokens),
        },
    }
    response = requests.post(f"{OLLAMA}/api/generate", json=body, timeout=300)
    response.raise_for_status()
    return response.json()["response"].strip()
