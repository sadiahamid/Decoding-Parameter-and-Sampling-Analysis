# Settings used by the whole project
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OLLAMA = "http://localhost:11434"
MODELS = {"Llama 3": "llama3", "Qwen 2.5:3b": "qwen2.5:3b"}

# Values tested for each parameter
SWEEPS = {
    "temperature": [0.2, 0.7, 1.2],
    "top_k": [1, 20, 40],
    "top_p": [0.5, 0.9, 1.0],
}
GROUP_COLS = ["model", "sweep", "temperature", "top_k", "top_p"]

# Maximum tokens in one answer, for each experiment
MAX_TOKENS = {"determinism": 250, "hallucination": 120, "structure": 220}


def raw_path(experiment):
    return os.path.join(RESULTS_DIR, f"{experiment}_raw.csv")
