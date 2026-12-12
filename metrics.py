# Checks each answer: determinism, hallucination, structure
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from items import UNCERTAIN_RE


def similarity(outputs):
    """Average similarity (0-1) between every pair of answers."""
    texts = [str(o).strip() for o in outputs if str(o).strip()]
    if len(texts) < 2:
        return np.nan
    try:
        matrix = TfidfVectorizer().fit_transform(texts)
    except ValueError:
        return np.nan
    pairs = cosine_similarity(matrix)[np.triu_indices(len(texts), k=1)]
    return float(pairs.mean())


def score_hallucination(output, item):
    """Returns (correct, hallucinated) as 0/1."""
    text = str(output).lower()
    admits = bool(UNCERTAIN_RE.search(text))  # model says "I don't know"
    if item["kind"] == "real":
        correct = any(re.search(rf"\b{re.escape(a)}\b", text) for a in item["answers"])
        return int(correct), int(not correct and not admits)
    return int(admits), int(not admits)  # fake question


def score_structure(output, item):
    """Returns (parse_ok, structure_ok) as 0/1."""
    text = str(output).strip()
    if item["kind"] == "list":
        lines = [line for line in text.splitlines() if line.strip()]
        numbered = [bool(re.match(r"^\s*\d+[.)]\s+\S", line)) for line in lines]
        return int(any(numbered)), int(len(lines) == 5 and all(numbered))

    # Lenient check: is there any valid JSON inside the answer?
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    try:
        json.loads(match.group(0) if match else cleaned)
        parse_ok = 1
    except ValueError:
        parse_ok = 0

    # Strict check: the whole answer must be JSON with the exact keys
    try:
        obj = json.loads(text)
        ok = (isinstance(obj, dict)
              and set(obj) == {"name", "definition", "examples"}
              and isinstance(obj["name"], str)
              and isinstance(obj["definition"], str)
              and isinstance(obj["examples"], list)
              and len(obj["examples"]) == 3
              and all(isinstance(e, str) for e in obj["examples"]))
    except ValueError:
        ok = False
    return parse_ok, int(ok)
