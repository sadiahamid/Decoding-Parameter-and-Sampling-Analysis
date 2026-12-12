# Runs the sweep and saves every answer in a CSV file
import os

import pandas as pd

from config import MAX_TOKENS, MODELS, RESULTS_DIR, SWEEPS, raw_path
from ollama_client import generate


def run_experiment(experiment, items, model_names, runs, base, progress):
    rows = []
    total = len(model_names) * sum(map(len, SWEEPS.values())) * len(items) * runs
    for model in model_names:
        for parameter, values in SWEEPS.items():
            for value in values:
                settings = dict(base)
                settings[parameter] = value  # only one parameter changes
                for item in items:
                    for run in range(1, runs + 1):
                        progress.progress(len(rows) / total,
                                          text=f"{len(rows)} of {total} done, now: {model}")
                        output = generate(MODELS[model], item["prompt"], settings["temperature"],
                                          settings["top_k"], settings["top_p"], MAX_TOKENS[experiment])
                        rows.append({
                            "experiment": experiment, "model": model, "item_id": item["id"],
                            "prompt": item["prompt"], "sweep": parameter, "swept_value": value,
                            **settings, "run": run, "output": output,
                        })
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(raw_path(experiment), index=False)
    return data