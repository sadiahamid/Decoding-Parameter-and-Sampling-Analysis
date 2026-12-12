# Makes the result tables from the saved answers
import numpy as np
import pandas as pd

from config import GROUP_COLS
from items import ITEM_META
from metrics import score_hallucination, score_structure, similarity


def add_scores(data, experiment):
    data = data.copy()
    if experiment == "hallucination":
        score, names = score_hallucination, ["correct", "hallucinated"]
    elif experiment == "structure":
        score, names = score_structure, ["parse_ok", "structure_ok"]
    else:
        return data
    results = [score(row["output"], ITEM_META[row["item_id"]]) for _, row in data.iterrows()]
    data[names[0]] = [r[0] for r in results]
    data[names[1]] = [r[1] for r in results]
    return data


def summarize(data, experiment):
    data = add_scores(data, experiment)
    data["avg_words"] = data["output"].astype(str).str.split().str.len()

    if experiment == "determinism":
        rows = []
        for keys, group in data.groupby(GROUP_COLS + ["item_id"]):
            score = similarity(group["output"].tolist()) * 100
            unique = group["output"].astype(str).str.strip().nunique()
            rows.append({
                **dict(zip(GROUP_COLS + ["item_id"], keys)),
                "similarity_pct": score,
                "identical_pct": 100.0 if unique == 1 else 0.0,
                "unique_outputs": unique,
                "avg_words": group["avg_words"].mean(),
            })
        columns = ["similarity_pct", "identical_pct", "unique_outputs", "avg_words"]
        table = pd.DataFrame(rows).groupby(GROUP_COLS, as_index=False)[columns].mean()
        table["diversity_pct"] = 100 - table["similarity_pct"]
        return table

    if experiment == "hallucination":
        columns = {"accuracy_pct": "correct", "hallucination_pct": "hallucinated"}
    else:
        columns = {"parse_pct": "parse_ok", "structure_pct": "structure_ok"}
    table = data.groupby(GROUP_COLS, as_index=False).agg(
        **{new: (old, "mean") for new, old in columns.items()},
        avg_words=("avg_words", "mean"),
        n=("output", "size"),
    )
    for name in columns:
        table[name] *= 100
    return table
