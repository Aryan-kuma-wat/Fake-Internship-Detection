"""Evaluate the shipped model on your own labelled postings.

python -m fakejob.external data/india_postings.csv
"""

import json
import sys

import pandas as pd

from .model import analyse
from .train import counts

COLUMNS = {"text", "label", "source", "collected_on"}


def evaluate(path: str) -> dict:
    df = pd.read_csv(path)
    missing = COLUMNS - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {', '.join(sorted(missing))}")
    if df.empty:
        raise SystemExit("The file has no postings yet. See data/README.md.")
    if not df["label"].isin([0, 1]).all():
        raise SystemExit("Every label must be 0 (genuine) or 1 (fake).")
    if df["text"].isna().any() or df["text"].duplicated().any():
        raise SystemExit("Every posting needs text, and each text may appear only once.")
    results = [analyse(text) for text in df["text"]]
    verdicts = [r["verdict"] for r in results]
    bands = [r["model"]["band"] for r in results]
    return {
        "postings": len(df),
        "fakes": int(df["label"].sum()),
        "model_high": counts(df["label"], [b == "high" for b in bands]),
        "verdict_high": counts(df["label"], [v == "high" for v in verdicts]),
        "verdict_caution_or_high": counts(df["label"], [v in ("high", "caution") for v in verdicts]),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(json.dumps(evaluate(sys.argv[1]), indent=2))
