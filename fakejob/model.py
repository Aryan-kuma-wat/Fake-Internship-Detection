"""Inference from the exported JSON model.

There is no pickle and no scikit-learn at runtime. The same `web/model.json`
is read here and by the browser demo, so both give the same answer.
"""

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .rules import find_flags
from .text import ngrams, tokenise

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "web" / "model.json"


class LinearTextModel:
    """TF-IDF plus a linear classifier."""

    def __init__(self, payload: dict):
        self.meta = payload["meta"]
        self.intercept = payload["intercept"]
        self.thresholds = payload["thresholds"]
        self.min_known_tokens = payload["min_known_tokens"]
        self.weights = {
            term: (idf, coef) for term, idf, coef in zip(payload["terms"], payload["idf"], payload["coef"])
        }

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "LinearTextModel":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def score(self, text: str) -> tuple[float, int, list[tuple[str, float]]]:
        """Return the raw score, known word count, and per-term contributions."""
        tokens = tokenise(text)
        known = sum(1 for t in tokens if t in self.weights)
        counts = Counter(t for t in ngrams(tokens) if t in self.weights)
        values = {t: (1 + math.log(n)) * self.weights[t][0] for t, n in counts.items()}
        norm = math.sqrt(sum(v * v for v in values.values())) or 1.0
        parts = [(t, v / norm * self.weights[t][1]) for t, v in values.items()]
        return self.intercept + sum(c for _, c in parts), known, parts


@lru_cache(maxsize=1)
def default_model() -> LinearTextModel:
    return LinearTextModel.load()


def combine(model_band: str, flags) -> str:
    """Merge the model band and the rule flags into one verdict."""
    if model_band == "high" or any(f.severity == "critical" for f in flags):
        return "high"
    if model_band == "caution" or len(flags) >= 1:
        return "caution"
    return "unknown" if model_band == "too_short" else "low"


def analyse(text: str, model: LinearTextModel | None = None) -> dict:
    model = model or default_model()
    score, known, parts = model.score(text)
    if known < model.min_known_tokens:
        band = "too_short"
    elif score >= model.thresholds["high"]:
        band = "high"
    elif score >= model.thresholds["caution"]:
        band = "caution"
    else:
        band = "low"
    flags = find_flags(text)
    parts.sort(key=lambda p: -p[1])
    return {
        "verdict": combine(band, flags),
        "model": {
            "band": band,
            "score": round(score, 4),
            "known_words": known,
            "top_terms": [t for t, c in parts[:8] if c > 0],
        },
        "flags": [vars(f) for f in flags],
    }
