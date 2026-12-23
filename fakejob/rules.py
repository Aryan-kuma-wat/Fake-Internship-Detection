"""Hand-written scam patterns.

These cover tactics the training data barely contains, such as registration
fees and Aadhaar requests. They are kept separate from the model so that every
flag can be traced to the sentence that caused it.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent.parent / "web" / "rules.json"
# Split on sentence ends, but not inside "Rs. 500" or "Pvt. Ltd."
_SENTENCE = re.compile(r"(?:(?<!\brs)(?<!\bno)(?<!\bpvt)[.!?]+\s+)|\n+", re.I | re.A)


@dataclass(frozen=True)
class Flag:
    id: str
    severity: str
    label: str
    advice: str
    evidence: str


@lru_cache(maxsize=1)
def _rules():
    compiled = []
    for rule in json.loads(RULES_PATH.read_text(encoding="utf-8"))["rules"]:
        patterns = [re.compile(p, re.I | re.A) for p in rule["patterns"]]
        unless = re.compile(rule["unless"], re.I | re.A) if rule["unless"] else None
        compiled.append((rule, patterns, unless))
    return compiled


def sentences(text: str) -> list[str]:
    text = text.replace("\u2019", "'").replace("\u00a0", " ")
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def find_flags(text: str) -> list[Flag]:
    """Return at most one flag per rule, with the first matching sentence."""
    parts = sentences(text)
    flags = []
    for rule, patterns, unless in _rules():
        for sentence in parts:
            if unless and unless.search(sentence):
                continue
            if any(p.search(sentence) for p in patterns):
                flags.append(Flag(rule["id"], rule["severity"], rule["label"], rule["advice"], sentence))
                break
    return flags
