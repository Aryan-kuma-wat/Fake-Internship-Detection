"""Dataset loading, de-duplication and leak-free splitting."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .text import normalise

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset" / "fake_job_postings.csv"
TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
SEED = 42


def load(path: Path = DATASET) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[TEXT_COLUMNS] = df[TEXT_COLUMNS].fillna("").astype(str)
    df["text"] = df[TEXT_COLUMNS].agg("\n".join, axis=1)
    df["label"] = df["fraudulent"].astype(int)
    return df


def near_duplicate_groups(texts, threshold: float = 0.9, batch: int = 1000) -> np.ndarray:
    """Give postings with near-identical wording the same group id."""
    vectors = TfidfVectorizer(
        max_features=20000, min_df=2, sublinear_tf=True, dtype=np.float32
    ).fit_transform(texts)
    links = []
    for start in range(0, vectors.shape[0], batch):
        similarity = vectors[start : start + batch] @ vectors.T
        similarity.data[similarity.data < threshold] = 0
        similarity.eliminate_zeros()
        links.append(similarity)
    return connected_components(vstack(links), directed=False)[1]


def company_groups(df: pd.DataFrame) -> np.ndarray:
    """Group postings that share a company profile.

    A posting without a profile gets its own group: nothing in the dataset
    says which company it belongs to.
    """
    profile = df["company_profile"].str.strip()
    key = np.where(profile.str.len() > 30, profile, [f"row-{i}" for i in range(len(df))])
    return pd.factorize(key)[0]


def merge_groups(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Join two groupings so rows linked by either one end up together."""
    n, offset_a, offset_b = len(first), len(first), len(first) + first.max() + 1
    rows = np.concatenate([np.arange(n), np.arange(n)])
    cols = np.concatenate([first + offset_a, second + offset_b])
    size = offset_b + second.max() + 1
    graph = coo_matrix((np.ones(2 * n), (rows, cols)), shape=(size, size))
    return connected_components(graph, directed=False)[1][:n]


def prepare(path: Path = DATASET) -> tuple[pd.DataFrame, dict]:
    """Load, keep one copy of each posting, and attach company groups."""
    df = load(path)
    body = (df["title"] + " " + df["description"] + " " + df["requirements"]).map(normalise)
    df["duplicate_group"] = near_duplicate_groups(body)
    raw_rows, raw_fakes = len(df), int(df["label"].sum())
    conflicts = int((df.groupby("duplicate_group")["label"].nunique() > 1).sum())
    # If copies disagree on the label, keep a fake one: it was manually reported.
    df = (
        df.sort_values(["duplicate_group", "label", "job_id"], ascending=[True, False, True])
        .drop_duplicates("duplicate_group")
        .sort_values("job_id")
        .reset_index(drop=True)
    )
    df["company_group"] = company_groups(df)
    info = {
        "raw_rows": raw_rows,
        "raw_fakes": raw_fakes,
        "unique_rows": len(df),
        "unique_fakes": int(df["label"].sum()),
        "duplicate_groups_with_conflicting_labels": conflicts,
        "companies": int(df["company_group"].nunique()),
    }
    return df, info


def train_test_indices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """80/20 split where no company appears on both sides."""
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    return next(splitter.split(df, df["label"], df["company_group"]))
