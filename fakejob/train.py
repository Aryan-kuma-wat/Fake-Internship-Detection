"""Train, evaluate once on held-out companies, and export the model.

    python -m fakejob.train

Protocol
1. Keep one copy of each near-duplicate posting.
2. Hold out 20% of postings, with no company on both sides.
3. Choose the model and thresholds by grouped cross-validation on the other 80%.
4. Score the held-out postings once, using the exported JSON model.
"""

import json
from datetime import date

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from . import data
from .model import MODEL_PATH, LinearTextModel, analyse
from .text import normalise

REPORT = data.ROOT / "reports" / "metrics.json"
MIN_KNOWN_TOKENS = 25
HIGH_PRECISION = 0.80  # "high" band: about 4 in 5 flagged postings should be fake
CAUTION_RECALL = 0.70  # "caution" band and above should catch about 70% of fakes
SHIPPED = "logistic_regression_c10"


def vectoriser() -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=normalise,
        token_pattern=r"[a-z]{2,}",
        ngram_range=(1, 2),
        min_df=3,
        max_features=30000,
        sublinear_tf=True,
    )


def candidates() -> dict:
    return {
        "logistic_regression_c1": LogisticRegression(C=1, max_iter=2000),
        SHIPPED: LogisticRegression(C=10, max_iter=2000),
        "logistic_regression_c10_balanced": LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
        "linear_svm_balanced": LinearSVC(C=0.5, class_weight="balanced"),
        "complement_naive_bayes": ComplementNB(),
    }


def raw_score(model, features) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(features)
    return model.predict_proba(features)[:, 1]


def cross_validate(df) -> dict:
    """Out-of-fold scores with companies kept within one fold."""
    y = df["label"].to_numpy()
    scores = {name: np.zeros(len(df)) for name in candidates()}
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=data.SEED)
    for train, valid in folds.split(df, y, df["company_group"]):
        vec = vectoriser()
        x_train = vec.fit_transform(df["text"].iloc[train])
        x_valid = vec.transform(df["text"].iloc[valid])
        for name, model in candidates().items():
            scores[name][valid] = raw_score(model.fit(x_train, y[train]), x_valid)
    return scores


def pick_thresholds(y, scores) -> dict:
    precision, recall, cuts = precision_recall_curve(y, scores)
    caution = cuts[np.where(recall[:-1] >= CAUTION_RECALL)[0][-1]]
    # Lowest cut that meets the precision target with at least 30 flagged postings,
    # so a fluke on a handful of postings cannot set the threshold.
    ok = precision[:-1] >= HIGH_PRECISION
    support = np.array([(scores >= c).sum() for c in cuts])
    stable = [c for c, good, n in zip(cuts, ok, support) if good and n >= 30]
    high = min(stable)
    return {"high": round(float(high), 4), "caution": round(float(caution), 4)}


def counts(y, predicted) -> dict:
    y, predicted = np.asarray(y, bool), np.asarray(predicted, bool)
    tp, fp = int((y & predicted).sum()), int((~y & predicted).sum())
    fn, tn = int((y & ~predicted).sum()), int((~y & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "accuracy": round((tp + tn) / len(y), 3),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }


def bootstrap(y, scores, predicted, groups, rounds: int = 1000) -> dict:
    """95% intervals, resampling whole companies."""
    rng = np.random.default_rng(data.SEED)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    samples = {"average_precision": [], "precision": [], "recall": [], "f1": []}
    for _ in range(rounds):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if not y[idx].any():
            continue
        result = counts(y[idx], predicted[idx])
        samples["average_precision"].append(average_precision_score(y[idx], scores[idx]))
        for key in ("precision", "recall", "f1"):
            samples[key].append(result[key])
    return {k: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])] for k, v in samples.items()}


def leaky_reference() -> dict:
    """The same model on a naive random split, to show how much leakage flatters it."""
    df = data.load()
    y = df["label"].to_numpy()
    train, test = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=data.SEED)
    vec = vectoriser()
    model = candidates()[SHIPPED].fit(vec.fit_transform(df["text"].iloc[train]), y[train])
    scores = raw_score(model, vec.transform(df["text"].iloc[test]))
    return {
        "average_precision": round(float(average_precision_score(y[test], scores)), 3),
        **counts(y[test], scores >= 0),
    }


def export(vec, model, thresholds, info) -> None:
    terms = vec.get_feature_names_out().tolist()
    payload = {
        "meta": {
            "trained_on": str(date.today()),
            "dataset": "EMSCAD (Kaggle: shivamb/real-or-fake-fake-jobpostings)",
            "algorithm": "Logistic regression on TF-IDF word pairs",
            "training_postings": info["train_rows"],
            "training_fakes": info["train_fakes"],
        },
        "intercept": round(float(model.intercept_[0]), 6),
        "thresholds": thresholds,
        "min_known_tokens": MIN_KNOWN_TOKENS,
        "terms": terms,
        "idf": [round(float(v), 4) for v in vec.idf_],
        "coef": [round(float(v), 4) for v in model.coef_[0]],
    }
    MODEL_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    df, info = data.prepare()
    train, test = data.train_test_indices(df)
    dev, held_out = df.iloc[train].reset_index(drop=True), df.iloc[test].reset_index(drop=True)
    y_dev, y_test = dev["label"].to_numpy(), held_out["label"].to_numpy()
    info |= {
        "train_rows": len(dev),
        "train_fakes": int(y_dev.sum()),
        "test_rows": len(held_out),
        "test_fakes": int(y_test.sum()),
    }
    print(json.dumps(info, indent=2))

    scores = cross_validate(dev)
    ranking = {k: round(float(average_precision_score(y_dev, s)), 3) for k, s in scores.items()}
    print("cross-validated average precision:", ranking)
    thresholds = pick_thresholds(y_dev, scores[SHIPPED])

    vec = vectoriser()
    model = candidates()[SHIPPED].fit(vec.fit_transform(dev["text"]), y_dev)
    export(vec, model, thresholds, info)

    # Everything below uses the exported file, exactly as users will.
    shipped = LinearTextModel.load()
    results = [analyse(text, shipped) for text in held_out["text"]]
    test_scores = np.array([shipped.score(text)[0] for text in held_out["text"]])
    model_band = np.array([r["model"]["band"] for r in results])
    verdict = np.array([r["verdict"] for r in results])
    critical = np.array([any(f["severity"] == "critical" for f in r["flags"]) for r in results])
    groups = held_out["company_group"].to_numpy()

    is_high = model_band == "high"
    report = {
        "data": info,
        "cross_validation_average_precision": ranking,
        "thresholds": thresholds,
        "test": {
            "baseline_average_precision": round(float(y_test.mean()), 3),
            "baseline_accuracy_all_legit": round(float(1 - y_test.mean()), 3),
            "average_precision": round(float(average_precision_score(y_test, test_scores)), 3),
            "high": counts(y_test, is_high),
            "caution_or_high": counts(y_test, np.isin(model_band, ["high", "caution"])),
            "confidence_95": bootstrap(y_test, test_scores, is_high, groups),
            "critical_rules_alone": counts(y_test, critical),
            "final_verdict": {
                band: {
                    "postings": int((verdict == band).sum()),
                    "fakes": int(y_test[verdict == band].sum()),
                }
                for band in ("high", "caution", "low", "unknown")
            },
        },
        "leaky_random_split_for_comparison": leaky_reference(),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
