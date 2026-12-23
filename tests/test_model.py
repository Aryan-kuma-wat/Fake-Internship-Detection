import json

import pandas as pd
import pytest

from fakejob import data
from fakejob.model import ROOT, analyse, combine
from fakejob.rules import Flag

POLITE_SCAM = (
    "Software Engineering Intern at NextStep Solutions Pvt. Ltd., Bangalore. Selected interns "
    "will join our product team and work with a senior mentor. To receive your offer letter, "
    "please complete a refundable onboarding payment of Rs. 2,499 and share your bank details."
)


def test_professional_sounding_scam_is_not_cleared():
    """The previous demo rated this kind of posting 2% risk."""
    assert analyse(POLITE_SCAM)["verdict"] == "high"


def test_short_text_is_never_called_safe():
    for text in ("", "hello", "Python developer needed in Pune"):
        assert analyse(text)["verdict"] == "unknown"


def test_verdict_rules():
    critical = Flag("x", "critical", "", "", "")
    warning = Flag("x", "warning", "", "", "")
    assert combine("low", [critical]) == "high"
    assert combine("low", [warning]) == "caution"
    assert combine("low", []) == "low"
    assert combine("too_short", []) == "unknown"
    assert combine("high", []) == "high"


def test_near_duplicates_share_a_group():
    base = "We need a python developer to build internal tools for our finance team in Berlin "
    texts = [base * 3, base * 3 + "today", "A chef is wanted for a busy hotel kitchen by the sea " * 3] * 2
    groups = data.near_duplicate_groups(texts)
    assert groups[0] == groups[1] == groups[3]
    assert groups[0] != groups[2]


def test_postings_without_a_profile_are_not_one_company():
    df = pd.DataFrame({"company_profile": ["", "", "Acme builds rockets for schools and labs."] * 2})
    groups = data.company_groups(df)
    assert groups[0] != groups[1]
    assert groups[2] == groups[5]


@pytest.mark.slow
def test_published_numbers_match_the_shipped_model():
    """Rebuild the held-out set and re-score it with web/model.json."""
    report = json.loads((ROOT / "reports" / "metrics.json").read_text())
    df, info = data.prepare()
    train, test = data.train_test_indices(df)
    companies = df["company_group"]
    assert not set(companies.iloc[train]) & set(companies.iloc[test])
    assert info["unique_rows"] == report["data"]["unique_rows"]
    held_out = df.iloc[test]
    high = [analyse(t)["model"]["band"] == "high" for t in held_out["text"]]
    flagged = held_out["label"][high]
    assert int(flagged.sum()) == report["test"]["high"]["true_positives"]
    assert int((1 - flagged).sum()) == report["test"]["high"]["false_positives"]


def test_readme_quotes_the_current_metrics():
    report = json.loads((ROOT / "reports" / "metrics.json").read_text())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    test, leaky = report["test"], report["leaky_random_split_for_comparison"]
    for value in (
        test["average_precision"],
        test["high"]["precision"],
        test["high"]["recall"],
        test["high"]["f1"],
        test["caution_or_high"]["recall"],
        leaky["average_precision"],
        leaky["f1"],
    ):
        assert f"{value:.2f}" in readme
