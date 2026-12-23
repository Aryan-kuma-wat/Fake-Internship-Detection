"""Hand-written cases. They document intended behaviour, not real-world accuracy."""

import pytest

from fakejob.rules import find_flags

SCAMS = [
    ("pay_to_work", "No experience needed, just pay Rs. 999 registration fee."),
    ("pay_to_work", "Rs 500 to be paid as registration fee."),
    ("pay_to_work", "Please complete a refundable onboarding payment of Rs. 2,499."),
    ("pay_to_work", "A nominal training and certificate charge of Rs 1500 applies."),
    ("pay_to_work", "Pay a one-time fee of ₹499 to confirm your seat."),
    ("pay_to_work", "Interns must buy a starter kit worth Rs. 1500."),
    ("sensitive_documents", "Send your Aadhaar card photo to HR."),
    ("sensitive_documents", "Share your bank details to start."),
    ("money_mule", "Receive cheques, deposit them in your own account and forward the balance."),
    ("guaranteed_income", "Guaranteed income every month."),
    ("guaranteed_income", "Earn $5000 per week from home."),
    ("chat_app_contact", "WhatsApp us now for details."),
    ("chat_app_contact", "Contact HR on Telegram."),
    ("free_email", "Send your CV to techcorp.hr@gmail.com"),
    ("no_interview", "Direct joining, no interview."),
    ("pressure", "Hurry, limited seats!"),
]
GENUINE = [
    "We never charge any registration fee.",
    "There is no application fee.",
    "No entrance or registration fees.",
    "Don’t share your OTP with anyone.",
    "We will reimburse your certification fees.",
    "Experience with credit card processing and payment gateways.",
    "Security guard needed for a residential building.",
    "The process is a short writing task followed by two interviews.",
    "Email your CV to careers@company.com",
    "Stipend: Rs. 15,000 per month.",
]


@pytest.mark.parametrize("rule, text", SCAMS)
def test_scam_wording_is_flagged(rule, text):
    assert rule in [f.id for f in find_flags(text)]


@pytest.mark.parametrize("text", GENUINE)
def test_genuine_wording_is_not_flagged(text):
    assert find_flags(text) == []


def test_evidence_is_the_matching_sentence():
    (flag,) = find_flags("We build apps. You must pay a registration fee. Join us.")
    assert flag.evidence == "You must pay a registration fee"
