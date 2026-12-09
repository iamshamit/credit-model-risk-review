import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pii_guard import mask  # noqa: E402


def test_masks_indian_and_common_pii():
    text = ("Applicant Ravi Kumar, PAN ABCDE1234F, Aadhaar 2345 6789 0123, "
            "mobile +91 9876543210, email ravi.k@example.com")
    masked, found = mask(text)
    for secret in ["Ravi Kumar", "ABCDE1234F", "2345 6789 0123", "9876543210", "ravi.k@example.com"]:
        assert secret not in masked, f"{secret!r} leaked: {masked}"
    assert {"IN_PAN_CARD", "IN_AADHAAR_NO", "EMAIL_ADDRESS"} <= set(found)


def test_leaves_policy_questions_alone():
    q = "What PSI threshold requires the model to be recalibrated?"
    assert mask(q)[0] == q
