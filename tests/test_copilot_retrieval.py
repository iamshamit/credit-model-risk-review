"""Retrieval quality check: each question must pull the right policy section into the top 3 sent to Gemini."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from copilot import retrieve  # noqa: E402

CASES = {
    "Our model approves 45% of under-30s but 88% of over-60s. What must we do?": "6.",
    "What happens if PSI goes above 0.25?": "7.",
    "Can we send customer Aadhaar to ChatGPT?": "9.",
    "What must we tell a declined customer?": "5.",
    "Income is missing for 20% of loans - is that a breach?": "3.",
    "Who approves the score cut-offs?": "8.",
    "How often must the model be validated?": "4.",
    # as ask() sends it after masking + placeholder stripping
    " , PAN  , mobile  , is under 30 and was declined while older applicants get approved. What must we do?": "6.",
}


@pytest.mark.parametrize("question,section", CASES.items())
def test_retrieval_top3(question, section):
    assert any(s.startswith(section) for s in retrieve(question))
