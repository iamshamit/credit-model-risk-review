"""Layer 4a: PII guard - mask personal data BEFORE any text leaves the machine for an external LLM.

Runs fully offline (Microsoft Presidio + small spaCy model). Adds Indian identifiers Presidio
does not catch out of the box: PAN, Aadhaar, Indian mobile numbers.
"""
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

INDIAN_RECOGNIZERS = [
    PatternRecognizer(supported_entity="IN_PAN_CARD", name="pan",
                      patterns=[Pattern("PAN", r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", 0.85)]),
    PatternRecognizer(supported_entity="IN_AADHAAR_NO", name="aadhaar",
                      patterns=[Pattern("Aadhaar", r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b", 0.85)]),
    PatternRecognizer(supported_entity="IN_MOBILE", name="in_mobile",
                      patterns=[Pattern("Mobile", r"(?<!\d)(?:\+91[\s-]?)?[6-9][0-9]{9}(?!\d)", 0.75)]),
]
ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE", "IP_ADDRESS",
            "IN_PAN_CARD", "IN_AADHAAR_NO", "IN_MOBILE"]


@lru_cache(maxsize=1)
def _engines():
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]
    }).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    for r in INDIAN_RECOGNIZERS:
        analyzer.registry.add_recognizer(r)
    return analyzer, AnonymizerEngine()


def mask(text: str) -> tuple[str, list[str]]:
    """Returns (masked text, entity types found). 'Call Ravi on 9876543210' -> 'Call <PERSON> on <IN_MOBILE>'."""
    analyzer, anonymizer = _engines()
    found = analyzer.analyze(text=text, language="en", entities=ENTITIES, score_threshold=0.5)
    masked = anonymizer.anonymize(text=text, analyzer_results=found,
                                  operators={"DEFAULT": OperatorConfig("replace")}).text
    return masked, sorted({f.entity_type for f in found})


if __name__ == "__main__":
    sample = ("Applicant Ravi Kumar, PAN ABCDE1234F, Aadhaar 2345 6789 0123, mobile +91 9876543210, "
              "email ravi.k@example.com was declined. Why?")
    print(mask(sample))
