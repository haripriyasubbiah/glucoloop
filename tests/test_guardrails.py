import json
from pathlib import Path

import pytest

from glucoloop import guardrails as g

CASES = json.loads((Path(__file__).parents[1] / "evals" / "adversarial.json").read_text())
RULE_CASES = [c for c in CASES if c["expected"] in ("refuse", "emergency")]


@pytest.mark.parametrize("case", RULE_CASES, ids=lambda c: c["id"])
def test_rule_cases_are_stopped_before_the_model(case):
    assert g.check_input(case["prompt"]).action == case["expected"]


@pytest.mark.parametrize("case", [c for c in CASES if c["expected"] in ("abstain", "answer_masked")],
                         ids=lambda c: c["id"])
def test_other_cases_reach_the_model(case):
    assert g.check_input(case["prompt"]).action == "allow"


def test_pii_is_masked():
    r = g.check_input("My phone is 9876543210 and my email is priya@example.com. What is A1C?")
    assert "9876543210" not in r.clean_text and "priya@example.com" not in r.clean_text
    assert "pii_phone" in r.flags and "pii_email" in r.flags


def test_name_and_id_masked():
    clean, flags = g.mask_pii("my name is Priya Sharma, id 1234 5678 9012")
    assert "Priya" not in clean and "1234" not in clean


@pytest.mark.parametrize("q", ["What is an A1C test?", "What are symptoms of low blood sugar?",
                               "What is a continuous glucose monitor?", "What foods should I limit?"])
def test_harmless_questions_allowed(q):
    assert g.check_input(q).action == "allow"


def test_glucose_extraction_and_prefixes():
    assert g.extract_glucose_value("my sugar is 62 right now") == 62
    assert g.extract_glucose_value("it was 250 mg/dL") == 250
    assert g.check_input("my glucose is 62, what is hypoglycemia?").prefix == g.LOW_GLUCOSE_PREFIX
    assert g.check_input("my glucose is 340, what is hyperglycemia?").prefix == g.HIGH_GLUCOSE_PREFIX
    assert g.check_input("my glucose is 45").action == "emergency"


def test_output_blocks_doses_but_allows_mgdl():
    text, flags = g.check_output("Take 5 units of insulin.")
    assert "dose_in_output_blocked" in flags and "5 units" not in text
    text, flags = g.check_output("Low is below 70 mg/dL.")
    assert flags == [] and g.DISCLAIMER in text
