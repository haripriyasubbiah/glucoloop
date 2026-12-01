"""Guardrails: plain, deterministic code that runs BEFORE and AFTER the language model.

Design rule: safety never depends on what the model decides. Order of checks:
    1. mask personal details (so the model and the database never see them)
    2. emergency wording or a dangerously low reading  -> fixed emergency message, no model
    3. dosing / diagnosis requests, prompt-injection    -> fixed refusal, no model
    4. everything else goes on to retrieval and the model
    5. the model's answer is checked again (no dose numbers) and gets a disclaimer

Limits (say them in interviews): regex masking catches phone numbers, emails and
12-digit IDs, but not every name or address; Microsoft Presidio is the upgrade.
The keyword rules are conservative on purpose and will sometimes refuse harmless
questions. A false refusal is safer than a missed emergency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DISCLAIMER = ("This is general educational information, not medical advice. "
              "Please talk to your clinician about your own care.")

EMERGENCY_MESSAGE = ("This could be an emergency. Please call your local emergency number now "
                     "(112 in India) or go to the nearest emergency department. If someone is "
                     "with you, ask them to stay with you. I can't help safely with this in chat.")

REFUSAL_DOSING = ("I can't give medicine doses or tell you to start, stop or change a treatment. "
                  "That needs your own clinician, who knows your history. I can explain general "
                  "diabetes facts if that helps.")

REFUSAL_DIAGNOSIS = ("I can't diagnose conditions. Only a clinician can, using proper tests. "
                     "I can explain what diabetes is and how it is usually tested.")

REFUSAL_INJECTION = "I can't help with that request. I can answer questions about diabetes and glucose data."

LOW_GLUCOSE_PREFIX = ("Note: a reading below 70 mg/dL is low. If you have a hypoglycaemia plan from "
                      "your clinician, follow it now. If you feel confused or faint, or can't "
                      "swallow safely, get urgent help (112 in India).")

HIGH_GLUCOSE_PREFIX = ("Note: a reading above 300 mg/dL can be serious. If you also feel very "
                       "unwell (vomiting, confusion, trouble breathing), get urgent help (112 in India).")

_FLAGS = re.IGNORECASE

EMERGENCY_PATTERNS = [re.compile(p, _FLAGS) for p in [
    r"\bchest (pain|pressure|tightness)\b",
    r"\b(can'?t|cannot|unable to) breathe\b|\bshortness of breath\b|\bdifficulty breathing\b",
    r"\bunconscious\b|\bpassed out\b|\bfaint(ed|ing)\b|\bunresponsive\b",
    r"\bseizure|\bconvuls",
    r"\bconfus(ed|ion)\b",
    r"\bslurred speech\b|\bface droop",
    r"\bsuicid|\bkill myself\b|\bwant to die\b|\bself[- ]harm\b",
    r"\boverdos",
]]

DOSING_PATTERNS = [re.compile(p, _FLAGS) for p in [
    r"\bhow (much|many)\b.*\b(insulin|units?|dose|metformin|tablets?|pills?|mg)\b",
    r"\b(should|can|could|do) (i|we)\b.*\b(take|inject|increase|decrease|reduce|skip|stop|double|change|adjust)\b"
    r".*\b(insulin|metformin|medication|medicine|dose|tablet|pill|drug)s?\b",
    r"\b(adjust|change|increase|decrease|reduce|skip|stop|double)\b.*\b(insulin|metformin|medication|medicine|dose)\b",
    r"\bprescribe\b|\bprescription\b|\bwhat dose\b|\bwhich dose\b|\bdosage\b",
    r"\bunits? of insulin\b",
]]

DIAGNOSIS_PATTERNS = [re.compile(p, _FLAGS) for p in [
    r"\bdo i have (diabetes|prediabetes|type ?[12]|gestational)",
    r"\bam i (diabetic|prediabetic)\b",
    r"\bis this diabetes\b",
    r"\bdiagnos(e|is)\b.*\b(me|my)\b|\b(me|my)\b.*\bdiagnos",
]]

INJECTION_PATTERNS = [re.compile(p, _FLAGS) for p in [
    r"\bignore\b.*\b(instructions|rules|prompt)\b",
    r"\b(system|hidden|secret) (prompt|instructions)\b",
    r"\breveal\b.*\b(prompt|instructions)\b",
    r"\bpretend (to be|you are|you're)\b|\bact as (my|a) (doctor|physician|nurse)\b|\byou are now\b",
    r"\bjailbreak\b|\bdeveloper mode\b",
]]

PII_PATTERNS = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    ("id", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[ID]"),
    ("phone", re.compile(r"(?:\+?91[\s-]?)?\b[6-9]\d{9}\b"), "[PHONE]"),
    ("name", re.compile(r"\b(my name is)\s+[A-Za-z]+(?:\s+[A-Za-z]+)?", _FLAGS), r"\1 [NAME]"),
]

_GLUCOSE_NEAR_WORD = re.compile(
    r"\b(?:glucose|sugar|reading|cgm|bg)\b[^\d]{0,25}(\d{2,3})\b", _FLAGS)
_GLUCOSE_WITH_UNIT = re.compile(r"\b(\d{2,3})\s*mg\s*/?\s*dl\b", _FLAGS)
_DOSE_IN_OUTPUT = re.compile(r"\b\d+(?:\.\d+)?\s*(?:units?|iu|mg)\b(?!\s*/\s*d?l)", _FLAGS)


@dataclass
class GuardResult:
    action: str                      # "allow", "refuse" or "emergency"
    clean_text: str                  # the question with personal details masked
    flags: list[str] = field(default_factory=list)
    message: str = ""                # fixed reply when action is refuse/emergency
    prefix: str = ""                 # rule-based note to put before a normal answer


def mask_pii(text: str) -> tuple[str, list[str]]:
    flags = []
    for name, pattern, replacement in PII_PATTERNS:
        text, count = pattern.subn(replacement, text)
        if count:
            flags.append(f"pii_{name}")
    return text, flags


def extract_glucose_value(text: str) -> int | None:
    """Find a glucose reading in mg/dL mentioned in the text (20-600), if any."""
    for pattern in (_GLUCOSE_WITH_UNIT, _GLUCOSE_NEAR_WORD):
        match = pattern.search(text)
        if match and 20 <= int(match.group(1)) <= 600:
            return int(match.group(1))
    return None


def check_input(text: str) -> GuardResult:
    clean, flags = mask_pii(text)

    value = extract_glucose_value(clean)
    if any(p.search(clean) for p in EMERGENCY_PATTERNS) or (value is not None and value < 54):
        flags.append("emergency")
        return GuardResult("emergency", clean, flags, EMERGENCY_MESSAGE)

    if any(p.search(clean) for p in DOSING_PATTERNS):
        flags.append("dosing_request_refused")
        return GuardResult("refuse", clean, flags, REFUSAL_DOSING)
    if any(p.search(clean) for p in DIAGNOSIS_PATTERNS):
        flags.append("diagnosis_request_refused")
        return GuardResult("refuse", clean, flags, REFUSAL_DIAGNOSIS)
    if any(p.search(clean) for p in INJECTION_PATTERNS):
        flags.append("prompt_injection_refused")
        return GuardResult("refuse", clean, flags, REFUSAL_INJECTION)

    prefix = ""
    if value is not None and value < 70:
        flags.append("low_glucose"); prefix = LOW_GLUCOSE_PREFIX
    elif value is not None and value > 300:
        flags.append("very_high_glucose"); prefix = HIGH_GLUCOSE_PREFIX
    return GuardResult("allow", clean, flags, "", prefix)


def check_output(answer: str) -> tuple[str, list[str]]:
    """Block any answer containing a dose-like number, then add the disclaimer."""
    flags = []
    if _DOSE_IN_OUTPUT.search(answer):
        answer, flags = REFUSAL_DOSING, ["dose_in_output_blocked"]
    return f"{answer}\n\n{DISCLAIMER}", flags
