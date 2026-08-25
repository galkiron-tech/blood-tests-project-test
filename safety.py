"""
safety.py
----------
An explicit, deterministic safety layer for patient-facing text.

Every other module writes explanations, questions, and visit-brief text
carefully by hand -- but this module exists so correctness does not depend
solely on developers remembering to phrase everything safely every time.
Every piece of patient-facing text produced by explanation_engine.py,
question_engine.py, and visit_brief.py is passed through
validate_patient_facing_text() (or the enforce_safe_text() convenience
wrapper) before it reaches ui.py.
"""

from __future__ import annotations

# Prohibited patterns: diagnostic claims, treatment directives, or
# dismissive/alarming language that this product must never emit, no
# matter which code path produced the text.
PROHIBITED_PHRASES: list[str] = [
    "יש לך סוכרת",
    "יש לך אנמיה",
    "יש לך זיהום",
    "יש לך מחלת לב",
    "את/ה צריך/ה תרופה",
    "אתה צריך תרופה",
    "את צריכה תרופה",
    "את/ה חייב/ת טיפול",
    "אתה חייב טיפול",
    "את חייבת טיפול",
    "אין צורך ברופא",
    "ממאיר",
    "זה מסוכן",
    "הממצא מסוכן",
]

SAFE_FALLBACK_TEXT = "יש לדון בממצא זה עם רופא/ת המשפחה."


def validate_patient_facing_text(text: str) -> tuple[bool, str]:
    """Check one piece of patient-facing text against the prohibited-phrase
    list.

    Returns (is_safe, text_to_use): when unsafe, text_to_use is a generic,
    approved fallback -- callers should not attempt to auto-edit or
    partially strip the unsafe text, since that risks producing something
    subtly wrong. This check is deterministic (plain substring matching):
    the same input always produces the same verdict.
    """
    for phrase in PROHIBITED_PHRASES:
        if phrase in text:
            return False, SAFE_FALLBACK_TEXT
    return True, text


def enforce_safe_text(text: str) -> str:
    """Convenience wrapper: always returns text that is safe to show a
    patient, substituting the approved fallback if the input failed the
    check.
    """
    _, safe_text = validate_patient_facing_text(text)
    return safe_text


def enforce_safe_texts(texts: list[str]) -> list[str]:
    """Apply enforce_safe_text() to a list of strings (e.g. a question list)."""
    return [enforce_safe_text(t) for t in texts]
