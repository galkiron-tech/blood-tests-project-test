"""
context_engine.py
-------------------
Cross-test reasoning: laboratory values are not interpreted in isolation.
This module evaluates a structured rule registry against a patient's
classified results and returns validated ContextFinding models.

Findings from here visibly affect three things downstream: the "התמונה
הכוללת" callout (ui.py), the physician questions (question_engine.py), and
the visit brief (visit_brief.py) -- see those modules for how a finding
here changes behavior (e.g. low ferritin alone vs. low ferritin + low
hemoglobin genuinely produce different questions and a different callout).
"""

from __future__ import annotations

from models import ClassifiedLabResult, ContextFinding
from safety import enforce_safe_text

# ---------------------------------------------------------------------------
# Structured combination rule registry
# ---------------------------------------------------------------------------
# Each rule: which tests must be flagged and in which direction, a priority
# (lower = more clinically salient, used for ordering when several fire),
# a headline for the callout, a patient-facing non-diagnostic message, and
# question_tags consumed by question_engine.py to select the shared
# question set for the involved tests.

COMBINATION_RULES: list[dict] = [
    {
        "rule_id": "hemoglobin_ferritin_low",
        "matched_tests": ["hemoglobin", "ferritin"],
        "required_directions": {"hemoglobin": "low", "ferritin": "low"},
        "priority": 1,
        "headline": "המוגלובין נמוך + פריטין נמוך",
        "patient_message": "שני המדדים קשורים להערכת מצב הדם ומאגרי הברזל, ולכן כדאי לדון בשתי התוצאות יחד עם הרופא/ה.",
        "question_tags": ["iron_deficiency_pattern"],
    },
    {
        "rule_id": "wbc_crp_high",
        "matched_tests": ["wbc", "crp"],
        "required_directions": {"wbc": "high", "crp": "high"},
        "priority": 1,
        "headline": "WBC גבוה + CRP גבוה",
        "patient_message": "שני המדדים עשויים להשתנות בהקשרים דלקתיים או זיהומיים, ולכן חשוב לפרש אותם יחד עם התסמינים וההיסטוריה הקלינית.",
        "question_tags": ["inflammatory_pattern"],
    },
    {
        "rule_id": "ldl_hdl_risk",
        "matched_tests": ["ldl", "hdl"],
        "required_directions": {"ldl": "high", "hdl": "low"},
        "priority": 2,
        "headline": "LDL גבוה + HDL נמוך",
        "patient_message": "פרופיל השומנים נבחן כתמונה כוללת ולא על סמך ערך יחיד בלבד.",
        "question_tags": ["lipid_profile_pattern"],
    },
]

# Question sets shared by every test involved in a fired combination.
# Kept here (not in lab_tests.json) because these are application-behavior
# artifacts of the *combination*, not static per-test medical configuration.
COMBINATION_QUESTIONS: dict[str, list[str]] = {
    "hemoglobin_ferritin_low": [
        "האם כדאי לפרש את שני הממצאים יחד?",
        "האם יש צורך לברר גורמים אפשריים לאובדן דם או ספיגה נמוכה?",
        "האם כדאי לבדוק B12 או חומצה פולית?",
        "מהו המעקב המתאים?",
    ],
    "wbc_crp_high": [
        "האם השילוב מצריך בירור נוסף?",
        "האם התסמינים שלי מתאימים לממצאים?",
        "האם כדאי לבצע בדיקות נוספות?",
        "מתי כדאי לחזור על הבדיקות?",
    ],
    "ldl_hdl_risk": [
        "האם כדאי להסתכל על כל פרופיל השומנים יחד?",
        "מה יעד ה-LDL המתאים עבורי לפי גורמי הסיכון?",
        "אילו גורמי סיכון קרדיווסקולריים נוספים כדאי לקחת בחשבון?",
        "מתי כדאי לחזור על הבדיקה?",
    ],
}


def evaluate_combinations(classified: list[ClassifiedLabResult]) -> list[ContextFinding]:
    """Evaluate the combination rule registry against classified results.

    Returns validated ContextFinding models for every rule whose member
    tests are all flagged (borderline/abnormal) in the required direction,
    sorted by priority. This is what makes "low ferritin alone" behave
    differently from "low ferritin + low hemoglobin": the second case fires
    this rule and the first does not.
    """
    by_key = {r.test_key: r for r in classified}
    findings: list[ContextFinding] = []

    for rule in COMBINATION_RULES:
        ok = True
        for test_key, needed_direction in rule["required_directions"].items():
            r = by_key.get(test_key)
            if not r or r.status not in ("borderline", "abnormal") or r.direction != needed_direction:
                ok = False
                break
        if ok:
            findings.append(
                ContextFinding(
                    rule_id=rule["rule_id"],
                    matched_tests=rule["matched_tests"],
                    priority=rule["priority"],
                    headline=enforce_safe_text(rule["headline"]),
                    patient_message=enforce_safe_text(rule["patient_message"]),
                    question_tags=rule["question_tags"],
                )
            )

    findings.sort(key=lambda f: f.priority)
    return findings


def combination_questions_for_rule(rule_id: str) -> list[str]:
    """The shared question set for a fired combination rule."""
    return list(COMBINATION_QUESTIONS.get(rule_id, []))
