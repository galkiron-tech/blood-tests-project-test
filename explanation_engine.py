"""
explanation_engine.py
-----------------------
Builds patient-facing explanation content for a classified result.

The classifier (classifier.py) decides WHAT a result is (normal / borderline
/ abnormal, which direction). This module decides HOW that is communicated
to the patient -- wording, the "bigger picture" framing, urgency phrasing.
The two responsibilities are deliberately kept in separate modules.

Every piece of text this module produces is passed through
safety.enforce_safe_text() before being returned, so a mistake in wording
anywhere upstream cannot reach the patient unfiltered.
"""

from __future__ import annotations

from typing import Optional

from models import ClassifiedLabResult, ContextFinding, LabDefinition, TrendResult
from safety import enforce_safe_text

NORMAL_SUMMARY = "הערך נמצא בטווח הייחוס שהוגדר באב-הטיפוס."
BORDERLINE_LOW_SUMMARY = "הערך מעט מתחת לטווח הייחוס המקובל."
BORDERLINE_HIGH_SUMMARY = "הערך מעט מעל לטווח הייחוס המקובל."
ABNORMAL_LOW_SUMMARY = "הערך נמוך מהטווח המקובל."
ABNORMAL_HIGH_SUMMARY = "הערך גבוה מהטווח המקובל."

TREND_TEXT_SHORT = {"increased": "עלה", "decreased": "ירד", "stable": "ללא שינוי"}

# Context-tag-driven "bigger picture" hints, keyed by (test_key, tag).
# Structured lookup, not free-text parsing -- see models.PatientInput /
# Scenario.context_tags for where these tags originate.
CONTEXT_TAG_HINTS: dict[tuple[str, str], str] = {
    ("wbc", "recent_viral_illness"): "בהתאם להקשר הקליני שצוין (מחלה ויראלית לאחרונה), ייתכן קשר אפשרי לתהליך שחלף.",
    ("ferritin", "vegetarian_diet"): "בהתאם להקשר הקליני שצוין (תזונה צמחונית), הרגלי התזונה עשויים להיות רלוונטיים לרמת הפריטין.",
    ("ldl", "cardiovascular_family_history"): "בהתאם להקשר הקליני שצוין (היסטוריה משפחתית של מחלות לב), ייתכן שכדאי לתת משקל נוסף לגורמי סיכון קרדיווסקולריים.",
}


def _summary_sentence(result: ClassifiedLabResult) -> str:
    if result.status == "normal":
        return NORMAL_SUMMARY
    if result.status == "borderline":
        return BORDERLINE_LOW_SUMMARY if result.direction == "low" else BORDERLINE_HIGH_SUMMARY
    return ABNORMAL_LOW_SUMMARY if result.direction == "low" else ABNORMAL_HIGH_SUMMARY


def _context_tag_hint(test_key: str, context_tags: list[str]) -> Optional[str]:
    for tag in context_tags:
        hint = CONTEXT_TAG_HINTS.get((test_key, tag))
        if hint:
            return hint
    return None


def build_integration_text(
    result: ClassifiedLabResult,
    context_findings: list[ContextFinding],
    trend: Optional[TrendResult],
    context_tags: list[str],
    lab_defs: dict[str, LabDefinition],
) -> str:
    """Build the per-card 'how does this fit the bigger picture' sentence.

    Combines (when relevant) an active cross-test finding, a meaningful
    trend, and context-tag signals -- personalized per test so related
    cards describe a shared finding from their own angle rather than
    repeating identical text. Falls back to a generic sentence when none
    apply.
    """
    snippets: list[str] = []

    for finding in context_findings:
        if result.test_key in finding.matched_tests:
            other_keys = [k for k in finding.matched_tests if k != result.test_key]
            other_names = " ו".join(lab_defs[k].name_he for k in other_keys if k in lab_defs)
            snippets.append(f"מאחר שגם {other_names} מציג/ה ממצא בכיוון דומה, מומלץ לבחון את הממצאים יחד ולא כל אחד בנפרד.")

    if trend is not None and trend.direction in ("increased", "decreased"):
        snippets.append(f"בהשוואה לבדיקה הקודמת הערך {TREND_TEXT_SHORT[trend.direction]}, מה שיכול לתת הקשר נוסף מעבר לערך הבודד.")

    tag_hint = _context_tag_hint(result.test_key, context_tags)
    if tag_hint:
        snippets.append(tag_hint)

    if not snippets:
        snippets.append("כרגע אין ממצאים נוספים או הקשר ידוע המשתלבים ישירות עם תוצאה זו, אך המשמעות הכוללת תמיד תלויה בתמונה הרפואית המלאה ובשיחה עם הרופא/ה.")

    return " ".join(snippets)


def generate_explanation(
    result: ClassifiedLabResult,
    lab_def: LabDefinition,
    trend: Optional[TrendResult],
    context_findings: list[ContextFinding],
    context_tags: list[str],
    lab_defs: dict[str, LabDefinition],
) -> dict:
    """Build the full non-diagnostic explanation block for one classified
    result. Never states a diagnosis; every text field passes through the
    safety layer before being returned.
    """
    possible_reasons: list[str] = []
    if result.status in ("borderline", "abnormal") and result.direction in ("low", "high"):
        possible_reasons = lab_def.possible_reasons.get(result.direction, []) or []

    urgency_key = "borderline" if result.status == "borderline" else "abnormal"
    urgency_text = lab_def.urgency.get(urgency_key, "מומלץ לדון בתוצאה עם רופא/ת המשפחה.")

    return {
        "test_key": result.test_key,
        "name_he": result.name_he,
        "abbreviation": result.abbreviation,
        "value": result.value,
        "unit": result.unit,
        "status": result.status,
        "direction": result.direction,
        "summary": enforce_safe_text(_summary_sentence(result)),
        "what_it_measures": lab_def.what_it_measures,
        "possible_reasons": possible_reasons,
        "integration_text": enforce_safe_text(build_integration_text(result, context_findings, trend, context_tags, lab_defs)),
        "urgency_text": enforce_safe_text(urgency_text),
        "reference_text": result.reference_text,
        "trend": trend,
        "previous_value": result.previous_value,
    }


def generate_explanations(
    classified_ordered: list[ClassifiedLabResult],
    lab_defs: dict[str, LabDefinition],
    trends: dict[str, TrendResult],
    context_findings: list[ContextFinding],
    context_tags: list[str],
) -> list[dict]:
    """Build explanation blocks for every non-normal result. Callers pass
    results already in the desired display order (see analytics.py /
    prioritize_findings) so this module never re-decides ordering.
    """
    flagged = [r for r in classified_ordered if r.status in ("borderline", "abnormal")]
    return [
        generate_explanation(r, lab_defs[r.test_key], trends.get(r.test_key), context_findings, context_tags, lab_defs)
        for r in flagged
        if r.test_key in lab_defs
    ]
