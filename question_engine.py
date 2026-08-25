"""
question_engine.py
--------------------
A deterministic, personalized physician-question engine.

Questions are influenced by test, direction, classification, trend,
combination findings, and context tags -- never generated freely at
runtime; every question shown to a patient comes from a reviewed template
in lab_tests.json or context_engine.py. This module ranks (combination
questions first, as the broadest-relevance signal, then trend-aware, then
general) and deduplicates before returning results, and is the single
engine shared by both result cards (via generate_questions) and the visit
brief (visit_brief.py imports and reuses this module directly -- there is
only one question system).

Every returned question passes through safety.enforce_safe_text().
"""

from __future__ import annotations

from typing import Optional

from context_engine import combination_questions_for_rule, evaluate_combinations
from models import ClassifiedLabResult, ContextFinding, LabDefinition, TrendResult
from safety import enforce_safe_texts

# The direction of change that represents a potential worsening for each
# trend-tracked test (used only to decide whether to add a trend-aware
# physician question -- never to imply causality or diagnose anything).
TREND_CONCERN_DIRECTION: dict[str, str] = {
    "hba1c": "increased",
    "ldl": "increased",
    "hemoglobin": "decreased",
    "ferritin": "decreased",
    "crp": "increased",
}

TREND_QUESTIONS: dict[str, str] = {
    "hba1c": "האם השינוי לעומת הבדיקה הקודמת משנה את תדירות המעקב המומלצת?",
    "ldl": "האם המגמה לעומת הבדיקה הקודמת משנה את היעד או קצב המעקב המומלצים?",
    "hemoglobin": "האם המגמה לעומת הבדיקה הקודמת מצריכה בירור נוסף מעבר לערך הבודד?",
    "ferritin": "האם המגמה לעומת הבדיקה הקודמת מצריכה מעקב צמוד יותר?",
    "crp": "האם השינוי לעומת הבדיקה הקודמת משנה את מידת הדחיפות לפנייה לרופא/ה?",
}


def trend_aware_question(test_key: str, trend_direction: Optional[str]) -> Optional[str]:
    """Return an extra physician question when the trend moves in the
    test's predefined 'worsening' direction, or None otherwise.
    """
    if trend_direction not in ("increased", "decreased"):
        return None
    if TREND_CONCERN_DIRECTION.get(test_key) != trend_direction:
        return None
    return TREND_QUESTIONS.get(test_key)


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def questions_for_single_result(
    result: ClassifiedLabResult,
    lab_def: LabDefinition,
    context_tags: list[str],
    trend_direction: Optional[str],
) -> list[str]:
    """Question list for one flagged test that is NOT part of an active
    combination: the context-tag-specific variant if one applies, otherwise
    the general template, plus a trend-aware question when relevant.
    """
    templates = lab_def.questions
    variant_key = next((tag for tag in context_tags if tag in templates), None)
    base = list(templates.get(variant_key, templates.get("general", [])))

    extra = trend_aware_question(result.test_key, trend_direction)
    if extra:
        base.append(extra)

    return enforce_safe_texts(_dedupe(base))


def generate_questions(
    classified: list[ClassifiedLabResult],
    lab_defs: dict[str, LabDefinition],
    trends: dict[str, TrendResult],
    context_tags: Optional[list[str]] = None,
    context_findings: Optional[list[ContextFinding]] = None,
) -> dict[str, list[str]]:
    """Map test_key -> ranked, deduplicated question list for every flagged
    result. Tests inside an active combination share that combination's
    question set (plus a trend-aware question, if relevant) instead of
    their individual list -- there is one shared engine, not two parallel
    systems, so result cards and the visit brief always agree.
    """
    context_tags = context_tags or []
    context_findings = context_findings if context_findings is not None else evaluate_combinations(classified)

    used_keys: set[str] = set()
    by_test: dict[str, list[str]] = {}

    for finding in context_findings:
        combo_questions = combination_questions_for_rule(finding.rule_id)
        for test_key in finding.matched_tests:
            trend = trends.get(test_key)
            trend_direction = trend.direction if trend else None
            extra = trend_aware_question(test_key, trend_direction)
            questions = list(combo_questions)
            if extra:
                questions.append(extra)
            by_test[test_key] = enforce_safe_texts(_dedupe(questions))
            used_keys.add(test_key)

    for result in classified:
        if result.status not in ("borderline", "abnormal"):
            continue
        if result.test_key in used_keys or result.test_key not in lab_defs:
            continue
        trend = trends.get(result.test_key)
        trend_direction = trend.direction if trend else None
        by_test[result.test_key] = questions_for_single_result(result, lab_defs[result.test_key], context_tags, trend_direction)

    return by_test
