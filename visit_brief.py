"""
visit_brief.py
----------------
The Visit Brief generator: a deterministic re-assembly of output already
produced by classifier.py, analytics.py, context_engine.py, and
question_engine.py into a single "ready for my appointment" summary. It
consumes a PatientAnalysis and produces a VisitBrief -- no scenario-specific
hard-coded text, no new LLM call, and no separate question logic (it reuses
question_engine.py directly). Works identically for synthetic scenarios and
manual input, since both paths produce the same PatientAnalysis shape.
"""

from __future__ import annotations

import pandas as pd

from models import ContextFinding, PatientAnalysis, TrendResult, VisitBrief
from safety import enforce_safe_texts

VISIT_BRIEF_CHECKLIST = [
    "בדיקות קודמות (לצורך השוואה)",
    "רשימת תרופות ותוספים בשימוש",
    "מידע על תסמינים רלוונטיים, אם קיימים",
]


def _key_findings(df: pd.DataFrame) -> list[str]:
    """מה בלט בתוצאות -- non-normal findings in severity order."""
    if df.empty:
        return []
    flagged = df[df["status"] != "normal"]
    labels = {"normal": "תקין", "borderline": "גבולי", "abnormal": "חריג"}
    return [f"{row['display_name']} ({labels.get(row['status'], row['status'])})" for _, row in flagged.iterrows()]


def _relevant_trends(analysis: PatientAnalysis, ordered_test_keys: list[str]) -> list[TrendResult]:
    """מגמות חשובות -- meaningful trends only, in display order."""
    return [analysis.trends[k] for k in ordered_test_keys if k in analysis.trends and analysis.trends[k].direction in ("increased", "decreased")]


def _prioritized_questions(analysis: PatientAnalysis, ordered_test_keys: list[str], context_findings: list[ContextFinding], max_questions: int = 5) -> list[str]:
    """3-5 שאלות לרופא/ה -- combination questions first (broadest
    relevance), then individual, deduplicated, capped. Never padded with
    invented questions if fewer than 3 genuinely apply.
    """
    seen: set[str] = set()
    ordered: list[str] = []

    combo_test_keys = {k for finding in context_findings for k in finding.matched_tests}
    for finding in context_findings:
        for q in analysis.questions_by_test.get(finding.matched_tests[0], []):
            if q not in seen:
                seen.add(q)
                ordered.append(q)

    for test_key in ordered_test_keys:
        if test_key in combo_test_keys:
            continue
        for q in analysis.questions_by_test.get(test_key, []):
            if q not in seen:
                seen.add(q)
                ordered.append(q)

    return enforce_safe_texts(ordered[:max_questions])


def generate_visit_brief(analysis: PatientAnalysis, df: pd.DataFrame, ordered_test_keys: list[str]) -> VisitBrief:
    """Build the Visit Brief from an already-computed PatientAnalysis plus
    the results DataFrame and display order (both produced upstream by
    analytics.py) -- this function does not re-run classification, trend,
    context, or question logic; it only reassembles their outputs.
    """
    return VisitBrief(
        key_findings=_key_findings(df),
        combinations=sorted(analysis.context_findings, key=lambda f: f.priority),
        trends=_relevant_trends(analysis, ordered_test_keys),
        questions=_prioritized_questions(analysis, ordered_test_keys, analysis.context_findings),
        checklist=list(VISIT_BRIEF_CHECKLIST),
    )
