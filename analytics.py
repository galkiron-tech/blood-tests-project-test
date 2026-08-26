"""
analytics.py
-------------
Two related responsibilities:

1. Pandas result pipeline -- turns classified results into a DataFrame that
   is the single source of truth for severity ordering, status counts, and
   the results table. Nothing here builds a DataFrame and then ignores it:
   every downstream consumer (summary, table, card ordering) reads from it.

2. Trend engine -- deterministic previous-vs-current comparison, and a
   Plotly figure builder for the compact two-point trend visualization.
   Building the figure (pure data -> plotly.graph_objects.Figure) is kept
   here, in the analytics layer; actually calling st.plotly_chart(...) to
   display it is a presentation concern that belongs to ui.py.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from models import ClassifiedLabResult, TrendResult
from safety import enforce_safe_text

STATUS_PRIORITY = {"abnormal": 0, "borderline": 1, "normal": 2}  # abnormal first

RESULT_COLUMNS = [
    "test_key", "display_name", "abbreviation", "value", "unit",
    "reference_range", "status", "direction", "previous_value", "trend",
]

TREND_ARROWS = {"increased": "↑", "decreased": "↓", "stable": "→", "unavailable": ""}
TREND_TEXT_HE = {
    "increased": "עלה לעומת הבדיקה הקודמת",
    "decreased": "ירד לעומת הבדיקה הקודמת",
    "stable": "ללא שינוי לעומת הבדיקה הקודמת",
    "unavailable": "אין נתון קודם להשוואה",
}


# ---------------------------------------------------------------------------
# Trend engine
# ---------------------------------------------------------------------------

def analyze_trend(test_key: str, current_value: float, previous_value: Optional[float], unit: str = "", display_name: str = "") -> TrendResult:
    """Deterministic previous-vs-current comparison for one test.

    Never implies why a value changed -- only reports numeric direction and
    magnitude. Returns a validated TrendResult; direction is one of
    'increased' / 'decreased' / 'stable' / 'unavailable'.
    """
    if previous_value is None:
        return TrendResult(test_key=test_key, display_name=display_name, previous_value=None, current_value=current_value, direction="unavailable", unit=unit)

    absolute_change = round(current_value - previous_value, 4)
    percent_change = round((absolute_change / previous_value) * 100, 1) if previous_value != 0 else None

    if current_value > previous_value:
        direction = "increased"
    elif current_value < previous_value:
        direction = "decreased"
    else:
        direction = "stable"

    return TrendResult(
        test_key=test_key,
        display_name=display_name,
        previous_value=previous_value,
        current_value=current_value,
        absolute_change=absolute_change,
        percent_change=percent_change,
        direction=direction,
        unit=unit,
    )


def analyze_trends(classified: list[ClassifiedLabResult]) -> dict[str, TrendResult]:
    """Build a TrendResult for every classified result that has a previous
    value, keyed by test_key.
    """
    trends: dict[str, TrendResult] = {}
    for r in classified:
        trend = analyze_trend(r.test_key, r.value, r.previous_value, unit=r.unit, display_name=r.name_he)
        if trend.direction != "unavailable":
            trends[r.test_key] = trend
    return trends


def build_trend_chart(trend: TrendResult, display_name: str) -> go.Figure:
    """Build a compact, non-decorative Plotly figure: two points (previous
    -> current) joined by a minimal line, clearly labeled. No dashboard
    styling, no extra chart chrome -- this exists purely because seeing the
    two values plotted helps patient comprehension of a change over a
    single number.
    """
    x = ["בדיקה קודמת", "בדיקה נוכחית"]
    y = [trend.previous_value, trend.current_value]

    line_color = "#1E9E96"  # matches the product's teal accent, no traffic-light judgment implied

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers+text",
            line=dict(color=line_color, width=3),
            marker=dict(size=14, color=line_color),
            text=[f"{y[0]} {trend.unit}", f"{y[1]} {trend.unit}"],
            textposition="top center",
            textfont=dict(size=13, color="#1F2D3D"),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=None,
        showlegend=False,
        height=180,
        margin=dict(l=20, r=20, t=20, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, fixedrange=True),
    )
    return fig


# ---------------------------------------------------------------------------
# Pandas result pipeline
# ---------------------------------------------------------------------------

def build_results_dataframe(classified: list[ClassifiedLabResult], trends: Optional[dict[str, TrendResult]] = None) -> pd.DataFrame:
    """Build the structured result table: one row per classified test.

    Columns: test_key, display_name, abbreviation, value, unit,
    reference_range, status, direction, previous_value, trend. Returned
    already sorted abnormal -> borderline -> normal (stable sort) -- this
    sort is the single source of truth for display order used by both the
    results table and the explanation cards.
    """
    trends = trends or {}
    rows = []
    for r in classified:
        trend = trends.get(r.test_key)
        rows.append(
            {
                "test_key": r.test_key,
                "display_name": r.name_he,
                "abbreviation": r.abbreviation,
                "value": r.value,
                "unit": r.unit,
                "reference_range": r.reference_text,
                "status": r.status,
                "direction": r.direction,
                "previous_value": r.previous_value,
                "trend": trend.direction if trend else "unavailable",
                "_status_priority": STATUS_PRIORITY.get(r.status, 99),
            }
        )
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS + ["_status_priority"])
    if not df.empty:
        df = df.sort_values("_status_priority", kind="stable").reset_index(drop=True)
    return df


def calculate_status_metrics(df: pd.DataFrame) -> dict[str, int]:
    """Count results per classification tier using pandas value_counts()."""
    counts = {"normal": 0, "borderline": 0, "abnormal": 0}
    if df.empty:
        return counts
    tallied = df["status"].value_counts()
    for status in counts:
        counts[status] = int(tallied.get(status, 0))
    return counts


def prioritize_findings(df: pd.DataFrame) -> list[str]:
    """Return test_key values in the DataFrame's current (severity) order --
    the single source of truth for card/table ordering elsewhere.
    """
    return [] if df.empty else df["test_key"].tolist()


def build_summary_headline(df: pd.DataFrame, metrics: dict[str, int]) -> str:
    """Turn the results DataFrame and its status metrics into a single,
    non-diagnostic summary sentence. Never claims a normal panel proves
    general health.
    """
    total = len(df)
    non_normal_count = metrics["borderline"] + metrics["abnormal"]

    if total == 0:
        return "לא הוזנו תוצאות בדיקה לניתוח."
    if non_normal_count == 0:
        return "כל הערכים שנבדקו נמצאים בטווחי הייחוס שהוגדרו באב-הטיפוס."

    flagged_df = df[df["status"] != "normal"]
    key_findings = flagged_df["display_name"].tolist()
    prefix = "מרבית התוצאות בטווח התקין. " if metrics["normal"] > non_normal_count else ""

    if non_normal_count == 1:
        row = flagged_df.iloc[0]
        word = "חריגה" if row["status"] == "abnormal" else "גבולית"
        headline = f"{prefix}נמצאה תוצאה אחת {word} שכדאי לדון בה עם רופא/ת המשפחה: {row['display_name']}."
    else:
        names = " ו".join([", ".join(key_findings[:-1]), key_findings[-1]]) if len(key_findings) > 1 else key_findings[0]
        headline = f"{prefix}נמצאו {non_normal_count} תוצאות שכדאי לדון בהן עם רופא/ת המשפחה: {names}."

    return enforce_safe_text(headline)
