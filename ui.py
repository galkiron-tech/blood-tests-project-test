"""
ui.py
------
The Streamlit presentation layer. Every function here receives already
analyzed, structured data (Pydantic models or a Pandas DataFrame) -- this
module never classifies a lab value, decides a threshold, detects a
combination, or generates a physician question. That logic lives in
classifier.py, context_engine.py, and question_engine.py; this module only
renders what those modules already decided.
"""

from __future__ import annotations

import re
import textwrap
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import ContextFinding, PatientAnalysis, TrendResult, VisitBrief

STATUS_LABELS = {"normal": "תקין", "borderline": "גבולי", "abnormal": "חריג"}
STATUS_ICONS = {"normal": "🟢", "borderline": "🟡", "abnormal": "🔴"}

# Matches a bare number ("130", "5.7") or a dash-separated numeric range
# ("4.0–10.0", "4.0-10.0").
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?")


def _isolate_numbers(text: str) -> str:
    """Wrap every numeric token or range in `text` in an explicit LTR bidi
    isolate (<bdi dir="ltr">), so a browser can never visually reorder
    numbers relative to each other or to surrounding Hebrew text.

    WHY THIS EXISTS: verified empirically with a real Unicode Bidi
    Algorithm implementation (python-bidi) that a plain string like
    "טווח: 4.0–10.0" -- a numeric range embedded in Hebrew prose, with no
    special markup -- renders with the two numbers in REVERSED visual
    order ("10.0–4.0"). A single bare number next to Hebrew text does not
    reverse; only two-number sequences (ranges, or two values compared
    side by side) are at risk. <bdi dir="ltr"> is the HTML5 element
    purpose-built for exactly this problem and is supported in all
    evergreen browsers. See FINAL_PATCH_NOTES.md for the full
    investigation and test_medexplain.py for the regression test.
    """
    return _NUMERIC_TOKEN_RE.sub(lambda m: f'<bdi dir="ltr">{m.group(0)}</bdi>', text)


def _safe_value(value, unit: str = "") -> str:
    """Render a single numeric value with a bidi isolate. Safe to use even
    though a single bare number next to Hebrew doesn't reverse on its own
    -- this is defense-in-depth so the pattern is applied consistently
    everywhere a number appears, not just where a second number is nearby.
    """
    unit_part = f" {unit}" if unit else ""
    return f'<bdi dir="ltr">{value}{unit_part}</bdi>'


def _md_html(html: str) -> None:
    """Render a block of HTML via st.markdown, safely.

    BUG THIS PREVENTS: Streamlit's Markdown renderer follows the CommonMark
    spec, under which any line indented 4+ spaces -- or a line containing
    only whitespace -- is treated as a literal *code block* and its content
    is HTML-escaped, regardless of unsafe_allow_html=True. Writing HTML as
    an indented, triple-quoted Python string (indented to match surrounding
    code) triggers exactly this rule; so does a static template with a
    placeholder that is sometimes empty, leaving a whitespace-only line.
    textwrap.dedent + strip guarantees the first character is '<' at
    column 0, so the string is recognized as a genuine HTML block.

    Every call site that builds multi-line HTML in this file goes through
    this helper rather than calling st.markdown(..., unsafe_allow_html=True)
    directly, so this bug class cannot silently reappear. See
    test_medexplain.py for the regression tests that verify this with a
    CommonMark-compliant parser.
    """
    st.markdown(textwrap.dedent(html).strip(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

def inject_css() -> None:
    """Inject the global RTL / healthcare visual identity once per page load."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Heebo:wght@400;600;700;800&family=Assistant:wght@400;500;600;700&display=swap');

        :root {
            --me-bg: #EAF6F6; --me-bg-alt: #DCF1EF; --me-card: #FFFFFF; --me-border: #D9EEEC;
            --me-accent: #1E9E96; --me-accent-dark: #12746E; --me-text: #1F2D3D; --me-text-secondary: #5B6B79;
            --me-shadow: rgba(18, 116, 110, 0.10);
            --me-green-bg: #E5F6EC; --me-green-text: #1E7A46;
            --me-yellow-bg: #FFF6DF; --me-yellow-text: #8A6D1B;
            --me-red-bg: #FDEBEA; --me-red-text: #B3261E;
            --me-problem: #C6564E; --me-problem-bg: #FBEDEC;
            --me-combo-bg: #EFF3FF; --me-combo-border: #C9D6FA; --me-combo-text: #33418C;
        }
        html, body, [class*="css"] { direction: rtl; font-family: 'Assistant', 'Heebo', sans-serif; }
        .stApp { background: linear-gradient(180deg, var(--me-bg) 0%, var(--me-bg-alt) 100%); }
        h1, h2, h3, h4 { font-family: 'Heebo', sans-serif; color: var(--me-text); text-align: right; }
        p, span, div, label, li { text-align: right; }
        section[data-testid="stSidebar"] { background-color: #F4FBFA; border-left: 1px solid var(--me-border); }
        section[data-testid="stSidebar"] * { text-align: right; }

        .me-hero { text-align: center; padding: 1.4rem 1rem 0.6rem 1rem; }
        .me-hero h1 { font-size: 2.05rem; font-weight: 800; color: var(--me-accent-dark); line-height: 1.35; }
        .me-hero p { font-size: 1.05rem; color: var(--me-text-secondary); max-width: 640px; margin: 0.6rem auto 0 auto; text-align: center; }
        .me-app-title { font-family: 'Heebo', sans-serif; font-weight: 800; font-size: 1.55rem; color: var(--me-accent-dark); margin-bottom: 0.1rem; }
        .me-app-subtitle { color: var(--me-text-secondary); font-size: 0.95rem; margin-bottom: 1.2rem; }

        .me-card { background: var(--me-card); border: 1px solid var(--me-border); border-radius: 18px; padding: 1.4rem 1.6rem; margin-bottom: 1.1rem; box-shadow: 0 4px 18px var(--me-shadow); }
        .me-card h4 { margin-top: 0; margin-bottom: 0.6rem; font-size: 1.05rem; color: var(--me-accent-dark); }
        .me-section-label { font-weight: 700; font-size: 0.92rem; color: var(--me-accent-dark); margin-top: 0.9rem; margin-bottom: 0.3rem; }

        .me-badge { display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.25rem 0.75rem; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
        .me-badge-normal { background: var(--me-green-bg); color: var(--me-green-text); }
        .me-badge-borderline { background: var(--me-yellow-bg); color: var(--me-yellow-text); }
        .me-badge-abnormal { background: var(--me-red-bg); color: var(--me-red-text); }
        .me-synthetic-badge { display: inline-block; background: #EFF0FB; color: #4A4FBF; border-radius: 999px; padding: 0.2rem 0.7rem; font-size: 0.8rem; font-weight: 700; margin-inline-start: 0.5rem; }

        .me-disclaimer { background: #FFF9EC; border: 1px solid #F3E3B8; border-radius: 14px; padding: 0.9rem 1.2rem; color: #6B5A22; font-size: 0.88rem; margin-bottom: 1rem; }
        .me-question-item { background: #F4FBFA; border-radius: 12px; padding: 0.55rem 0.9rem; margin-bottom: 0.45rem; color: var(--me-text); font-size: 0.94rem; }

        table.me-results-table { width: 100%; border-collapse: separate; border-spacing: 0 8px; }
        table.me-results-table th { text-align: right; font-size: 0.82rem; color: var(--me-text-secondary); font-weight: 600; padding: 0 0.9rem; }
        table.me-results-table td { background: var(--me-card); padding: 0.85rem 0.9rem; font-size: 0.95rem; color: var(--me-text); border-top: 1px solid var(--me-border); border-bottom: 1px solid var(--me-border); }
        table.me-results-table tr td:first-child { border-radius: 0 14px 14px 0; border-right: 1px solid var(--me-border); }
        table.me-results-table tr td:last-child { border-radius: 14px 0 0 14px; border-left: 1px solid var(--me-border); }

        .me-flow-step { background: var(--me-card); border: 1px solid var(--me-border); border-radius: 14px; padding: 0.7rem 0.9rem; text-align: center; font-weight: 600; color: var(--me-accent-dark); box-shadow: 0 2px 10px var(--me-shadow); font-size: 0.92rem; }
        .me-flow-step-problem { background: var(--me-problem-bg); border: 1px solid #F2C9C5; color: var(--me-problem); }
        .me-flow-arrow { text-align: center; color: var(--me-accent); font-size: 1.3rem; line-height: 1.3rem; }
        .me-flow-arrow-problem { color: var(--me-problem); }

        div[data-testid="stMetric"] { background: var(--me-card); border: 1px solid var(--me-border); border-radius: 16px; padding: 0.8rem 1rem; box-shadow: 0 2px 10px var(--me-shadow); }
        .stButton>button { border-radius: 12px; font-weight: 700; background: var(--me-accent); color: white; border: none; }
        .stButton>button:hover { background: var(--me-accent-dark); color: white; }
        button[kind="secondary"] { background: white !important; color: var(--me-accent-dark) !important; border: 1.5px solid var(--me-accent) !important; }

        .me-attention-header { font-family: 'Heebo', sans-serif; font-weight: 800; font-size: 1.25rem; color: var(--me-text); margin: 1.1rem 0 0.7rem 0; display: flex; align-items: center; gap: 0.5rem; }

        .me-combo-callout { background: var(--me-combo-bg); border: 1.5px solid var(--me-combo-border); border-radius: 16px; padding: 1.1rem 1.4rem; margin-bottom: 1rem; }
        .me-combo-callout h4 { color: var(--me-combo-text); margin-top: 0; margin-bottom: 0.4rem; font-size: 1.0rem; }
        .me-combo-callout p { color: var(--me-combo-text); margin: 0; }
        .me-combo-icon { font-size: 1.1rem; margin-left: 0.3rem; }

        div[data-testid="stExpander"] { background: var(--me-card); border: 1px solid var(--me-border); border-radius: 14px; margin-top: 0.6rem; }

        .me-visit-brief { background: var(--me-card); border: 1.5px solid var(--me-accent); border-radius: 18px; padding: 1.5rem 1.7rem; margin-top: 1.2rem; box-shadow: 0 6px 22px var(--me-shadow); }
        .me-visit-brief h3 { color: var(--me-accent-dark); margin-top: 0; }
        .me-visit-brief-section { margin-top: 1rem; }
        .me-visit-brief-section h5 { font-size: 0.95rem; color: var(--me-accent-dark); margin-bottom: 0.4rem; }

        .me-section-title { font-family: 'Heebo', sans-serif; font-weight: 800; font-size: 1.15rem; color: var(--me-text); margin: 1.3rem 0 0.6rem 0; display: flex; align-items: center; gap: 0.5rem; }

        .me-attention-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 0.8rem; margin-bottom: 0.6rem; }
        .me-attention-chip { background: var(--me-card); border: 1px solid var(--me-border); border-radius: 14px; padding: 0.9rem 1.1rem; box-shadow: 0 2px 10px var(--me-shadow); }
        .me-attention-chip-abnormal { border-inline-start: 4px solid var(--me-red-text); }
        .me-attention-chip-borderline { border-inline-start: 4px solid var(--me-yellow-text); }
        .me-attention-chip-title { font-weight: 700; font-size: 0.98rem; color: var(--me-text); margin-bottom: 0.15rem; }
        .me-attention-chip-value { font-size: 1.15rem; font-weight: 800; color: var(--me-text); margin-bottom: 0.3rem; }
        .me-attention-chip-summary { font-size: 0.86rem; color: var(--me-text-secondary); }

        .me-trend-mini-caption { font-size: 0.85rem; color: var(--me-text-secondary); margin-bottom: 0.2rem; }
        .me-trend-values { font-size: 0.92rem; color: var(--me-text); font-weight: 600; margin-bottom: 0.3rem; }
        .me-print-hint { font-size: 0.82rem; color: var(--me-text-secondary); background: #F4FBFA; border-radius: 10px; padding: 0.5rem 0.9rem; margin: 0.3rem 0 1rem 0; }

        @media print {
            section[data-testid="stSidebar"], .stButton, .me-print-hint, div[data-testid="stExpander"] summary { display: none !important; }
            .stApp { background: white !important; }
            .me-visit-brief { border: none !important; box-shadow: none !important; }
            div[data-testid="stExpander"] { border: none !important; box-shadow: none !important; }
            div[data-testid="stExpander"] > div { display: block !important; }
        }
        .me-trend-card { background: var(--me-card); border: 1px solid var(--me-border); border-radius: 16px; padding: 0.9rem 1.1rem 0.3rem 1.1rem; margin-bottom: 0.9rem; box-shadow: 0 2px 10px var(--me-shadow); }
        .me-trend-card h5 { margin: 0 0 0.2rem 0; font-size: 0.98rem; color: var(--me-accent-dark); }

        .me-questions-preview { background: #F4FBFA; border: 1px solid var(--me-border); border-radius: 16px; padding: 1.1rem 1.4rem; margin: 0.8rem 0 1rem 0; }
        .me-questions-preview h4 { margin-top: 0; margin-bottom: 0.6rem; font-size: 1.0rem; color: var(--me-accent-dark); }

        .me-demo-card { background: var(--me-card); border: 1px solid var(--me-border); border-radius: 18px; padding: 1.3rem 1.4rem; margin-bottom: 0.6rem; box-shadow: 0 4px 18px var(--me-shadow); min-height: 175px; }
        .me-demo-card h4 { margin-top: 0; margin-bottom: 0.4rem; color: var(--me-accent-dark); font-size: 1.05rem; }
        .me-demo-card .me-demo-tag { display: inline-block; background: var(--me-combo-bg); color: var(--me-combo-text); border-radius: 999px; padding: 0.15rem 0.6rem; font-size: 0.76rem; font-weight: 700; margin-bottom: 0.5rem; }
        .me-demo-card p { font-size: 0.88rem; color: var(--me-text-secondary); }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Small building blocks
# ---------------------------------------------------------------------------

def render_status_badge(status: str) -> str:
    """Return (not render directly) the HTML for a status badge, for
    embedding inside a larger card. Kept as a function per the requested
    ui.py surface even though most callers below build the badge inline.
    """
    icon = STATUS_ICONS.get(status, "")
    label = STATUS_LABELS.get(status, status)
    return f'<span class="me-badge me-badge-{status}">{icon} {label}</span>'


def render_app_header(title: str, subtitle: str = "") -> None:
    subtitle_html = f'<div class="me-app-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="me-app-title">{title}</div>{subtitle_html}', unsafe_allow_html=True)


def render_disclaimer(text: str) -> None:
    st.markdown(f'<div class="me-disclaimer">⚠️ {text}</div>', unsafe_allow_html=True)


def render_patient_header(name: str, age: Optional[int], sex_label: str, context: str, is_synthetic: bool) -> None:
    badge = ' <span class="me-synthetic-badge">🧪 תרחיש סינתטי</span>' if is_synthetic else ""
    age_line = f"<p>גיל: {age} &nbsp;|&nbsp; מין: {sex_label}</p>" if age is not None else f"<p>מין: {sex_label}</p>" if sex_label else ""
    _md_html(f"""<div class="me-card">
    <h4>{name}{badge}</h4>
    {age_line}
    <p>{context}</p>
</div>""")


# ---------------------------------------------------------------------------
# Summary + metrics
# ---------------------------------------------------------------------------

def render_summary(headline: str) -> None:
    st.markdown(f'<div class="me-card"><h4>סיכום אישי</h4><p>{headline}</p></div>', unsafe_allow_html=True)


def render_metrics(status_metrics: dict[str, int]) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("🟢 תקינים", status_metrics.get("normal", 0))
    c2.metric("🟡 גבוליים", status_metrics.get("borderline", 0))
    c3.metric("🔴 חריגים", status_metrics.get("abnormal", 0))


# ---------------------------------------------------------------------------
# Results table (from the analytics DataFrame)
# ---------------------------------------------------------------------------

def render_results_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("לא הוזנו תוצאות בדיקה להצגה.")
        return
    rows_html = ""
    for _, row in df.iterrows():
        badge = render_status_badge(row["status"])
        trend_html = ""
        if row["trend"] == "increased":
            trend_html = '<span style="font-size:0.82rem; color:var(--me-text-secondary); margin-right:0.4rem;">↑ עלה</span>'
        elif row["trend"] == "decreased":
            trend_html = '<span style="font-size:0.82rem; color:var(--me-text-secondary); margin-right:0.4rem;">↓ ירד</span>'
        rows_html += (
            f"<tr><td>{row['display_name']} ({row['abbreviation']})</td>"
            f"<td>{_safe_value(row['value'])}{trend_html}</td><td>{row['unit']}</td><td>{_isolate_numbers(row['reference_range'])}</td>"
            f"<td>{badge}</td></tr>"
        )
    st.markdown(
        f'<table class="me-results-table"><thead><tr><th>בדיקה</th><th>תוצאה</th><th>יחידות</th><th>טווח ייחוס</th><th>סטטוס</th></tr></thead><tbody>{rows_html}</tbody></table>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Context findings ("התמונה הכוללת")
# ---------------------------------------------------------------------------

def render_context_findings(findings: list[ContextFinding]) -> None:
    if not findings:
        return
    st.markdown('<div class="me-attention-header">🧩 התמונה הכוללת</div>', unsafe_allow_html=True)
    for finding in findings:
        _md_html(f"""<div class="me-combo-callout">
    <h4><span class="me-combo-icon">🔗</span>{finding.headline}</h4>
    <p>{finding.patient_message}</p>
</div>""")


# ---------------------------------------------------------------------------
# Trend chart (Plotly)
# ---------------------------------------------------------------------------

def render_trend_chart(fig: go.Figure) -> None:
    """Display an already-built Plotly figure (see analytics.build_trend_chart).
    This function owns only the Streamlit call; figure construction is an
    analytics-layer responsibility.
    """
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Explanation cards
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# "מה דורש תשומת לב" -- compact, scannable attention strip
# ---------------------------------------------------------------------------

def render_attention_strip(explanations: list[dict]) -> None:
    """A fast, scannable grid of compact chips -- one per non-normal
    finding: name, value+unit, status color bar, and the one-sentence
    summary only. No detail, no questions here; that lives further down in
    the full "תוצאות מפורטות" cards. This is the "what needs attention at
    a glance" layer of the dashboard hierarchy.
    """
    if not explanations:
        return
    st.markdown('<div class="me-section-title">🔎 מה דורש תשומת לב</div>', unsafe_allow_html=True)
    chips = []
    for e in explanations:
        chips.append(
            f"""<div class="me-attention-chip me-attention-chip-{e['status']}">
    <div class="me-attention-chip-title">{e['name_he']} ({e['abbreviation']})</div>
    <div class="me-attention-chip-value">{e['value']} {e['unit']}</div>
    <div class="me-attention-chip-summary">{e['summary']}</div>
</div>"""
        )
    _md_html(f'<div class="me-attention-grid">{"".join(chips)}</div>')


def render_normal_results(df: pd.DataFrame) -> None:
    """Normal results are visually secondary: a single collapsed expander,
    not cards competing for attention with what actually needs discussion.
    When every tested result is normal, adds an explicit note that a
    normal panel doesn't establish overall health -- the summary headline
    already avoids overclaiming by omission, but stating the limitation
    directly is clearer for a patient reading quickly.
    """
    if df.empty:
        return
    normal_df = df[df["status"] == "normal"]
    if normal_df.empty:
        return
    with st.expander(f"תוצאות תקינות ({len(normal_df)})"):
        items = "".join(f"<li>{row['display_name']} ({row['abbreviation']}): {_safe_value(row['value'], row['unit'])}</li>" for _, row in normal_df.iterrows())
        st.markdown(f"<ul>{items}</ul>", unsafe_allow_html=True)
        if len(normal_df) == len(df):
            st.caption("תוצאות תקינות בבדיקות שנבדקו אינן מהוות אישור לבריאות כללית — הן משקפות רק את מה שנבדק בפועל.")


# ---------------------------------------------------------------------------
# Dedicated trends dashboard
# ---------------------------------------------------------------------------

def render_trends_section(trend_items: list[tuple[str, TrendResult, go.Figure]]) -> None:
    """A dedicated, visually distinct trend dashboard -- explicit previous
    vs. current value text plus a compact Plotly chart per trending test,
    shown together rather than buried one-at-a-time inside individual
    result cards.

    The previous/current values are shown as plain, explicitly-labeled
    text (not a symbol or arrow placed between the two numbers) and each
    number is individually bidi-isolated -- see _isolate_numbers()'s
    docstring for why: two numbers placed side by side in RTL Hebrew
    prose can visually reorder in a real browser.
    """
    if not trend_items:
        return
    trend_labels = {"increased": "מגמת עלייה לעומת הבדיקה הקודמת", "decreased": "מגמת ירידה לעומת הבדיקה הקודמת", "stable": "ללא שינוי לעומת הבדיקה הקודמת"}
    st.markdown('<div class="me-section-title">📈 מגמות</div>', unsafe_allow_html=True)
    cols = st.columns(2) if len(trend_items) > 1 else [st.container()]
    for i, (display_name, trend, fig) in enumerate(trend_items):
        with cols[i % len(cols)]:
            _md_html(f"""<div class="me-trend-card"><h5>{display_name}</h5>
<div class="me-trend-values">בדיקה קודמת: {_safe_value(trend.previous_value, trend.unit)} &nbsp;|&nbsp; בדיקה נוכחית: {_safe_value(trend.current_value, trend.unit)}</div>
<div class="me-trend-mini-caption">{trend_labels.get(trend.direction, "")}</div>""")
            render_trend_chart(fig)
            st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Explanation cards ("תוצאות מפורטות")
# ---------------------------------------------------------------------------

_DIRECTION_EXPLAIN = {"low": "נמוך מהטווח שהוגדר", "high": "גבוה מהטווח שהוגדר", "normal": "בתוך הטווח שהוגדר"}


def render_explanation_card(explanation: dict, questions: list[str]) -> None:
    """Render one detailed explanation card with progressive disclosure:
    primary content is always visible; "what does this measure" / "what
    can affect the value" / "why was this flagged" live inside collapsed
    expanders. The trend chart is intentionally NOT embedded here -- it
    has its own dedicated dashboard section (render_trends_section) higher
    up the page hierarchy.

    Built by joining a list of HTML fragments rather than a single static
    f-string template with an embedded placeholder -- a static template
    would leave a whitespace-only line whenever a placeholder is empty,
    which CommonMark treats as a blank line and terminates the HTML block
    early. See _md_html()'s docstring.
    """
    badge = render_status_badge(explanation["status"])

    parts = [
        '<div class="me-card">',
        f'<h4>{explanation["name_he"]} ({explanation["abbreviation"]}) &nbsp;{badge}</h4>',
        f'<p style="font-size:1.1rem; font-weight:700; margin:0.2rem 0;">{_safe_value(explanation["value"], explanation["unit"])}</p>',
        '<div class="me-section-label">סיכום קצר</div>',
        f'<p>{explanation["summary"]}</p>',
        '<div class="me-section-label">איך התוצאה משתלבת בתמונה הכוללת?</div>',
        f'<p>{explanation["integration_text"]}</p>',
        '<div class="me-section-label">מתי כדאי לדבר עם הרופא?</div>',
        f'<p>{explanation["urgency_text"]}</p>',
        '<div class="me-section-label">מה כדאי לשאול את הרופא?</div>',
        "".join(f'<div class="me-question-item">🩺 {q}</div>' for q in questions),
        "</div>",
    ]
    _md_html("".join(parts))

    with st.expander("🔍 למה התוצאה סומנה?"):
        status_label = STATUS_LABELS.get(explanation["status"], explanation["status"])
        direction_text = _DIRECTION_EXPLAIN.get(explanation["direction"], "")
        reference_text = explanation.get("reference_text", "")
        _md_html(f"""<p>תוצאה נוכחית: {_safe_value(explanation["value"], explanation["unit"])}</p>
<p>טווח הייחוס שהוגדר באב-הטיפוס: {_isolate_numbers(reference_text)}</p>
<p>לכן הערך מסווג כ<b>{status_label}</b>{" — " + direction_text if direction_text else ""}.</p>""")
        st.caption("הסיווג נקבע באופן דטרמיניסטי מהשוואת הערך לטווח המוגדר — לא על-ידי מודל שפה.")

    with st.expander("מידע נוסף"):
        st.markdown(f"**מה הבדיקה מודדת?**  \n{explanation['what_it_measures']}")
        if explanation["possible_reasons"]:
            reasons_html = "".join(f"<li>{r}</li>" for r in explanation["possible_reasons"])
            st.markdown("**מה יכול להשפיע על הערך?**")
            st.markdown(f"<ul>{reasons_html}</ul>", unsafe_allow_html=True)
        else:
            st.markdown("אין מידע נוסף זמין עבור כיוון סטייה זה באב-הטיפוס.")


# ---------------------------------------------------------------------------
# Physician-questions preview (teaser before the Visit Brief CTA)
# ---------------------------------------------------------------------------

def render_questions_preview(questions: list[str]) -> None:
    """A short, consolidated highlight of the top physician questions --
    a bridge between the per-test detail above and the full Visit Brief
    the CTA below produces.
    """
    if not questions:
        return
    items = "".join(f'<div class="me-question-item">🩺 {q}</div>' for q in questions)
    _md_html(f'<div class="me-questions-preview"><h4>💬 שאלות מרכזיות לרופא</h4>{items}</div>')


# ---------------------------------------------------------------------------
# Featured home-page demos
# ---------------------------------------------------------------------------

def render_demo_card(icon: str, tag: str, title: str, description: str) -> None:
    """The static content half of a featured demo card; the caller places
    a real st.button directly below this in the same column so the whole
    thing reads as one clickable card.
    """
    _md_html(f"""<div class="me-demo-card">
    <span class="me-demo-tag">{tag}</span>
    <h4>{icon} {title}</h4>
    <p>{description}</p>
</div>""")


# ---------------------------------------------------------------------------
# Visit brief
# ---------------------------------------------------------------------------

def render_visit_brief(brief: VisitBrief) -> None:
    trend_labels = {"increased": "עלה", "decreased": "ירד", "stable": "ללא שינוי", "unavailable": ""}

    parts = [
        '<div class="me-visit-brief">'
        '<h3>לקראת הפגישה שלך</h3>'
        '<p class="me-print-hint">💡 ניתן להדפיס תדריך זה באמצעות Ctrl+P (או Cmd+P במק) — התפריט הצדדי והכפתורים לא יודפסו.</p>'
    ]

    parts.append('<div class="me-visit-brief-section"><h5>עיקרי הדברים</h5>')
    if brief.key_findings:
        parts.append("<ul>" + "".join(f"<li>{f}</li>" for f in brief.key_findings) + "</ul>")
    else:
        parts.append("<p>כל התוצאות שנבדקו היו בטווח התקין.</p>")
    parts.append("</div>")

    parts.append('<div class="me-visit-brief-section"><h5>ממצאים שכדאי לשקול יחד</h5>')
    if brief.combinations:
        parts.append("<ul>" + "".join(f"<li><b>{c.headline}:</b> {c.patient_message}</li>" for c in brief.combinations) + "</ul>")
    else:
        parts.append("<p>לא זוהה שילוב ממצאים המצריך התייחסות משותפת בבדיקה הנוכחית.</p>")
    parts.append("</div>")

    parts.append('<div class="me-visit-brief-section"><h5>מגמות</h5>')
    if brief.trends:
        items = "".join(
            f"<li><b>{t.display_name or t.test_key}</b> — "
            f"בדיקה קודמת: {_safe_value(t.previous_value, t.unit)} | "
            f"בדיקה נוכחית: {_safe_value(t.current_value, t.unit)} "
            f"({trend_labels.get(t.direction, '')})</li>"
            for t in brief.trends
        )
        parts.append(f"<ul>{items}</ul>")
    else:
        parts.append("<p>לא הוזנו ערכים קודמים להשוואה.</p>")
    parts.append("</div>")

    parts.append('<div class="me-visit-brief-section"><h5>שאלות מומלצות לרופא/ה</h5>')
    if brief.questions:
        parts.append("<ol>" + "".join(f"<li>{q}</li>" for q in brief.questions) + "</ol>")
    else:
        parts.append("<p>לא נמצאו ממצאים המצריכים שאלות ייעודיות מעבר לשיחה השגרתית.</p>")
    parts.append("</div>")

    parts.append('<div class="me-visit-brief-section"><h5>מידע שכדאי להביא</h5>')
    parts.append("<ul>" + "".join(f"<li>{c}</li>" for c in brief.checklist) + "</ul></div>")

    parts.append("</div>")
    _md_html("".join(parts))


# ---------------------------------------------------------------------------
# Flow diagrams (product-explainer pages, not the architecture)
# ---------------------------------------------------------------------------

def render_flow_diagram(steps: list[str], variant: str = "solution") -> None:
    step_class = "me-flow-step me-flow-step-problem" if variant == "problem" else "me-flow-step"
    arrow_class = "me-flow-arrow me-flow-arrow-problem" if variant == "problem" else "me-flow-arrow"
    for i, step in enumerate(steps):
        st.markdown(f'<div class="{step_class}">{step}</div>', unsafe_allow_html=True)
        if i < len(steps) - 1:
            st.markdown(f'<div class="{arrow_class}">↓</div>', unsafe_allow_html=True)
