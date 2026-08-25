"""
MedExplain AI -- app.py
=========================
מערכת AI להסבר והנגשת תוצאות בדיקות דם למטופלים

This file is the ORCHESTRATOR, not the implementation. Its job:
    - Streamlit page configuration and navigation / session state
    - collecting manual input (guided flow)
    - loading validated configuration (data_loader.py)
    - calling the analysis pipeline (analyze_patient(), below)
    - handing structured results to ui.py for rendering

The actual medical logic lives in dedicated modules:

    models.py             Pydantic data contracts
    data_loader.py         JSON loading + validation (pathlib, cached)
    classifier.py           deterministic rule-based classification
    analytics.py             Pandas result pipeline + trend engine + Plotly
    context_engine.py         cross-test combination rule registry
    explanation_engine.py      patient-facing wording (not classification)
    question_engine.py          ranked, deduplicated physician questions
    safety.py                    patient-facing text safety validation
    visit_brief.py                 the "ready for my appointment" summary
    ui.py                           Streamlit presentation layer only

The product journey this file drives:

    HOME -> ENTER/CHOOSE RESULTS -> ANALYSIS DASHBOARD -> PREPARE FOR DOCTOR

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

import analytics
import context_engine
import explanation_engine
import question_engine
import ui
import visit_brief as visit_brief_module
from classifier import ValidationError, classify_patient_results, validate_lab_value
from data_loader import ConfigurationError, load_lab_definitions, load_scenarios
from models import LabDefinition, PatientAnalysis, PatientInput, RawLabResult, Scenario

PAGES = ["ראשי", "התוצאות שלי", "הכנה לרופא", "אודות ובטיחות"]

TEST_ORDER = ["wbc", "hemoglobin", "ferritin", "hba1c", "ldl", "hdl", "triglycerides", "crp"]
TREND_TEST_KEYS = ["hba1c", "ldl", "hemoglobin", "ferritin", "crp"]

CONTEXT_TAG_OPTIONS = {
    "מחלה ויראלית לאחרונה": "recent_viral_illness",
    "תזונה צמחונית": "vegetarian_diet",
    "היסטוריה משפחתית של מחלות לב": "cardiovascular_family_history",
}

REFERENCE_RANGE_DISCLAIMER = (
    "הטווחים המספריים במערכת זו הם ערכי ייחוס לדוגמה למטרות אב-טיפוס לימודי בלבד. "
    "טווחי הייחוס בפועל משתנים בין מעבדות שונות ותלויים בשיטת המדידה, ואינם תחליף "
    "לפרשנות של רופא/ה."
)

FEATURED_DEMOS = [
    {
        "icon": "🔬",
        "tag": "ממצא יחיד",
        "title": "פריטין נמוך",
        "description": "כיצד המערכת מסווגת ומסבירה ממצא בודד, לפי כללים רפואיים מוגדרים מראש.",
        "scenario_id": "scenario_07",
    },
    {
        "icon": "🧩",
        "tag": "קשר בין בדיקות",
        "title": "פריטין + המוגלובין נמוכים",
        "description": "כיצד המערכת מזהה כשכמה ממצאים קשורים זה לזה, ולא מתייחסת לכל ערך בנפרד.",
        "scenario_id": "scenario_08",
    },
    {
        "icon": "📈",
        "tag": "שינוי לאורך זמן",
        "title": "מגמת HbA1c",
        "description": "כיצד השוואה לבדיקה קודמת משפיעה על ההסבר ועל השאלות לרופא/ה.",
        "scenario_id": "scenario_05",
    },
]

SUCCESS_METRICS = [
    ("בהירות ההסבר", "עד כמה קל היה להבין את משמעות התוצאה מהניסוח שהוצג."),
    ("הבנת המטופל", "האם המטופל/ת יצא/ה עם תמונה נכונה וברורה יותר של הממצא."),
    ("מוכנות לשיחה עם הרופא", "האם המטופל/ת מרגיש/ה שיש לו/ה שאלות ממוקדות לקראת הפגישה."),
    ("שימושיות", "כמה פשוט וברור היה להשתמש בכלי ולמצוא את המידע הרלוונטי."),
    ("הפחתת אי-ודאות", "האם רמת החשש או הבלבול הראשוניים פחתו לאחר קריאת ההסבר."),
    ("זיהוי שאלות מתאימות", "האם השאלות שהוצגו אכן רלוונטיות למצב הספציפי של המטופל/ת."),
]

FEEDBACK_QUESTIONS_CLARITY_OPTIONS = ["כן", "חלקית", "לא"]
FEEDBACK_ANXIETY_OPTIONS = ["כן מאוד", "במידה מסוימת", "לא", "לא רלוונטי"]
FEEDBACK_WOULD_USE_OPTIONS = ["כן", "אולי", "לא"]

SEX_LABELS = {"male": "גבר", "female": "אישה", None: "לא צוין"}


# =============================================================================
# THE ANALYSIS PIPELINE
# =============================================================================

def analyze_patient(
    raw_results: list[RawLabResult],
    patient_input: PatientInput,
    lab_defs: dict[str, LabDefinition],
    patient_label: Optional[str] = None,
    is_synthetic: bool = False,
) -> tuple[PatientAnalysis, pd.DataFrame]:
    """Run the full backend pipeline for one patient and return
    (PatientAnalysis, results_dataframe). This is the one place app.py
    calls into every backend module in sequence -- the detailed logic for
    each step lives in that step's own module.
    """
    classified = classify_patient_results(raw_results, lab_defs, sex=patient_input.sex, age=patient_input.age)
    trends = analytics.analyze_trends(classified)
    df = analytics.build_results_dataframe(classified, trends)
    context_findings = context_engine.evaluate_combinations(classified)
    questions_by_test = question_engine.generate_questions(
        classified, lab_defs, trends, context_tags=patient_input.context_tags, context_findings=context_findings
    )

    analysis = PatientAnalysis(
        classified_results=classified,
        trends=trends,
        context_findings=context_findings,
        questions_by_test=questions_by_test,
        sex=patient_input.sex,
        age=patient_input.age,
        notes=patient_input.notes,
        context_tags=patient_input.context_tags,
        patient_label=patient_label,
        is_synthetic=is_synthetic,
    )
    return analysis, df


def render_dashboard(analysis: PatientAnalysis, df: pd.DataFrame, lab_defs: dict[str, LabDefinition], patient_context: dict) -> None:
    """The analysis dashboard -- the main product screen. Mandatory
    hierarchy: summary -> metrics -> (normal results, secondary/collapsed)
    -> what needs attention (compact) -> big picture -> trends -> detailed
    individual results (progressive disclosure) -> physician questions
    preview -> prepare-for-doctor CTA.
    """
    if df.empty:
        st.info("לא הוזנו תוצאות בדיקה לניתוח. יש להזין לפחות ערך אחד.")
        return

    metrics = analytics.calculate_status_metrics(df)
    ui.render_summary(analytics.build_summary_headline(df, metrics))
    ui.render_metrics(metrics)
    ui.render_normal_results(df)

    ordered_keys = analytics.prioritize_findings(df)
    by_key = {r.test_key: r for r in analysis.classified_results}
    ordered_classified = [by_key[k] for k in ordered_keys if k in by_key]

    explanations = explanation_engine.generate_explanations(
        ordered_classified, lab_defs, analysis.trends, analysis.context_findings, analysis.context_tags
    )

    ui.render_attention_strip(explanations)

    sorted_findings = sorted(analysis.context_findings, key=lambda f: f.priority)
    ui.render_context_findings(sorted_findings)

    trend_items = []
    for key in ordered_keys:
        trend = analysis.trends.get(key)
        if trend is not None and trend.direction in ("increased", "decreased", "stable") and key in lab_defs:
            fig = analytics.build_trend_chart(trend, lab_defs[key].name_he)
            trend_items.append((lab_defs[key].name_he, trend, fig))
    ui.render_trends_section(trend_items)

    if explanations:
        st.markdown('<div class="me-section-title">📋 תוצאות מפורטות</div>', unsafe_allow_html=True)
        for explanation in explanations:
            questions = analysis.questions_by_test.get(explanation["test_key"], [])
            ui.render_explanation_card(explanation, questions)
    else:
        st.success("לא נמצאו ממצאים גבוליים או חריגים הדורשים הסבר נוסף.")

    brief = visit_brief_module.generate_visit_brief(analysis, df, ordered_keys)
    ui.render_questions_preview(brief.questions)

    st.session_state["current_analysis"] = analysis
    st.session_state["current_df"] = df
    st.session_state["current_ordered_keys"] = ordered_keys
    st.session_state["current_brief"] = brief
    st.session_state["current_patient_context"] = patient_context

    st.markdown("")
    if st.button("🗒️ הכינו אותי לשיחה עם הרופא/ה", type="primary", use_container_width=True):
        st.session_state["page"] = "הכנה לרופא"
        st.rerun()

    st.caption("המידע המוצג הוא הסבר כללי בלבד ואינו מהווה אבחנה או המלצה רפואית אישית. לכל שאלה לגבי המשמעות הקלינית של התוצאות יש לפנות לרופא/ת המשפחה.")


# =============================================================================
# PAGE: ראשי (Home)
# =============================================================================

def render_home_page(scenarios: list[Scenario]) -> None:
    st.markdown(
        """
        <div class="me-hero">
            <h1>בדיקות הדם הגיעו. עכשיו אפשר גם להבין אותן.</h1>
            <p>שכבת הסבר חכמה שמתרגמת תוצאות מעבדה לשפה פשוטה, עוזרת להבין מה דורש תשומת לב, ומכינה אותך לשיחה עם הרופא.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_b:
        cta1, cta2 = st.columns(2)
        with cta1:
            if st.button("צפייה בתרחיש לדוגמה", type="primary", use_container_width=True):
                st.session_state["page"] = "התוצאות שלי"
                st.session_state["dashboard_mode"] = "תרחיש הדגמה סינתטי"
                st.rerun()
        with cta2:
            if st.button("הזנת תוצאות ידנית", type="secondary", use_container_width=True):
                st.session_state["page"] = "התוצאות שלי"
                st.session_state["dashboard_mode"] = "הזנה ידנית"
                st.rerun()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="me-card"><h4>🔍 מבינים את התוצאה</h4><p>הסבר פשוט לכל ערך חריג או גבולי, בלי ז׳רגון רפואי מיותר.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="me-card"><h4>🧩 רואים את התמונה הכוללת</h4><p>התייחסות לשילובים בין בדיקות ולמגמות לאורך זמן, לא רק למספר בודד.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="me-card"><h4>🩺 מגיעים מוכנים לרופא</h4><p>שאלות מותאמות למצב הספציפי שלך, ותדריך קצר לקראת הפגישה.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="me-section-title">🎬 ראו את המערכת בפעולה</div>', unsafe_allow_html=True)
    demo_cols = st.columns(3)
    scenario_ids_present = {s.id for s in scenarios}
    for col, demo in zip(demo_cols, FEATURED_DEMOS):
        with col:
            ui.render_demo_card(demo["icon"], demo["tag"], demo["title"], demo["description"])
            disabled = demo["scenario_id"] not in scenario_ids_present
            if st.button("נסו את הדוגמה ←", key=f"demo_{demo['scenario_id']}", use_container_width=True, disabled=disabled):
                st.session_state["page"] = "התוצאות שלי"
                st.session_state["dashboard_mode"] = "תרחיש הדגמה סינתטי"
                st.session_state["preselect_scenario_id"] = demo["scenario_id"]
                st.rerun()

    ui.render_disclaimer(
        "זהו פרויקט גמר אקדמי להדגמה בלבד (Proof of Concept). המערכת אינה מכשיר רפואי, אינה מספקת אבחנה או ייעוץ רפואי, ומבוססת כולה על נתונים סינתטיים. " + REFERENCE_RANGE_DISCLAIMER
    )


# =============================================================================
# PAGE: התוצאות שלי (Results)
# =============================================================================

def render_scenario_mode(lab_defs: dict[str, LabDefinition], scenarios: list[Scenario]) -> None:
    labels = [f"{s.title} — {s.name}" for s in scenarios]

    preselect_id = st.session_state.pop("preselect_scenario_id", None)
    default_index = 0
    if preselect_id:
        for i, s in enumerate(scenarios):
            if s.id == preselect_id:
                default_index = i
                break

    choice = st.selectbox("בחירת תרחיש הדגמה", options=labels, index=default_index)
    scenario = scenarios[labels.index(choice)]

    sex_label = SEX_LABELS.get(scenario.sex, "")
    ui.render_patient_header(scenario.name, scenario.age, sex_label, scenario.context, is_synthetic=True)
    st.caption("מדובר בדמות ובנתונים סינתטיים לחלוטין, שנוצרו לצורך הדגמה בלבד.")

    raw_results = [
        RawLabResult(test_key=k, value=v, previous_value=scenario.previous_values.get(k))
        for k, v in scenario.values.items()
        if k in lab_defs
    ]
    patient_input = PatientInput(age=scenario.age, sex=scenario.sex, notes=scenario.notes, context_tags=scenario.context_tags)
    analysis, df = analyze_patient(raw_results, patient_input, lab_defs, patient_label=scenario.name, is_synthetic=True)

    patient_context = {"name": scenario.name, "age": scenario.age, "sex_label": sex_label, "context": scenario.context, "is_synthetic": True}
    render_dashboard(analysis, df, lab_defs, patient_context)


def render_manual_mode(lab_defs: dict[str, LabDefinition]) -> None:
    """A guided flow: pick which tests to enter first, then see only those
    tests' fields -- not eight blank current-value fields and five blank
    previous-value fields all at once.
    """
    st.markdown('<div class="me-card"><p><b>שלב 1</b> — בחרו אילו בדיקות ברצונכם להזין.</p></div>', unsafe_allow_html=True)

    test_label_to_key = {f"{lab_defs[k].name_he} ({lab_defs[k].abbreviation})": k for k in TEST_ORDER}
    selected_labels = st.multiselect(
        "בחרו אילו בדיקות להזין", options=list(test_label_to_key.keys()), label_visibility="collapsed", placeholder="בחרו בדיקות..."
    )
    selected_keys = [test_label_to_key[label] for label in selected_labels]

    if not selected_keys:
        st.info("בחרו לפחות בדיקה אחת כדי להמשיך.")
        return

    trend_wanted: dict[str, bool] = {}
    trend_eligible = [k for k in selected_keys if k in TREND_TEST_KEYS]
    if trend_eligible:
        st.markdown('<div class="me-card"><p><b>שלב 2</b> — לבדיקות הבאות ניתן להוסיף גם תוצאה קודמת, כדי לראות מגמה.</p></div>', unsafe_allow_html=True)
        for key in trend_eligible:
            trend_wanted[key] = st.checkbox(f"+ הוספת תוצאה קודמת — {lab_defs[key].name_he}", key=f"trend_toggle_{key}")

    with st.form("manual_input_form"):
        st.markdown("##### פרטים ותוצאות")
        col_age, col_sex = st.columns(2)
        with col_age:
            age_raw = st.text_input("גיל (אופציונלי)", value="")
        with col_sex:
            sex_label = st.selectbox("מין (נדרש עבור בדיקות תלויות מין)", options=["לא צוין", "אישה", "גבר"])

        raw_values: dict[str, str] = {}
        raw_previous: dict[str, str] = {}

        for key in selected_keys:
            lab_def = lab_defs[key]
            label = f"{lab_def.name_he} ({lab_def.abbreviation}) — {lab_def.unit}"
            if trend_wanted.get(key):
                c1, c2 = st.columns(2)
                with c1:
                    raw_values[key] = st.text_input(f"תוצאה נוכחית — {label}", value="", key=f"cur_{key}")
                with c2:
                    raw_previous[key] = st.text_input("תוצאה קודמת", value="", key=f"prev_{key}")
            else:
                raw_values[key] = st.text_input(label, value="", key=f"cur_{key}")

        notes = st.text_area("הערות רלוונטיות (אופציונלי)", value="")
        tag_labels = st.multiselect("הקשר קליני רלוונטי (אופציונלי)", options=list(CONTEXT_TAG_OPTIONS.keys()))
        submitted = st.form_submit_button("נתח תוצאות", type="primary")

    if not submitted:
        return

    sex_map = {"אישה": "female", "גבר": "male", "לא צוין": None}
    sex = sex_map[sex_label]
    context_tags = [CONTEXT_TAG_OPTIONS[label] for label in tag_labels]

    age: Optional[int] = None
    if age_raw.strip():
        try:
            age = int(float(age_raw.strip()))
        except ValueError:
            st.error("הגיל שהוזן אינו תקין. נא להזין מספר בלבד.")
            return

    raw_results: list[RawLabResult] = []
    errors: list[str] = []

    for key in selected_keys:
        raw = raw_values.get(key, "").strip()
        if not raw:
            continue
        try:
            value = validate_lab_value(key, raw, lab_defs)
        except ValidationError as exc:
            errors.append(f"{lab_defs[key].name_he}: {exc}")
            continue

        previous_value = None
        if trend_wanted.get(key):
            raw_prev = raw_previous.get(key, "").strip()
            if raw_prev:
                try:
                    previous_value = validate_lab_value(key, raw_prev, lab_defs)
                except ValidationError as exc:
                    errors.append(f"{lab_defs[key].name_he} (תוצאה קודמת): {exc}")

        raw_results.append(RawLabResult(test_key=key, value=value, previous_value=previous_value))

    for err in errors:
        st.error(err)

    if not raw_results and not errors:
        st.warning("לא הוזן אף ערך בדיקה. נא להזין לפחות בדיקה אחת.")
        return

    if raw_results:
        patient_input = PatientInput(age=age, sex=sex, notes=notes or None, context_tags=context_tags)
        analysis, df = analyze_patient(raw_results, patient_input, lab_defs, patient_label=None, is_synthetic=False)
        patient_context = {"name": "הזנה ידנית", "age": age, "sex_label": SEX_LABELS.get(sex, ""), "context": "תוצאות שהוזנו ידנית על-ידך.", "is_synthetic": False}
        render_dashboard(analysis, df, lab_defs, patient_context)


def render_results_page(lab_defs: dict[str, LabDefinition], scenarios: list[Scenario]) -> None:
    ui.render_app_header("התוצאות שלי", "בחרו תרחיש הדגמה, או הזינו ערכים באופן ידני")

    default_mode = st.session_state.get("dashboard_mode", "תרחיש הדגמה סינתטי")
    options = ["תרחיש הדגמה סינתטי", "הזנה ידנית"]
    mode = st.radio("אופן השימוש", options=options, index=options.index(default_mode), horizontal=True, label_visibility="collapsed")
    st.session_state["dashboard_mode"] = mode

    if mode == "תרחיש הדגמה סינתטי":
        render_scenario_mode(lab_defs, scenarios)
    else:
        render_manual_mode(lab_defs)


# =============================================================================
# PAGE: הכנה לרופא (Prepare for Doctor / Visit Brief)
# =============================================================================

def render_prepare_for_doctor_page() -> None:
    ui.render_app_header("הכנה לרופא", "תדריך אישי לקראת הפגישה, מבוסס על הניתוח האחרון שביצעת")

    brief = st.session_state.get("current_brief")
    context = st.session_state.get("current_patient_context")

    if not brief:
        st.info("עדיין לא בוצע ניתוח תוצאות בהפעלה הנוכחית. יש לנתח תוצאות תחילה כדי לקבל תדריך אישי.")
        if st.button("מעבר לניתוח תוצאות", type="primary"):
            st.session_state["page"] = "התוצאות שלי"
            st.rerun()
        return

    if context:
        ui.render_patient_header(context.get("name", ""), context.get("age"), context.get("sex_label", ""), context.get("context", ""), context.get("is_synthetic", False))

    ui.render_visit_brief(brief)


# =============================================================================
# PAGE: אודות ובטיחות (About & Safety)
# =============================================================================

def render_about_safety_page() -> None:
    ui.render_app_header("אודות ובטיחות", "מה המערכת עושה, מה היא לא עושה, ולמה זה חשוב")

    with st.expander("מה המערכת עושה, ומה היא לא עושה", expanded=True):
        st.markdown(
            """
            MedExplain AI מסביר תוצאות בדיקות דם בשפה פשוטה, מזהה קשרים בין בדיקות ומגמות
            לאורך זמן, ומכין שאלות ותדריך אישי לקראת השיחה עם הרופא/ה.

            **המערכת אינה** קובעת אבחנה רפואית, אינה ממליצה על טיפול או תרופה, ואינה
            מחליפה את הרופא/ה כסמכות הקלינית הבלעדית — הרופא/ה נותר/ת תמיד הצעד הבא.
            """
        )

    with st.expander("למה זה חשוב"):
        st.markdown(
            """
            תוצאה חריגה ללא הסבר מובילה לרוב לחיפוש עצמאי ברשת, לבלבול ולחרדה מיותרת,
            ולעיתים לשיחה רפואית פחות ממוקדת. המטרה כאן היא לקצר את הפער בין קבלת
            התוצאה להבנתה, כדי שהשיחה עם הרופא/ה תהיה ממוקדת יותר — לא כדי להחליף אותה.
            """
        )

    with st.expander("למה לא כלי AI כללי כמו ChatGPT?"):
        st.markdown(
            """
            בכלי AI כללי המטופל מזין מידע רפואי אישי ידנית, מקבל תשובה פתוחה שעשויה
            להשתנות מפעם לפעם, וללא חיבור למבנה קבוע של נתוני מעבדה. הגישה כאן מבוססת
            על נתונים מובנים, סיווג דטרמיניסטי (לא תלוי מודל שפה), וגבולות בטיחות
            מפורשים — קונספט שיכול להשתלב בעתיד בתוך מערכת בריאות, ולא טענה לאבטחה
            עדיפה על פני כלים כלליים.
            """
        )

    st.markdown('<div class="me-section-title">🛡️ בטיחות ופרטיות</div>', unsafe_allow_html=True)
    cards = [
        ("🚫 לא מאבחנת", "המערכת אינה קובעת אבחנה רפואית מכל סוג."),
        ("💊 לא ממליצה על טיפול", "אין המלצות על תרופות, מינונים או טיפולים."),
        ("👩‍⚕️ לא מחליפה רופא", "הרופא/ה נותר/ת הסמכות הקלינית הבלעדית."),
        ("📏 טווחי הייחוס משתנים", "הערכים המוצגים הם לדוגמה בלבד, ומשתנים בין מעבדות."),
        ("🧪 נתונים סינתטיים בלבד", "כל התרחישים והשמות באפליקציה בדויים לחלוטין."),
        ("✅ נדרשת ולידציה קלינית", "התוכן הרפואי טרם אושר על-ידי גורם רפואי מוסמך."),
    ]
    cols = st.columns(3)
    for i, (title, text) in enumerate(cards):
        with cols[i % 3]:
            st.markdown(f'<div class="me-card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)

    with st.expander("פרטיות ודרישות עתידיות לפריסה אמיתית"):
        st.markdown(
            """
            **מצב נוכחי:** נתונים סינתטיים בלבד, אין חיבור לתיק רפואי אמיתי (EHR), ואין
            שליחת מידע רפואי לשירות AI חיצוני בזמן ריצת האפליקציה.

            **פריסה עתידית בקופת חולים תדרוש** (טרם מיושם כאן): אימות משתמשים, הרשאות
            מבוססות תפקיד, הצפנה בתעבורה ובמנוחה, ניהול סודות מאובטח, לוגים לבקרה
            וניטור, צמצום מידע מזהה, ולידציה קלינית פורמלית וסקירת אבטחה, ועמידה
            בדרישות הפרטיות והרגולציה הרפואית בישראל.
            """
        )

    st.divider()
    with st.expander("💬 משוב"):
        render_feedback_form()


def render_feedback_form() -> None:
    with st.form("feedback_form"):
        clarity = st.slider("עד כמה ההסבר היה ברור?", 1, 5, 3)
        helpfulness = st.slider("האם ההסבר עזר לך להבין את משמעות התוצאה?", 1, 5, 3)
        questions_clarity = st.radio("האם ברור לך יותר מה כדאי לשאול את הרופא?", FEEDBACK_QUESTIONS_CLARITY_OPTIONS, horizontal=True)
        anxiety = st.radio("האם ההסבר הפחית את רמת החשש שלך?", FEEDBACK_ANXIETY_OPTIONS, horizontal=True)
        would_use = st.radio("האם היית משתמש/ת בכלי כזה באפליקציית קופת החולים?", FEEDBACK_WOULD_USE_OPTIONS, horizontal=True)
        free_text = st.text_area("מה עדיין לא היה ברור?", value="")
        submitted = st.form_submit_button("שליחת משוב", type="primary")

    if submitted:
        if "feedback_log" not in st.session_state:
            st.session_state["feedback_log"] = []
        st.session_state["feedback_log"].append(
            {"clarity": clarity, "helpfulness": helpfulness, "questions_clarity": questions_clarity, "anxiety": anxiety, "would_use": would_use, "free_text": free_text}
        )
        st.success("תודה. המשוב נשמר במסגרת ההדגמה.")
        st.caption("ביישום עתידי ניתן להשתמש במדדים אלה להערכת בהירות, שימושיות ותחושת מוכנות לשיחה עם הרופא — לא כתחליף למחקר קליני מלא.")

    if st.session_state.get("feedback_log"):
        st.caption(f"משובים שנשלחו בהפעלה הנוכחית: {len(st.session_state['feedback_log'])} (הדגמה מבוססת session בלבד, ללא שמירה קבועה)")


# =============================================================================
# MAIN / ROUTING
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="MedExplain AI", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")
    ui.inject_css()

    try:
        lab_defs = load_lab_definitions()
        scenarios = load_scenarios()
    except ConfigurationError as exc:
        st.error(f"שגיאת תצורה: לא ניתן היה לטעון את הנתונים הרפואיים הנדרשים.\n\n{exc}")
        st.stop()
        return

    if "page" not in st.session_state:
        st.session_state["page"] = PAGES[0]

    with st.sidebar:
        st.markdown("### 🩺 MedExplain AI")
        st.caption("שכבת הסבר לתוצאות בדיקות דם")
        page = st.radio("ניווט", options=PAGES, index=PAGES.index(st.session_state["page"]))
        st.session_state["page"] = page
        st.divider()
        st.caption("נתונים סינתטיים בלבד · אינו מכשיר רפואי · אינו מהווה ייעוץ רפואי")

    if page == "ראשי":
        render_home_page(scenarios)
    elif page == "התוצאות שלי":
        render_results_page(lab_defs, scenarios)
    elif page == "הכנה לרופא":
        render_prepare_for_doctor_page()
    elif page == "אודות ובטיחות":
        render_about_safety_page()


if __name__ == "__main__":
    main()
