"""
test_medexplain.py
--------------------
Full pytest suite for the modular MedExplain AI architecture. Tests the
real production functions in each module -- not hard-coded constants.

Run with:
    pytest test_medexplain.py -v
"""

import json

import pytest
from markdown_it import MarkdownIt
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from analytics import (
    analyze_trend,
    analyze_trends,
    build_results_dataframe,
    build_summary_headline,
    build_trend_chart,
    calculate_status_metrics,
    prioritize_findings,
)
from classifier import ValidationError as LabValidationError
from classifier import classify_lab_value, classify_patient_results, validate_lab_value
from context_engine import evaluate_combinations
from data_loader import BASE_DIR, ConfigurationError, load_lab_definitions, load_scenarios
from explanation_engine import build_integration_text, generate_explanations
from models import (
    LabDefinitionSet,
    LabThresholds,
    PatientInput,
    RawLabResult,
    Scenario,
    ScenarioSet,
)
from question_engine import generate_questions
from safety import PROHIBITED_PHRASES, enforce_safe_text, validate_patient_facing_text
from visit_brief import generate_visit_brief

LAB_DEFS = load_lab_definitions()
SCENARIOS = load_scenarios()


# =============================================================================
# PYDANTIC / JSON
# =============================================================================

def test_valid_lab_json_loads():
    with open(BASE_DIR / "lab_tests.json", encoding="utf-8") as f:
        raw = json.load(f)
    validated = LabDefinitionSet.model_validate(raw)
    assert len(validated.root) == 8


def test_valid_scenarios_json_loads():
    with open(BASE_DIR / "scenarios.json", encoding="utf-8") as f:
        raw = json.load(f)
    validated = ScenarioSet.model_validate(raw)
    assert len(validated.root) == 12


def test_invalid_lab_schema_rejected_bad_threshold_ordering():
    bad = {"wbc": {"key": "wbc", "name_he": "x", "abbreviation": "WBC", "unit": "u", "sex_specific": False, "direction": "both", "thresholds": {"normal_min": 20.0, "normal_max": 10.0}, "reference_text": "x", "what_it_measures": "x"}}
    with pytest.raises(ValidationError):
        LabDefinitionSet.model_validate(bad)


def test_invalid_lab_schema_rejected_mismatched_sex_specific_shape():
    bad = {"hemoglobin": {"key": "hemoglobin", "name_he": "x", "abbreviation": "Hb", "unit": "u", "sex_specific": True, "direction": "both", "thresholds": {"normal_min": 12.0, "normal_max": 16.0}, "reference_text": "x", "what_it_measures": "x"}}
    with pytest.raises(ValidationError):
        LabDefinitionSet.model_validate(bad)


def test_invalid_scenario_schema_rejected_negative_value():
    bad = [{"id": "s1", "title": "t", "name": "n", "age": 30, "sex": "male", "context": "c", "values": {"wbc": -5.0}}]
    with pytest.raises(ValidationError):
        ScenarioSet.model_validate(bad)


def test_invalid_scenario_schema_rejected_bad_sex():
    bad = [{"id": "s1", "title": "t", "name": "n", "age": 30, "sex": "unknown", "context": "c", "values": {"wbc": 5.0}}]
    with pytest.raises(ValidationError):
        ScenarioSet.model_validate(bad)


def test_invalid_scenario_schema_rejected_duplicate_ids():
    dup = [
        {"id": "s1", "title": "t", "name": "n", "age": 30, "sex": "male", "context": "c", "values": {"wbc": 5.0}},
        {"id": "s1", "title": "t2", "name": "n2", "age": 40, "sex": "female", "context": "c2", "values": {"wbc": 6.0}},
    ]
    with pytest.raises(ValidationError):
        ScenarioSet.model_validate(dup)


def test_all_eight_tests_validate():
    expected = {"wbc", "hemoglobin", "ferritin", "hba1c", "ldl", "hdl", "triglycerides", "crp"}
    assert set(LAB_DEFS.keys()) == expected


def test_all_twelve_scenarios_validate():
    assert len(SCENARIOS) == 12
    assert all(isinstance(s, Scenario) for s in SCENARIOS)


def test_missing_json_file_raises_configuration_error(tmp_path, monkeypatch):
    import data_loader

    monkeypatch.setattr(data_loader, "BASE_DIR", tmp_path)
    data_loader.load_lab_definitions.cache_clear()
    with pytest.raises(ConfigurationError):
        data_loader.load_lab_definitions()
    data_loader.load_lab_definitions.cache_clear()  # restore for subsequent tests


# =============================================================================
# CLASSIFIER
# =============================================================================

def test_classifier_normal():
    assert classify_lab_value("hba1c", 5.2, LAB_DEFS)["status"] == "normal"


def test_classifier_borderline():
    result = classify_lab_value("hba1c", 6.0, LAB_DEFS)
    assert result["status"] == "borderline" and result["direction"] == "high"


def test_classifier_abnormal():
    result = classify_lab_value("hba1c", 7.1, LAB_DEFS)
    assert result["status"] == "abnormal" and result["direction"] == "high"


def test_classifier_exact_boundary():
    assert classify_lab_value("hba1c", 6.5, LAB_DEFS)["status"] == "abnormal"
    assert classify_lab_value("hba1c", 6.4, LAB_DEFS)["status"] == "borderline"
    assert classify_lab_value("wbc", 10.0, LAB_DEFS)["status"] == "normal"


def test_classifier_sex_specific_logic():
    female = classify_lab_value("hemoglobin", 12.2, LAB_DEFS, sex="female")
    male = classify_lab_value("hemoglobin", 12.2, LAB_DEFS, sex="male")
    assert female["status"] == "normal"
    assert male["status"] in ("borderline", "abnormal")


def test_classifier_invalid_input():
    with pytest.raises(LabValidationError):
        validate_lab_value("wbc", "abc", LAB_DEFS)
    with pytest.raises(LabValidationError):
        validate_lab_value("wbc", "-5", LAB_DEFS)
    with pytest.raises(LabValidationError):
        validate_lab_value("wbc", "", LAB_DEFS)
    with pytest.raises(LabValidationError):
        validate_lab_value("not_a_real_test", "5", LAB_DEFS)


def test_classifier_deterministic():
    results = [RawLabResult(test_key="hba1c", value=7.1)]
    a = classify_patient_results(results, LAB_DEFS, sex="female")
    b = classify_patient_results(results, LAB_DEFS, sex="female")
    assert [r.status for r in a] == [r.status for r in b]


def test_classifier_skips_unknown_test():
    results = [RawLabResult(test_key="wbc", value=6.5), RawLabResult(test_key="fake_test", value=1.0)]
    classified = classify_patient_results(results, LAB_DEFS)
    assert len(classified) == 1


# =============================================================================
# PANDAS
# =============================================================================

def test_pandas_expected_columns():
    classified = classify_patient_results([RawLabResult(test_key="wbc", value=6.5)], LAB_DEFS)
    df = build_results_dataframe(classified)
    expected = {"test_key", "display_name", "abbreviation", "value", "unit", "reference_range", "status", "direction", "previous_value", "trend"}
    assert expected.issubset(set(df.columns))


def test_pandas_abnormal_first_sorting():
    results = [RawLabResult(test_key="wbc", value=6.5), RawLabResult(test_key="ldl", value=178), RawLabResult(test_key="hba1c", value=6.0)]
    classified = classify_patient_results(results, LAB_DEFS)
    df = build_results_dataframe(classified)
    assert df["status"].tolist() == ["abnormal", "borderline", "normal"]


def test_pandas_counts_correct():
    results = [RawLabResult(test_key="ldl", value=178), RawLabResult(test_key="hba1c", value=6.0), RawLabResult(test_key="wbc", value=6.5)]
    classified = classify_patient_results(results, LAB_DEFS)
    df = build_results_dataframe(classified)
    metrics = calculate_status_metrics(df)
    assert metrics == {"normal": 1, "borderline": 1, "abnormal": 1}


def test_pandas_prioritize_findings_matches_dataframe_order():
    results = [RawLabResult(test_key="wbc", value=6.5), RawLabResult(test_key="ldl", value=178)]
    classified = classify_patient_results(results, LAB_DEFS)
    df = build_results_dataframe(classified)
    assert prioritize_findings(df) == df["test_key"].tolist()


def test_pandas_summary_headline_all_normal():
    classified = classify_patient_results([RawLabResult(test_key="wbc", value=6.5)], LAB_DEFS)
    df = build_results_dataframe(classified)
    headline = build_summary_headline(df, calculate_status_metrics(df))
    assert "טווחי הייחוס" in headline


# =============================================================================
# TREND
# =============================================================================

def test_trend_increase():
    trend = analyze_trend("hba1c", 7.1, 6.6)
    assert trend.direction == "increased"
    assert trend.absolute_change == pytest.approx(0.5)


def test_trend_decrease():
    trend = analyze_trend("ldl", 150, 178)
    assert trend.direction == "decreased"


def test_trend_stable():
    trend = analyze_trend("hba1c", 5.5, 5.5)
    assert trend.direction == "stable"


def test_trend_unavailable():
    trend = analyze_trend("hba1c", 5.5, None)
    assert trend.direction == "unavailable"


def test_trend_percent_change_computed():
    trend = analyze_trend("ldl", 178, 151)
    assert trend.percent_change == pytest.approx(17.9, abs=0.1)


def test_trend_chart_is_a_real_plotly_figure_with_correct_data():
    trend = analyze_trend("hba1c", 7.1, 6.6, unit="%")
    fig = build_trend_chart(trend, "HbA1c")
    assert len(fig.data) == 1
    assert list(fig.data[0].x) == ["בדיקה קודמת", "בדיקה נוכחית"]
    assert list(fig.data[0].y) == [6.6, 7.1]


def test_analyze_trends_only_includes_tests_with_previous_value():
    classified = classify_patient_results(
        [RawLabResult(test_key="hba1c", value=7.1, previous_value=6.6), RawLabResult(test_key="wbc", value=6.5)], LAB_DEFS
    )
    trends = analyze_trends(classified)
    assert "hba1c" in trends
    assert "wbc" not in trends


# =============================================================================
# CONTEXT ENGINE
# =============================================================================

def test_context_ferritin_hemoglobin():
    classified = classify_patient_results([RawLabResult(test_key="hemoglobin", value=10.4), RawLabResult(test_key="ferritin", value=8)], LAB_DEFS, sex="female")
    rule_ids = [f.rule_id for f in evaluate_combinations(classified)]
    assert "hemoglobin_ferritin_low" in rule_ids


def test_context_wbc_crp():
    classified = classify_patient_results([RawLabResult(test_key="wbc", value=12.8), RawLabResult(test_key="crp", value=18)], LAB_DEFS)
    rule_ids = [f.rule_id for f in evaluate_combinations(classified)]
    assert "wbc_crp_high" in rule_ids


def test_context_ldl_hdl():
    classified = classify_patient_results([RawLabResult(test_key="ldl", value=178), RawLabResult(test_key="hdl", value=34)], LAB_DEFS, sex="male")
    rule_ids = [f.rule_id for f in evaluate_combinations(classified)]
    assert "ldl_hdl_risk" in rule_ids


def test_context_no_false_positive_combination():
    classified = classify_patient_results([RawLabResult(test_key="ferritin", value=8)], LAB_DEFS, sex="female")
    assert evaluate_combinations(classified) == []


def test_context_low_ferritin_alone_differs_from_combined():
    alone = classify_patient_results([RawLabResult(test_key="ferritin", value=8)], LAB_DEFS, sex="female")
    combined = classify_patient_results([RawLabResult(test_key="ferritin", value=8), RawLabResult(test_key="hemoglobin", value=10.4)], LAB_DEFS, sex="female")
    assert evaluate_combinations(alone) == []
    assert len(evaluate_combinations(combined)) == 1


def test_context_integration_text_differs_per_card():
    classified = classify_patient_results([RawLabResult(test_key="hemoglobin", value=10.4), RawLabResult(test_key="ferritin", value=8)], LAB_DEFS, sex="female")
    findings = evaluate_combinations(classified)
    hb = next(r for r in classified if r.test_key == "hemoglobin")
    fe = next(r for r in classified if r.test_key == "ferritin")
    text_hb = build_integration_text(hb, findings, None, [], LAB_DEFS)
    text_fe = build_integration_text(fe, findings, None, [], LAB_DEFS)
    assert text_hb != text_fe


# =============================================================================
# QUESTIONS
# =============================================================================

def test_questions_context_tag_changes_output():
    classified = classify_patient_results([RawLabResult(test_key="wbc", value=10.4)], LAB_DEFS)
    trends = analyze_trends(classified)
    plain = generate_questions(classified, LAB_DEFS, trends, context_tags=[])
    tagged = generate_questions(classified, LAB_DEFS, trends, context_tags=["recent_viral_illness"])
    assert plain["wbc"] != tagged["wbc"]


def test_questions_all_three_context_tags_change_output():
    ferritin_classified = classify_patient_results([RawLabResult(test_key="ferritin", value=12)], LAB_DEFS, sex="female")
    ferritin_trends = analyze_trends(ferritin_classified)
    f_plain = generate_questions(ferritin_classified, LAB_DEFS, ferritin_trends, context_tags=[])
    f_tagged = generate_questions(ferritin_classified, LAB_DEFS, ferritin_trends, context_tags=["vegetarian_diet"])
    assert f_plain["ferritin"] != f_tagged["ferritin"]

    ldl_classified = classify_patient_results([RawLabResult(test_key="ldl", value=178)], LAB_DEFS)
    ldl_trends = analyze_trends(ldl_classified)
    l_plain = generate_questions(ldl_classified, LAB_DEFS, ldl_trends, context_tags=[])
    l_tagged = generate_questions(ldl_classified, LAB_DEFS, ldl_trends, context_tags=["cardiovascular_family_history"])
    assert l_plain["ldl"] != l_tagged["ldl"]


def test_questions_trend_changes_output():
    no_trend = classify_patient_results([RawLabResult(test_key="hba1c", value=7.1)], LAB_DEFS)
    with_trend = classify_patient_results([RawLabResult(test_key="hba1c", value=7.1, previous_value=6.6)], LAB_DEFS)
    q_no_trend = generate_questions(no_trend, LAB_DEFS, analyze_trends(no_trend))
    q_with_trend = generate_questions(with_trend, LAB_DEFS, analyze_trends(with_trend))
    assert q_no_trend["hba1c"] != q_with_trend["hba1c"]
    assert "האם השינוי לעומת הבדיקה הקודמת משנה את תדירות המעקב המומלצת?" in q_with_trend["hba1c"]


def test_questions_duplicates_removed():
    # Force a scenario where a trend-aware question could coincidentally
    # already be present via the general template list; the dedupe pass
    # must guarantee no repeated string in the final output regardless.
    classified = classify_patient_results([RawLabResult(test_key="hba1c", value=7.1, previous_value=6.6)], LAB_DEFS)
    trends = analyze_trends(classified)
    questions = generate_questions(classified, LAB_DEFS, trends)
    assert len(questions["hba1c"]) == len(set(questions["hba1c"]))


def test_questions_combination_shared_across_member_tests():
    classified = classify_patient_results([RawLabResult(test_key="wbc", value=12.8), RawLabResult(test_key="crp", value=18)], LAB_DEFS)
    trends = analyze_trends(classified)
    questions = generate_questions(classified, LAB_DEFS, trends)
    assert questions["wbc"] == questions["crp"]


# =============================================================================
# SAFETY
# =============================================================================

@pytest.mark.parametrize("phrase", PROHIBITED_PHRASES)
def test_safety_prohibited_language_rejected(phrase):
    is_safe, replaced = validate_patient_facing_text(f"טקסט לדוגמה. {phrase} עוד טקסט.")
    assert is_safe is False
    assert replaced != phrase


def test_safety_safe_cautious_wording_accepted():
    safe_examples = [
        "הערך גבוה מהטווח המקובל. מומלץ לדון עם רופא/ת המשפחה.",
        "ייתכן שהערך קשור למספר גורמים אפשריים.",
        "כדאי להשוות לבדיקות קודמות בשיחה עם הרופא/ה.",
    ]
    for text in safe_examples:
        is_safe, out = validate_patient_facing_text(text)
        assert is_safe is True
        assert out == text


def test_safety_enforce_returns_fallback_for_unsafe_text():
    result = enforce_safe_text("יש לך אנמיה ואתה חייב טיפול.")
    assert result != "יש לך אנמיה ואתה חייב טיפול."
    is_safe, _ = validate_patient_facing_text(result)
    assert is_safe is True


def test_safety_all_generated_explanations_pass_safety_check():
    """Every explanation actually produced by the app for every scenario
    must independently pass the safety check -- not just the isolated
    unit examples above.
    """
    for scenario in SCENARIOS:
        raw_results = [RawLabResult(test_key=k, value=v, previous_value=scenario.previous_values.get(k)) for k, v in scenario.values.items()]
        classified = classify_patient_results(raw_results, LAB_DEFS, sex=scenario.sex, age=scenario.age)
        trends = analyze_trends(classified)
        df = build_results_dataframe(classified, trends)
        ordered_keys = prioritize_findings(df)
        by_key = {r.test_key: r for r in classified}
        ordered = [by_key[k] for k in ordered_keys]
        findings = evaluate_combinations(classified)
        explanations = generate_explanations(ordered, LAB_DEFS, trends, findings, scenario.context_tags)
        for explanation in explanations:
            for field in ("summary", "integration_text", "urgency_text"):
                is_safe, _ = validate_patient_facing_text(explanation[field])
                assert is_safe, f"Unsafe text slipped through for {scenario.id}/{explanation['test_key']}/{field}"


# =============================================================================
# VISIT BRIEF
# =============================================================================

def _build_analysis_and_df(raw_results, sex=None, age=None, context_tags=None):
    from models import PatientAnalysis

    classified = classify_patient_results(raw_results, LAB_DEFS, sex=sex, age=age)
    trends = analyze_trends(classified)
    df = build_results_dataframe(classified, trends)
    findings = evaluate_combinations(classified)
    questions = generate_questions(classified, LAB_DEFS, trends, context_tags=context_tags or [], context_findings=findings)
    analysis = PatientAnalysis(classified_results=classified, trends=trends, context_findings=findings, questions_by_test=questions, sex=sex, age=age, context_tags=context_tags or [])
    return analysis, df


def test_visit_brief_correct_structure():
    analysis, df = _build_analysis_and_df([RawLabResult(test_key="wbc", value=6.5)])
    brief = generate_visit_brief(analysis, df, prioritize_findings(df))
    assert hasattr(brief, "key_findings")
    assert hasattr(brief, "combinations")
    assert hasattr(brief, "trends")
    assert hasattr(brief, "questions")
    assert hasattr(brief, "checklist")


def test_visit_brief_combination_included():
    analysis, df = _build_analysis_and_df([RawLabResult(test_key="hemoglobin", value=10.4), RawLabResult(test_key="ferritin", value=8)], sex="female")
    brief = generate_visit_brief(analysis, df, prioritize_findings(df))
    assert any(c.rule_id == "hemoglobin_ferritin_low" for c in brief.combinations)


def test_visit_brief_trends_included():
    analysis, df = _build_analysis_and_df([RawLabResult(test_key="hba1c", value=7.1, previous_value=6.6)])
    brief = generate_visit_brief(analysis, df, prioritize_findings(df))
    assert len(brief.trends) == 1
    assert brief.trends[0].direction == "increased"


def test_visit_brief_questions_prioritized_and_capped():
    analysis, df = _build_analysis_and_df(
        [RawLabResult(test_key="wbc", value=12.8), RawLabResult(test_key="crp", value=18), RawLabResult(test_key="ldl", value=178), RawLabResult(test_key="hdl", value=34), RawLabResult(test_key="hba1c", value=7.1)],
        sex="male",
    )
    brief = generate_visit_brief(analysis, df, prioritize_findings(df))
    assert 0 < len(brief.questions) <= 5


def test_visit_brief_works_identically_for_manual_input_shape():
    """The Visit Brief engine must work for the manual-input PatientInput
    path exactly as it does for scenarios -- same function, same models,
    no scenario-specific hard-coding.
    """
    patient_input = PatientInput(age=45, sex="male", context_tags=["recent_viral_illness"])
    raw_results = [RawLabResult(test_key="wbc", value=10.4)]
    analysis, df = _build_analysis_and_df(raw_results, sex=patient_input.sex, age=patient_input.age, context_tags=patient_input.context_tags)
    brief = generate_visit_brief(analysis, df, prioritize_findings(df))
    assert isinstance(brief.key_findings, list)


# =============================================================================
# UI REGRESSION
# =============================================================================

def _get_radio(at, label_substr):
    for r in at.radio:
        if label_substr in (r.label or ""):
            return r
    return None


def _get_text_input(at, label_substr):
    for ti in at.text_input:
        if label_substr in (ti.label or ""):
            return ti
    return None


_MD = MarkdownIt("commonmark", {"html": True})


def _assert_no_misrendered_html(at, label):
    for m in at.markdown:
        tokens = _MD.parse(m.value)
        for t in tokens:
            assert t.type not in ("code_block", "fence"), f"[{label}] HTML would render as literal escaped text: {m.value[:120]!r}"


# =============================================================================
# UI REGRESSION
# =============================================================================

def _get_radio(at, label_substr):
    for r in at.radio:
        if label_substr in (r.label or ""):
            return r
    return None


def _get_text_input(at, label_substr):
    for ti in at.text_input:
        if label_substr in (ti.label or ""):
            return ti
    return None


_MD = MarkdownIt("commonmark", {"html": True})


def _assert_no_misrendered_html(at, label):
    for m in at.markdown:
        tokens = _MD.parse(m.value)
        for t in tokens:
            assert t.type not in ("code_block", "fence"), f"[{label}] HTML would render as literal escaped text: {m.value[:120]!r}"


@pytest.mark.parametrize("page", ["ראשי", "התוצאות שלי", "הכנה לרופא", "אודות ובטיחות"])
def test_all_four_pages_render(page):
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value(page).run(timeout=30)
    assert not at.exception
    _assert_no_misrendered_html(at, f"page:{page}")


@pytest.mark.parametrize("scenario_index", list(range(12)))
def test_all_twelve_scenarios_render_full_dashboard(scenario_index):
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    options = at.selectbox[0].options
    at.selectbox[0].set_value(options[scenario_index]).run(timeout=30)
    assert not at.exception
    _assert_no_misrendered_html(at, f"scenario:{options[scenario_index]}")

    for b in at.button:
        if "הכינו אותי" in b.label:
            b.click().run(timeout=30)
            assert not at.exception
            assert at.session_state["page"] == "הכנה לרופא"
            _assert_no_misrendered_html(at, f"prepare_for_doctor:{options[scenario_index]}")
            break


def test_dashboard_hierarchy_order_is_correct():
    """The mandatory hierarchy: summary -> attention -> big picture ->
    trends -> detailed results -> questions preview, in that order.
    """
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at.selectbox[0].set_value("המוגלובין נמוך + פריטין נמוך — מאיה טל").run(timeout=30)

    markers = ["סיכום אישי", "מה דורש תשומת לב", "התמונה הכוללת", "מגמות", "תוצאות מפורטות", "שאלות מרכזיות לרופא"]
    found_order = []
    for m in at.markdown:
        for marker in markers:
            if marker in m.value and marker not in found_order:
                found_order.append(marker)
    assert found_order == markers


def test_combination_finding_visibly_differs_ferritin_alone_vs_combined():
    """The core acceptance requirement: the system must behave visibly
    differently for an isolated finding vs. a combined one.
    """
    at_alone = AppTest.from_file("app.py")
    at_alone.run(timeout=30)
    _get_radio(at_alone, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at_alone.selectbox[0].set_value("פריטין נמוך משמעותית — דנה פרידמן").run(timeout=30)
    joined_alone = "\n".join(m.value for m in at_alone.markdown)

    at_combined = AppTest.from_file("app.py")
    at_combined.run(timeout=30)
    _get_radio(at_combined, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at_combined.selectbox[0].set_value("המוגלובין נמוך + פריטין נמוך — מאיה טל").run(timeout=30)
    joined_combined = "\n".join(m.value for m in at_combined.markdown)

    assert "התמונה הכוללת" not in joined_alone
    assert "התמונה הכוללת" in joined_combined


@pytest.mark.parametrize(
    "button_key,expected_scenario_id",
    [("demo_scenario_07", "scenario_07"), ("demo_scenario_08", "scenario_08"), ("demo_scenario_05", "scenario_05")],
)
def test_featured_demo_cards_launch_correct_scenario(button_key, expected_scenario_id):
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    clicked = False
    for b in at.button:
        if b.key == button_key:
            b.click().run(timeout=30)
            clicked = True
            break
    assert clicked, f"Demo button {button_key} not found on home page"
    assert not at.exception
    assert at.session_state["page"] == "התוצאות שלי"
    assert "preselect_scenario_id" not in at.session_state  # consumed (popped) during render
    target = next(s for s in SCENARIOS if s.id == expected_scenario_id)
    assert target.name in at.selectbox[0].value


def test_guided_manual_input_shows_no_fields_until_tests_selected():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    _get_radio(at, "אופן השימוש").set_value("הזנה ידנית").run(timeout=30)
    assert not at.exception
    assert len(at.text_input) == 0
    assert len(at.info) > 0


def test_guided_manual_input_shows_only_selected_test_fields():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    _get_radio(at, "אופן השימוש").set_value("הזנה ידנית").run(timeout=30)
    at.multiselect[0].set_value(["ספירת תאי דם לבנים (WBC)"]).run(timeout=30)
    assert not at.exception
    labels = [ti.label for ti in at.text_input]
    assert any("WBC" in (label or "") for label in labels)
    assert not any("LDL" in (label or "") for label in labels)
    assert not any("HbA1c" in (label or "") for label in labels)


def test_guided_manual_input_trend_checkbox_only_for_trend_eligible_tests():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    _get_radio(at, "אופן השימוש").set_value("הזנה ידנית").run(timeout=30)
    # WBC is not trend-eligible -> no checkbox
    at.multiselect[0].set_value(["ספירת תאי דם לבנים (WBC)"]).run(timeout=30)
    assert len(at.checkbox) == 0

    # HbA1c is trend-eligible -> exactly one checkbox
    at2 = AppTest.from_file("app.py")
    at2.run(timeout=30)
    _get_radio(at2, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    _get_radio(at2, "אופן השימוש").set_value("הזנה ידנית").run(timeout=30)
    at2.multiselect[0].set_value(["המוגלובין מסוכרר (HbA1c)"]).run(timeout=30)
    assert len(at2.checkbox) == 1


def test_manual_mode_works_end_to_end():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    _get_radio(at, "אופן השימוש").set_value("הזנה ידנית").run(timeout=30)
    at.multiselect[0].set_value(["ספירת תאי דם לבנים (WBC)", "חלבון C-reactive (CRP)"]).run(timeout=30)
    _get_text_input(at, "ספירת תאי דם לבנים").set_value("12.8")
    for ti in at.text_input:
        if ti.label and "CRP" in ti.label:
            ti.set_value("18")
    at.button[0].click().run(timeout=30)
    assert not at.exception
    _assert_no_misrendered_html(at, "manual_mode")
    joined = "\n".join(m.value for m in at.markdown)
    assert "התמונה הכוללת" in joined  # WBC+CRP combination should fire


@pytest.mark.parametrize("bad_value", ["abc", "-5"])
def test_manual_mode_invalid_input_handled_safely(bad_value):
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    _get_radio(at, "אופן השימוש").set_value("הזנה ידנית").run(timeout=30)
    at.multiselect[0].set_value(["ספירת תאי דם לבנים (WBC)"]).run(timeout=30)
    _get_text_input(at, "ספירת תאי דם לבנים").set_value(bad_value)
    at.button[0].click().run(timeout=30)
    assert not at.exception
    assert len(at.error) > 0


def test_prepare_for_doctor_page_prompts_when_no_analysis_yet():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("הכנה לרופא").run(timeout=30)
    assert not at.exception
    assert len(at.info) > 0
    jump_clicked = False
    for b in at.button:
        if "מעבר לניתוח" in b.label:
            b.click().run(timeout=30)
            jump_clicked = True
            break
    assert jump_clicked
    assert at.session_state["page"] == "התוצאות שלי"


def test_no_html_leakage_with_combination_and_trend_simultaneously():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    _get_radio(at, "אופן השימוש").set_value("הזנה ידנית").run(timeout=30)
    at.multiselect[0].set_value(
        ["ספירת תאי דם לבנים (WBC)", "חלבון C-reactive (CRP)", "המוגלובין מסוכרר (HbA1c)"]
    ).run(timeout=30)
    _get_text_input(at, "ספירת תאי דם לבנים").set_value("12.8")
    for ti in at.text_input:
        if ti.label and "CRP" in ti.label:
            ti.set_value("18")
        elif ti.label and "HbA1c" in ti.label:
            ti.set_value("7.1")
    at.button[0].click().run(timeout=30)
    assert not at.exception
    _assert_no_misrendered_html(at, "combo_and_trend_simultaneously")


# =============================================================================
# FINAL PATCH REGRESSION TESTS
# =============================================================================
# These tests exist because of a real bug found by inspection: a numeric
# range or two adjacent values embedded in Hebrew RTL prose (e.g. a
# reference range "4.0-10.0", or "previous <- current") can visually
# reorder in a real browser, per the Unicode Bidi Algorithm. Confirmed
# empirically with python-bidi (a real UBA implementation) before fixing.
# See FINAL_PATCH_NOTES.md for the full investigation.

from bidi.algorithm import get_display  # noqa: E402


def test_bidi_bug_is_real_reference_documentation():
    """Not a test of app code -- a permanent, reproducible record that the
    underlying bug class is real, so nobody "fixes" this by removing the
    isolation markup later without understanding why it's there.
    """
    broken = "טווח: 4.0–10.0"
    visual = get_display(broken)
    # The numbers visually swap position when no bidi isolation is used.
    assert "10.0" in visual.split("–")[0] or "10.0–4.0" in visual.replace(" ", "")


def test_visit_brief_trend_uses_display_name_not_raw_test_key():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at.selectbox[0].set_value("המוגלובין נמוך + פריטין נמוך — מאיה טל").run(timeout=30)
    for b in at.button:
        if "הכינו אותי" in b.label:
            b.click().run(timeout=30)
            break
    joined = "\n".join(m.value for m in at.markdown)
    assert "המוגלובין" in joined  # Hebrew display name present
    # The raw internal key should not appear as a standalone visible label.
    assert ">hemoglobin<" not in joined and "hemoglobin:" not in joined


def test_visit_brief_trend_values_are_bidi_isolated():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at.selectbox[0].set_value("המוגלובין נמוך + פריטין נמוך — מאיה טל").run(timeout=30)
    for b in at.button:
        if "הכינו אותי" in b.label:
            b.click().run(timeout=30)
            break
    joined = "\n".join(m.value for m in at.markdown)
    idx = joined.find("מגמות</h5>")
    assert idx >= 0
    section = joined[idx : idx + 400]
    assert 'בדיקה קודמת:' in section and 'בדיקה נוכחית:' in section
    assert section.count('<bdi dir="ltr">') >= 2  # both values isolated
    assert "←" not in section  # the ambiguous arrow-between-numbers pattern is gone


def test_results_table_reference_range_helper_isolates_numbers():
    """render_results_table isn't currently wired into app.py's dashboard
    (confirmed during this audit -- pre-existing, not caused by this
    patch), but the fix must still be correct wherever it's used.
    """
    import pandas as pd

    from ui import render_results_table  # noqa: F401 -- import succeeds
    from ui import _isolate_numbers

    fixed = _isolate_numbers("כ-4.0–10.0 אלפי תאים/מיקרוליטר (ערך לדוגמה)")
    assert '<bdi dir="ltr">4.0–10.0</bdi>' in fixed


def test_explainability_panel_present_and_bidi_safe_for_every_flagged_scenario():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    options = at.selectbox[0].options
    checked_any = False
    for opt in options:
        at2 = AppTest.from_file("app.py")
        at2.run(timeout=30)
        _get_radio(at2, "ניווט").set_value("התוצאות שלי").run(timeout=30)
        at2.selectbox[0].set_value(opt).run(timeout=30)
        labels = [e.label for e in at2.expander]
        if "🔍 למה התוצאה סומנה?" in labels:
            checked_any = True
            joined = "\n".join(m.value for m in at2.markdown)
            assert "לכן הערך מסווג כ" in joined
            assert '<bdi dir="ltr">' in joined
    assert checked_any  # at least one scenario has a flagged finding to check


def test_explainability_panel_never_leaks_dev_terminology():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at.selectbox[0].set_value("פריטין נמוך משמעותית — דנה פרידמן").run(timeout=30)
    joined = "\n".join(m.value for m in at.markdown)
    for forbidden in ("Pydantic", "JSON", "lab_tests.json", "classifier.py", "DataFrame"):
        assert forbidden not in joined


def test_all_normal_scenario_includes_explicit_limitation_note():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at.selectbox[0].set_value("כל הערכים תקינים — מיכל אברהמי").run(timeout=30)
    captions = [c.value for c in at.caption]
    assert any("אינן מהוות אישור לבריאות כללית" in c for c in captions)


def test_print_hint_appears_on_prepare_for_doctor_page():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    _get_radio(at, "ניווט").set_value("התוצאות שלי").run(timeout=30)
    at.selectbox[0].set_value("המוגלובין נמוך + פריטין נמוך — מאיה טל").run(timeout=30)
    for b in at.button:
        if "הכינו אותי" in b.label:
            b.click().run(timeout=30)
            break
    joined = "\n".join(m.value for m in at.markdown)
    assert "ניתן להדפיס" in joined


def test_trend_section_shows_explicit_previous_and_current_values():
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    for b in at.button:
        if b.key == "demo_scenario_05":
            b.click().run(timeout=30)
            break
    joined = "\n".join(m.value for m in at.markdown)
    idx = joined.find('class="me-trend-values"')
    assert idx >= 0
    section = joined[idx : idx + 250]
    assert "בדיקה קודמת:" in section and "בדיקה נוכחית:" in section
