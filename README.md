# MedExplain AI

**מערכת AI להסבר והנגשת תוצאות בדיקות דם למטופלים**

> This prototype is for educational demonstration only and is not a medical device.

A university Proof of Concept for an Artificial Intelligence in Medicine course. This
README documents the technical depth intentionally kept out of the patient-facing
product itself — the website stays product-focused and free of developer terminology;
this document is where that terminology belongs.

---

## 1. Clinical Problem

Patients increasingly receive digital lab results before speaking with a physician. An
abnormal flag without context can cause unnecessary anxiety, uncontrolled web searches,
personal medical data being pasted into public AI tools, and a less focused physician
conversation. MedExplain AI targets the gap between *receiving* a result and
*understanding* it — it explains, contextualizes, and prepares; it does not diagnose or
treat.

## 2. Target Users

- A patient who received digital blood test results and wants to understand an
  abnormal or borderline value before their appointment.
- Secondarily, this repository serves as an academic demonstration for course
  evaluators assessing both product thinking and technical implementation.

## 2A. Product Journey

The product is built around one core journey, not a set of pages that explain the
idea: **Home → choose or enter lab results → analysis dashboard → prepare for the
doctor.** Navigation is four items:

| Page | Purpose |
|---|---|
| ראשי (Home) | Hero, three benefit cards, three featured demos that each launch straight into a live analysis (isolated finding / cross-test combination / trend), and CTAs into the results flow. |
| התוצאות שלי (My Results) | The analysis dashboard — the main product screen (see hierarchy below). |
| הכנה לרופא (Prepare for Doctor) | The Visit Brief, persisted in session state from the most recent analysis so it's reachable independently of the results page. |
| אודות ובטיחות (About & Safety) | Condensed "what it does / doesn't do", "why this matters", "why not a general AI tool" (a few sentences each, in expanders — not full standalone pages), safety/privacy cards, and feedback. |

The results dashboard follows a mandatory hierarchy: patient header → personalized
summary → status metrics → normal results (collapsed, secondary) → **מה דורש תשומת לב**
(compact scannable chips for flagged findings only) → **התמונה הכוללת** (cross-test
combination callouts, shown only when the context engine actually finds one) →
**מגמות** (a dedicated trend dashboard with a Plotly chart per trending test) →
**תוצאות מפורטות** (full detail per finding, with "what does this measure" / "what
can affect this" tucked into a collapsed expander) → a consolidated physician-questions
preview → the Visit Brief CTA. Every technical component is demonstrated through this
behavior rather than named on screen — see Section 5.

## 3. Repository Architecture

Flat, no folders — every file uploads directly to a Streamlit Community Cloud repo
root — but genuinely modular internally, with one responsibility per file:

| File | Responsibility |
|---|---|
| `app.py` | **Orchestrator.** Streamlit config, navigation, session state, manual-input collection, calls the analysis pipeline, hands results to `ui.py`. Contains no classification, threshold, combination, or question logic itself. |
| `models.py` | Pydantic data contracts for every structure that flows through the app. |
| `data_loader.py` | Loads `lab_tests.json` / `scenarios.json` via `pathlib`, validates through `models.py`, cached with `lru_cache`. |
| `classifier.py` | Deterministic rule-based classification, consuming validated `LabDefinition` models. |
| `analytics.py` | Pandas result pipeline (sorting, counts, summary) **and** the trend engine **and** Plotly chart construction. |
| `context_engine.py` | The cross-test combination rule registry; returns `ContextFinding` models. |
| `explanation_engine.py` | Patient-facing wording — decides *how* a result is communicated, never *what* it is. |
| `question_engine.py` | Ranked, deduplicated, personalized physician questions — the one engine shared by result cards and the Visit Brief. |
| `safety.py` | Explicit deterministic patient-facing text safety check. |
| `visit_brief.py` | The "ready for my appointment" generator — reassembles output from the other engines, no scenario-specific hard-coding. |
| `ui.py` | Streamlit presentation layer only. Receives already-analyzed structured data; classifies nothing. |
| `lab_tests.json` | Structured medical knowledge — the single source of truth for thresholds, wording, question templates. |
| `scenarios.json` | The 12 synthetic demonstration patients, including structured `context_tags`. |
| `test_medexplain.py` | The full pytest suite (92 tests) covering every module above. |

`from models import ClassifiedLabResult` / `from classifier import classify_lab_value`
— flat, absolute, root-level imports throughout. No `src/`, no `data/`, no
package-relative imports.

## 4. Pipeline

```
lab_tests.json + scenarios.json
              ↓
       Pydantic validation
              ↓
   rule-based classification
              ↓
      Pandas result model
              ↓
   trend + context engines
              ↓
explanation + question engines
              ↓
      safety validation
              ↓
        Visit Brief
              ↓
   Streamlit presentation
```

This is the actual code flow (see `app.py::analyze_patient()`), not only a diagram.

## 5. Technology Roles

| Technology | Role |
|---|---|
| **Python** | Core application logic across all backend modules. |
| **JSON** | The single source of truth for medical test metadata, thresholds, explanations, question templates (`lab_tests.json`), and synthetic scenarios (`scenarios.json`). Never duplicated in Python. |
| **Pydantic** | Real validation layer (`models.py`): a malformed `lab_tests.json` or `scenarios.json` — bad threshold ordering, a sex-specific test with unsplit thresholds, a negative lab value, an unsupported sex, a duplicate scenario id — raises a `pydantic.ValidationError` at load time. The app does not silently continue with bad configuration; see `data_loader.ConfigurationError`. |
| **Pandas** | `analytics.build_results_dataframe()` is the single source of truth for severity ordering, status counts (`Series.value_counts()`), and the results table — every downstream consumer reads from this DataFrame rather than recomputing its own view. |
| **Plotly** | `analytics.build_trend_chart()` renders a compact two-point previous→current visualization for any test with a real trend. Used only where a trend exists — no decorative dashboard, no chart for tests without a previous value. |
| **Streamlit** | The presentation layer (`ui.py`) and orchestration (`app.py`) — the product surface. |
| **pytest** | `test_medexplain.py`, 92 tests, actually executed (see Section 8). |
| **CSS/RTL** | Embedded in `ui.py::inject_css()` for the Hebrew right-to-left healthcare visual identity. |
| **Claude/LLM (development-time only)** | Assisted in writing this codebase and its Hebrew content during development. At runtime, no model receives patient data and no model decides classification, wording, or questions — every patient-facing sentence is selected deterministically from reviewed content in `lab_tests.json` and the rule registries in `context_engine.py` / `question_engine.py`. |
| **GitHub/GitLab** | Version control during development; not part of the running application. |
| **Base44** | An earlier visual-prototyping stage in this project's history, not part of the current runtime. |

## 6. Pydantic Models (`models.py`)

`LabThresholds` (with a `model_validator` enforcing that `abnormal_low_max ≤ normal_min
≤ normal_max ≤ abnormal_high_min` wherever each is present), `SexSpecificThresholds`,
`LabDefinition` (validates that `thresholds`/`reference_text` shape actually matches its
own `sex_specific` flag), `LabDefinitionSet` (a `RootModel` matching the flat JSON
shape, validating every dict key matches its entry's own `key` field), `Scenario`
(age bounds, non-negative lab values), `ScenarioSet` (rejects duplicate scenario ids),
`PatientInput`, `RawLabResult`, `ClassifiedLabResult`, `TrendResult`, `ContextFinding`,
`PatientAnalysis`, `VisitBrief`.

## 7. Structured Context Tags

`scenarios.json` includes a `context_tags` field (e.g. `recent_viral_illness`,
`vegetarian_diet`, `cardiovascular_family_history`) rather than relying only on
free-text parsing of the `notes` field. `question_engine.py` and
`explanation_engine.py` look these tags up directly against dedicated template
variants in `lab_tests.json` (e.g. `lab_tests.json["ferritin"]["questions"]
["vegetarian_diet"]`). Manual input exposes the same three tags through a multiselect,
so scenario and manual-entry patients are driven by the identical mechanism. Verified
in `test_medexplain.py::test_questions_all_three_context_tags_change_output` that each
tag measurably changes the returned questions.

## 8. Automated Testing

**92 tests, executed and passing at delivery time** (`pytest test_medexplain.py`):
Pydantic/JSON validation (valid + 5 categories of deliberately malformed input, each
independently rejected), classifier (boundaries, sex-specificity, invalid input,
determinism), Pandas (columns, sort order, counts), trend (all four states, percent
change, a real Plotly figure with correct x/y data), context engine (all three
combinations, explicit no-false-positive check, low-ferritin-alone-vs-combined
behavioral difference), questions (all three context tags, trend, deduplication,
combination sharing), safety (every one of the 14 prohibited phrases individually
rejected, safe wording accepted, and — critically — every explanation actually
generated for all 12 scenarios independently re-checked against the safety layer, not
just isolated examples), Visit Brief (structure, combination inclusion, trend
inclusion, question cap, and explicit confirmation it works from the same
`PatientInput`/`RawLabResult` shape manual entry produces), and a UI regression suite
(all 4 pages, all 12 scenarios through the full dashboard hierarchy and their Visit
Briefs, the mandatory section order, the on-screen ferritin-alone-vs-combined behavioral
difference, all 3 featured demo cards launching their correct scenario, the guided
manual-input flow, invalid-input handling, and the HTML-rendering safety check below).

### HTML-rendering regression tests

A previously deployed build rendered raw HTML as visible text inside result cards.
Root cause: Streamlit's Markdown renderer follows CommonMark, under which a line
indented 4+ spaces — or a line containing only whitespace — is treated as a literal
code block and HTML-escaped, regardless of `unsafe_allow_html=True`. Two sources: HTML
built as indented triple-quoted Python strings, and a static template with a
placeholder that was sometimes empty (leaving a whitespace-only line). Fix:
`ui._md_html()` dedents every HTML string before rendering, and card-building functions
join a list of non-empty fragments rather than filling blanks into a static template.

A naive substring check (`assert '<div' not in rendered_text`) cannot catch this bug
class — `AppTest` exposes the *source* string passed to `st.markdown()`, which
legitimately contains `<div`, `class=`, etc. even when rendering correctly; that check
would fail on every correctly-functioning card. The real test parses each rendered
string with a CommonMark-compliant parser (`markdown-it-py`) and asserts it is
recognized as a single `html_block`, never a `code_block`/`fence` — the same
distinction a real browser's renderer makes.

## 9. Safety Engineering

`safety.py::validate_patient_facing_text()` checks generated text against 14
prohibited phrases (diagnostic claims, treatment directives, dismissive/alarming
language) and substitutes a generic approved fallback if any match — deterministic
substring matching, not a style guideline developers must remember. Every text field
returned by `explanation_engine.py` (summary, integration text, urgency wording),
`analytics.build_summary_headline()`, and `context_engine.evaluate_combinations()`
(headline, patient message) passes through this layer before reaching `ui.py`.
`question_engine.py` applies it to every returned question. This is not only tested in
isolation — `test_safety_all_generated_explanations_pass_safety_check` independently
re-verifies every explanation the app actually produces across all 12 scenarios.

## 10. Safety Boundaries (Patient-Facing)

The system never states a diagnosis (e.g. "you have diabetes/anemia/an infection"),
never recommends treatment or medication, and never claims a normal panel proves
general health. It consistently uses hedged, non-diagnostic language and always frames
the family doctor as the next step and final clinical authority. See the in-app
"בטיחות ופרטיות" page for the patient-facing version of this.

## 11. Privacy-by-Design

**Current PoC:** synthetic data only, no real EHR connection, no patient data sent to
any external LLM at runtime, and no claim of production-grade medical security.

**Future HMO-grade deployment would require** (none of this is implemented here):
authentication, role-based access control, encryption in transit and at rest, audit
logging, secure secrets management, monitoring, data minimization, formal clinical
validation, formal security review, and compliance with relevant Israeli medical
privacy/regulatory requirements.

## 12. Reference Range Validation

Every threshold in `lab_tests.json` was reviewed against general clinical/laboratory
medicine knowledge (not a live literature search — a plausibility check). Full table
preserved from the prior validation pass:

| Test | Range/threshold used | Unit | Category |
|---|---|---|---|
| WBC | 4.0–10.0 normal | ×10³/µL | Laboratory-dependent |
| Hemoglobin (M) | 13.5–17.5 normal | g/dL | Sex-specific, commonly-cited standard |
| Hemoglobin (F) | 12.0–15.5 normal | g/dL | Sex-specific, commonly-cited standard |
| Ferritin (M) | 30–300 normal | ng/mL | Laboratory-dependent |
| Ferritin (F) | 15–150 normal | ng/mL | Laboratory-dependent |
| HbA1c | <5.7 / 5.7–6.4 / ≥6.5 | % | Guideline-based (diagnostic), not a lab reference range |
| LDL | <130 / 130–159 / ≥160 | mg/dL | Guideline-influenced, simplified |
| HDL | <40(M)/<50(F) low | mg/dL | Mixed — classic cutoff often unisex, sex split is a patient-education convention |
| Triglycerides | <150 / 150–199 / ≥200 | mg/dL | Guideline-based, well-established |
| CRP | <5 / 5–9.9 / ≥10 | mg/L | Laboratory- and assay-dependent; standard CRP only, not hs-CRP |

A production system must use the reporting laboratory's own reference interval rather
than any fixed number, including the ones in this file.

## 13. Limitations

- Reference ranges are illustrative (Section 12), not a substitute for a specific
  laboratory's own interval or a physician's interpretation.
- The system cannot see symptoms, medication history, or full clinical context beyond
  what is entered or included in a scenario.
- The Hebrew-only interface is not adapted for accessibility or health-literacy
  differences across the full population.
- No formal clinical validation of the content has been performed; this is an academic
  demonstration, not a validated clinical tool, and the feedback page does not
  constitute a clinical usability study.

## 14. Evaluation Framework

The in-app feedback page collects (session-only, no real persistence): explanation
clarity, understanding of the finding's meaning, preparedness for the physician
conversation, usability, reduction in uncertainty, and willingness to use the tool.
These are candidate outcomes for a future validation study, not evidence of proven
effectiveness.

## 15. How to Install

```bash
pip install -r requirements.txt
```

## 16. How to Run

```bash
streamlit run app.py
```

Runs identically locally and on Streamlit Community Cloud. Upload all fourteen files —
`app.py`, `models.py`, `data_loader.py`, `classifier.py`, `analytics.py`,
`context_engine.py`, `explanation_engine.py`, `question_engine.py`, `safety.py`,
`visit_brief.py`, `ui.py`, `lab_tests.json`, `scenarios.json`, `test_medexplain.py`,
plus `requirements.txt` and `README.md` — directly to the repository root. No folders.

## 17. Running Tests

```bash
pytest test_medexplain.py -v
```

92 tests. Importing `app.py` never triggers Streamlit UI execution (guarded under
`if __name__ == "__main__":`), so every engine can be tested in isolation as well as
through full `AppTest` UI runs.

## 18. Engineering Audit

| Component | File | Technology | Runtime purpose | Visible effect on product | Automated test |
|---|---|---|---|---|---|
| Medical knowledge base | `lab_tests.json` | JSON | Single source of truth for thresholds, wording, question templates; loaded every run | Every number and sentence in results/explanations/questions | `test_valid_lab_json_loads`, `test_all_eight_tests_validate` |
| Scenario dataset | `scenarios.json` | JSON | Single source of truth for the 12 demo patients, incl. `context_tags` | Scenario picker content | `test_valid_scenarios_json_loads`, `test_all_twelve_scenarios_validate` |
| Configuration validation | `models.py`, `data_loader.py` | Pydantic | Rejects malformed JSON at load time (bad thresholds, bad sex, negative values, duplicate ids) rather than continuing silently | App refuses to start on bad config (`ConfigurationError`) | `test_invalid_lab_schema_rejected_*` (2), `test_invalid_scenario_schema_rejected_*` (3), `test_missing_json_file_raises_configuration_error` |
| Classifier | `classifier.py` | Python | Deterministic threshold comparison, sex-aware | Every 🟢/🟡/🔴 status shown | `test_classifier_*` (7 tests) |
| Results table / counts | `analytics.py` | Pandas | Builds the DataFrame that drives sort order, status counts, summary headline | The results table and the 🟢🟡🔴 metric row | `test_pandas_*` (5 tests) |
| Trend engine | `analytics.py` | Python | Computes increased/decreased/stable/unavailable + absolute/percent change | The "בדיקה קודמת → נוכחית" trend widget text and the trend-aware extra question | `test_trend_*` (7 tests) |
| Trend visualization | `analytics.py` (build) + `ui.py` (render) | Plotly | Two-point figure for any test with a real previous value | The chart shown under a trending result card | `test_trend_chart_is_a_real_plotly_figure_with_correct_data`; existence + absence confirmed live via `AppTest.get('plotly_chart')` during development |
| Context / combination engine | `context_engine.py` | Python (structured rule registry) | Detects 3 cross-test patterns, returns `ContextFinding` models | The "התמונה הכוללת" callout; changes questions and Visit Brief | `test_context_*` (6 tests), incl. explicit alone-vs-combined behavioral difference |
| Explanation engine | `explanation_engine.py` | Python | Turns classification + trend + context into patient wording | Every sentence in a result card except the raw number | `test_context_integration_text_differs_per_card`, `test_safety_all_generated_explanations_pass_safety_check` |
| Question engine | `question_engine.py` | Python | Ranked, deduplicated, tag/trend/combination-aware question selection | "מה כדאי לשאול את הרופא?" on every card and in the Visit Brief | `test_questions_*` (5 tests) |
| Safety engine | `safety.py` | Python | Deterministic prohibited-phrase check + fallback substitution | Guarantees no diagnostic/treatment language ever reaches the screen | `test_safety_*` (4 tests, incl. all 14 phrases individually + full-scenario sweep) |
| Visit Brief | `visit_brief.py` | Python (Pydantic `VisitBrief`) | Reassembles classifier/trend/context/question output into 5 sections | The "הכינו אותי לשיחה עם הרופא/ה" output | `test_visit_brief_*` (5 tests) |
| Presentation | `ui.py` | Streamlit | Renders already-analyzed data; contains no medical logic | The entire visible product | `test_all_seven_pages_render`, `test_all_twelve_scenarios_render`, HTML-safety checks |
| Orchestration | `app.py` | Streamlit + Python | Wires every module above into one pipeline (`analyze_patient`) per request | N/A (structural) | Covered indirectly by every UI-regression test, which exercises the full `app.py` flow |
| Test suite | `test_medexplain.py` | pytest | 92 tests across every module above | — | Run at delivery time — see Section 8 |

---

**This prototype is for educational demonstration only and is not a medical device.**
