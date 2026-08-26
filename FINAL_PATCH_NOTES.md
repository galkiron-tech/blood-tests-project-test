# FINAL_PATCH_NOTES.md

Patch generated after a full evaluator-style product audit. Only the six files listed
below changed. Everything else in the repository — including `app.py` and every
medical-content file — is untouched. Replace these six files in your existing
repository; no folders, filenames, or the Streamlit entry point (`app.py`) changed.

**Test count: 101 passed, 0 failed** (92 pre-existing tests + 9 new regression tests
for the fixes in this patch). Run with `pytest test_medexplain.py -v` to reproduce.

---

## The headline fix: RTL numeric reversal (P0)

**What you saw:** In the Visit Brief, trend lines rendered as something resembling
`ferritin: 347.0 < 750.0` — numbers that looked reversed or backwards, and an English
internal key ("ferritin") instead of the Hebrew test name.

**What it actually was, confirmed (not guessed):** I installed `python-bidi`, a real
implementation of the Unicode Bidi Algorithm — the same algorithm every browser uses —
and tested the exact string pattern used in the code:

```
Source: "טווח: 4.0–10.0"
Visual (as a browser would render it): "10.0–4.0 :חווט"
```

The two numbers in a range visually swap position whenever they sit next to Hebrew text
with no bidi isolation. This is a well-known, well-documented class of RTL web bug —
not specific to Streamlit. It affects **any reference range containing two numbers**
next to Hebrew text (confirmed present in the WBC, Hemoglobin, and Ferritin reference
ranges), and separately, the Visit Brief's `previous ← current` pattern had the same
risk plus the wrong-label bug.

**The fix:** every number now renders inside `<bdi dir="ltr">...</bdi>` — the HTML5
element built specifically for this problem, supported in all evergreen browsers — and
the Visit Brief trend line was rewritten to use explicit labels instead of a symbol
between two numbers, exactly as you suggested:

```
בדיקה קודמת: 11.8 גרם/ד"ל  |  בדיקה נוכחית: 10.4 גרם/ד"ל
```

instead of the old `{test_key}: {previous} ← {current}`.

**How to verify on the website:** Go to "התוצאות שלי" → pick a scenario with a trend
(e.g. "המוגלובין נמוך + פריטין נמוך — מאיה טל" or the "שינוי לאורך זמן" demo on the
home page) → click "🗒️ הכינו אותי לשיחה עם הרופא/ה" → look at the "מגמות" section. It
should read the Hebrew test name with clearly labeled, correctly-ordered values.

---

## Files changed

### `ui.py` (the main patch)
- Added `_isolate_numbers()` and `_safe_value()` helpers that wrap numeric content in
  `<bdi dir="ltr">` before it's ever placed next to Hebrew text.
- Fixed the Visit Brief trends section: uses the trend's Hebrew display name instead of
  the raw `test_key`, and the labeled `בדיקה קודמת: X | בדיקה נוכחית: Y` pattern instead
  of a value-arrow-value construct.
- `render_trends_section()`: the trend dashboard now shows explicit, bidi-safe
  previous/current text above each chart, not just a caption — the trend is readable
  before you even look at the Plotly chart.
- `render_explanation_card()`: added a new **"🔍 למה התוצאה סומנה?"** expander per
  finding — shows current value, the configured reference range (isolated), and the
  resulting classification, in plain Hebrew with no developer terminology. Demonstrates
  deterministic, auditable classification.
- `render_normal_results()`: when every tested result is normal, adds an explicit
  one-line caption that a normal panel doesn't establish overall health.
- `render_visit_brief()`: headings aligned to your suggested wording ("עיקרי הדברים",
  "ממצאים שכדאי לשקול יחד", "מגמות", "שאלות מומלצות לרופא/ה", "מידע שכדאי להביא"), and
  a small print hint added.
- `inject_css()`: added a `@media print` block — hides the sidebar, buttons, and
  expander toggles when printing, so Ctrl+P / Cmd+P on the "הכנה לרופא" page produces a
  clean printout of the Visit Brief content itself. No PDF library, no new dependency
  beyond the CSS already being injected.
- `render_results_table()`'s reference-range cell also isolated, for correctness —
  note this function isn't currently called from `app.py` (dropped in an earlier
  restructure, unrelated to this patch); fixed anyway since the function still exists
  and reference ranges may be surfaced through it again later.

**How to verify:** "התוצאות שלי" → any scenario with a borderline/abnormal finding →
expand "🔍 למה התוצאה סומנה?" on any result card. "איך זה עובד" demo → "שינוי לאורך
זמן" → look at the trend card text above the chart. "הכנה לרופא" → look for the print
hint line and try Ctrl+P.

### `explanation_engine.py`
- One-line addition: `generate_explanation()` now includes `reference_text` in its
  returned dict. This value already existed on `ClassifiedLabResult` — it just wasn't
  being passed through. Required so `ui.py` can build the explainability panel without
  recomputing anything.

**How to verify:** Indirect — enables the explainability panel above. No standalone
visible change.

### `analytics.py`
- `analyze_trend()` / `analyze_trends()` now accept and populate a `display_name`
  field on the `TrendResult` they build (from `ClassifiedLabResult.name_he`, which
  already existed). Required so the Visit Brief can show "המוגלובין" instead of
  "hemoglobin".

**How to verify:** Indirect — enables the Visit Brief display-name fix above.

### `models.py`
- One-line addition: `TrendResult` gained an optional `display_name: str = ""` field.
  Backward compatible — every existing construction of `TrendResult` still works
  unchanged; the field simply defaults to empty if not supplied.

**How to verify:** `pytest test_medexplain.py` — all Pydantic/JSON validation tests
still pass unchanged.

### `test_medexplain.py`
- 9 new tests: a permanent record that the bidi bug is real (so nobody strips the
  isolation markup later without knowing why), that the Visit Brief now uses display
  names and isolated/labeled values, that the explainability panel appears and is
  bidi-safe for every scenario that has a flagged finding, that it never leaks
  developer terminology (Pydantic/JSON/DataFrame/file names), that the all-normal case
  states its limitation explicitly, and that the print hint and explicit trend values
  are present.

### `requirements.txt`
- Added `python-bidi>=0.4` — used only by the new test that empirically verifies the
  bidi bug and its fix. Not a runtime dependency of the app itself.

---

## Explicitly NOT changed

`app.py`, `data_loader.py`, `classifier.py`, `context_engine.py`, `question_engine.py`,
`safety.py`, `visit_brief.py`, `lab_tests.json`, `scenarios.json`, `README.md` — byte
for byte identical to what you already have. Confirmed via `diff` before packaging this
patch. No file was renamed, no folder was created, no architecture changed.

---

## Full final acceptance checklist (all confirmed this session, not assumed)

| Check | Result |
|---|---|
| `app.py` still runs as entry point | ✅ unchanged |
| All imports resolve | ✅ syntax + import checked on every changed file |
| JSON files load | ✅ unchanged, still validated by Pydantic |
| Pydantic validation works | ✅ new `display_name` field is backward compatible |
| All 12 scenarios work | ✅ full dashboard + Visit Brief re-tested for each |
| Manual input works | ✅ guided flow re-tested |
| Context (combination) demo works | ✅ ferritin-alone vs. combined re-verified |
| Trend demo shows Plotly | ✅ chart presence re-confirmed (1 chart, correct data) |
| Visit Brief works | ✅ re-tested for all 12 scenarios |
| Numbers render correctly in RTL | ✅ fixed and covered by new regression tests |
| No raw HTML leakage | ✅ re-verified with the CommonMark-parser check across all 12 scenarios + briefs |
| pytest passes | ✅ **101 passed, 0 failed** |
| No existing capability removed | ✅ confirmed via `diff` — all 10 untouched files are byte-identical |

## Gap items considered but not implemented

The P2 items not listed above (further cosmetic polish beyond the two included) were
not pursued, per your instruction not to implement P2 unless extremely low-risk and
free. The two P2 items that were essentially free (Visit Brief heading wording,
all-normal limitation note) are included above.
