"""
classifier.py
--------------
The deterministic, rule-based classification engine.

No language model is involved in deciding whether a value is normal,
borderline or abnormal -- only explicit numeric comparisons against
thresholds resolved from a validated LabDefinition (models.py), loaded via
data_loader.py. The same input always produces the same output.
"""

from __future__ import annotations

from typing import Optional

from models import ClassifiedLabResult, LabDefinition, LabThresholds, RawLabResult, Sex


class ValidationError(Exception):
    """Raised when a raw patient-entered lab value cannot be safely used.

    (Distinct from pydantic.ValidationError, which guards configuration
    integrity in data_loader.py -- this one guards patient input.)
    """


def validate_lab_value(test_key: str, raw_value, lab_defs: dict[str, LabDefinition]) -> float:
    """Validate a raw (possibly string) input value for a given test.

    Raises ValidationError with a calm Hebrew message: unknown test, missing
    value, non-numeric input, or an impossible (negative / absurd) value.
    """
    if test_key not in lab_defs:
        raise ValidationError(f"בדיקה לא מוכרת במערכת: {test_key}")
    if raw_value is None or raw_value == "":
        raise ValidationError("לא הוזן ערך לבדיקה זו.")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("הערך שהוזן אינו מספרי. נא להזין מספר בלבד.") from exc
    if value < 0:
        raise ValidationError("לא ניתן להזין ערך שלילי עבור בדיקת מעבדה.")
    if value > 100000:
        raise ValidationError("הערך שהוזן חורג מתחום סביר לבדיקת מעבדה. נא לבדוק את הנתון.")
    return value


def resolve_thresholds(lab_def: LabDefinition, sex: Optional[Sex]) -> LabThresholds:
    """Resolve the applicable LabThresholds for a test given the patient's
    sex. For sex-specific tests with unknown sex, falls back conservatively
    to the female thresholds (the narrower of the two in this dataset)
    rather than guessing.
    """
    if not lab_def.sex_specific:
        return lab_def.thresholds  # type: ignore[return-value]  # already narrowed by model validator
    if sex in ("male", "female"):
        return getattr(lab_def.thresholds, sex)
    return lab_def.thresholds.female  # type: ignore[union-attr]


def resolve_reference_text(lab_def: LabDefinition, sex: Optional[Sex]) -> str:
    if isinstance(lab_def.reference_text, dict):
        if sex in ("male", "female"):
            return lab_def.reference_text.get(sex, "")
        return lab_def.reference_text.get("female", lab_def.reference_text.get("male", ""))
    return lab_def.reference_text


def classify_lab_value(
    test_key: str,
    value: float,
    lab_defs: dict[str, LabDefinition],
    sex: Optional[Sex] = None,
    age: Optional[int] = None,  # reserved for future age-specific ranges
) -> dict:
    """Classify a single validated numeric lab value against the resolved
    thresholds for that test.

    Returns: {"status", "direction", "value", "unit", "reference_text", "test_key"}
    """
    if test_key not in lab_defs:
        raise ValidationError(f"בדיקה לא מוכרת במערכת: {test_key}")

    lab_def = lab_defs[test_key]
    th = resolve_thresholds(lab_def, sex)
    direction_support = lab_def.direction

    status, direction = "normal", "normal"

    if direction_support in ("both", "low_only"):
        if th.abnormal_low_max is not None and value < th.abnormal_low_max:
            status, direction = "abnormal", "low"
        elif th.normal_min is not None and value < th.normal_min:
            status, direction = "borderline", "low"

    if status == "normal" and direction_support in ("both", "high_only"):
        if th.abnormal_high_min is not None and value >= th.abnormal_high_min:
            status, direction = "abnormal", "high"
        elif th.normal_max is not None and value > th.normal_max:
            status, direction = "borderline", "high"

    return {
        "status": status,
        "direction": direction,
        "value": value,
        "unit": lab_def.unit,
        "reference_text": resolve_reference_text(lab_def, sex),
        "test_key": test_key,
    }


def classify_patient_results(
    results: list[RawLabResult],
    lab_defs: dict[str, LabDefinition],
    sex: Optional[Sex] = None,
    age: Optional[int] = None,
) -> list[ClassifiedLabResult]:
    """Classify a full set of a patient's entered/scenario lab results into
    validated ClassifiedLabResult models.

    Unknown test keys are skipped safely rather than raising, so a bad
    scenario entry never crashes the app.
    """
    classified: list[ClassifiedLabResult] = []
    for result in results:
        if result.test_key not in lab_defs:
            continue
        lab_def = lab_defs[result.test_key]
        outcome = classify_lab_value(result.test_key, result.value, lab_defs, sex=sex, age=age)
        classified.append(
            ClassifiedLabResult(
                test_key=result.test_key,
                name_he=lab_def.name_he,
                abbreviation=lab_def.abbreviation,
                value=result.value,
                unit=outcome["unit"],
                status=outcome["status"],
                direction=outcome["direction"],
                reference_text=outcome["reference_text"],
                previous_value=result.previous_value,
            )
        )
    return classified
