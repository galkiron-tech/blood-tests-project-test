"""
models.py
----------
Pydantic data models: the typed contract every other module relies on.

This is the genuine validation layer, not decoration. lab_tests.json and
scenarios.json are parsed into these models by data_loader.py, and a
malformed file (wrong type, missing required field, negative value where a
positive one is required, threshold ordering that doesn't make sense, an
unsupported sex value, etc.) raises a pydantic.ValidationError at load time
-- the application does not silently continue with bad configuration.

Everything downstream of data_loader.py works with these typed models, not
raw dictionaries.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, RootModel, field_validator, model_validator

# ---------------------------------------------------------------------------
# Shared literal types
# ---------------------------------------------------------------------------

Sex = Literal["male", "female"]
ThresholdDirection = Literal["both", "high_only", "low_only"]
ClassificationBand = Literal["normal", "borderline", "abnormal"]
ConcernDirection = Literal["low", "high", "normal"]
TrendDirection = Literal["increased", "decreased", "stable", "unavailable"]


# ---------------------------------------------------------------------------
# Structured laboratory knowledge (lab_tests.json)
# ---------------------------------------------------------------------------

class LabThresholds(BaseModel):
    """Numeric classification boundaries for one test (one sex, if
    sex-specific). A missing bound simply means that side is never
    evaluated -- see classifier.py for how these are applied.
    """

    abnormal_low_max: Optional[float] = None
    normal_min: Optional[float] = None
    normal_max: Optional[float] = None
    abnormal_high_min: Optional[float] = None

    @model_validator(mode="after")
    def _bounds_must_be_ordered(self) -> "LabThresholds":
        ordered = [
            ("abnormal_low_max", self.abnormal_low_max),
            ("normal_min", self.normal_min),
            ("normal_max", self.normal_max),
            ("abnormal_high_min", self.abnormal_high_min),
        ]
        present = [(name, value) for name, value in ordered if value is not None]
        for (name_a, value_a), (name_b, value_b) in zip(present, present[1:]):
            if value_a > value_b:
                raise ValueError(
                    f"Threshold ordering is invalid: {name_a}={value_a} must be <= {name_b}={value_b}"
                )
        return self


class SexSpecificThresholds(BaseModel):
    male: LabThresholds
    female: LabThresholds


class LabDefinition(BaseModel):
    """One supported laboratory test, as validated from lab_tests.json."""

    key: str
    name_he: str
    abbreviation: str
    unit: str
    sex_specific: bool
    direction: ThresholdDirection
    thresholds: Union[LabThresholds, SexSpecificThresholds]
    reference_text: Union[str, dict[Sex, str]]
    what_it_measures: str
    possible_reasons: dict[str, list[str]] = Field(default_factory=dict)
    urgency: dict[str, str] = Field(default_factory=dict)
    questions: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _thresholds_shape_matches_sex_specific_flag(self) -> "LabDefinition":
        if self.sex_specific and not isinstance(self.thresholds, SexSpecificThresholds):
            raise ValueError(f"'{self.key}' is sex_specific=True but thresholds is not split by male/female")
        if not self.sex_specific and not isinstance(self.thresholds, LabThresholds):
            raise ValueError(f"'{self.key}' is sex_specific=False but thresholds is split by sex")
        if self.sex_specific and not isinstance(self.reference_text, dict):
            raise ValueError(f"'{self.key}' is sex_specific=True but reference_text is not split by male/female")
        return self


class LabDefinitionSet(RootModel[dict[str, LabDefinition]]):
    """The full validated contents of lab_tests.json.

    A RootModel, not a wrapping BaseModel, because the JSON file itself is a
    flat object keyed directly by test key (e.g. {"wbc": {...}, ...}) -- this
    validates that exact shape rather than requiring the file to add a
    wrapper key.
    """

    @model_validator(mode="after")
    def _keys_match_test_key_field(self) -> "LabDefinitionSet":
        for dict_key, definition in self.root.items():
            if dict_key != definition.key:
                raise ValueError(f"lab_tests.json key '{dict_key}' does not match its own 'key' field '{definition.key}'")
        return self


# ---------------------------------------------------------------------------
# Synthetic demonstration scenarios (scenarios.json)
# ---------------------------------------------------------------------------

class Scenario(BaseModel):
    id: str
    title: str
    name: str
    age: int = Field(gt=0, lt=120)
    sex: Sex
    context: str
    notes: Optional[str] = None
    context_tags: list[str] = Field(default_factory=list)
    values: dict[str, float]
    previous_values: dict[str, float] = Field(default_factory=dict)

    @field_validator("values", "previous_values")
    @classmethod
    def _lab_values_must_be_non_negative(cls, values: dict[str, float]) -> dict[str, float]:
        for test_key, value in values.items():
            if value < 0:
                raise ValueError(f"lab value for '{test_key}' cannot be negative: {value}")
        return values


class ScenarioSet(RootModel[list[Scenario]]):
    """The full validated contents of scenarios.json.

    A RootModel because the file is a bare JSON array, not wrapped in an
    object -- this validates that exact shape.
    """

    @model_validator(mode="after")
    def _ids_must_be_unique(self) -> "ScenarioSet":
        ids = [s.id for s in self.root]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"Duplicate scenario ids found: {duplicates}")
        return self


# ---------------------------------------------------------------------------
# Patient input (manual entry)
# ---------------------------------------------------------------------------

class PatientInput(BaseModel):
    """Structured manual-entry patient info, shared with the scenario path."""

    age: Optional[int] = Field(default=None, gt=0, lt=120)
    sex: Optional[Sex] = None
    notes: Optional[str] = None
    context_tags: list[str] = Field(default_factory=list)


class RawLabResult(BaseModel):
    """One validated raw lab measurement, before classification."""

    test_key: str
    value: float = Field(ge=0, le=100000)
    previous_value: Optional[float] = Field(default=None, ge=0, le=100000)


# ---------------------------------------------------------------------------
# Classification output
# ---------------------------------------------------------------------------

class ClassifiedLabResult(BaseModel):
    """Output of the deterministic classification engine for one test."""

    test_key: str
    name_he: str
    abbreviation: str
    value: float
    unit: str
    status: ClassificationBand
    direction: ConcernDirection
    reference_text: str
    previous_value: Optional[float] = None


# ---------------------------------------------------------------------------
# Trend
# ---------------------------------------------------------------------------

class TrendResult(BaseModel):
    """A structured, deterministic trend comparison for one test."""

    test_key: str
    display_name: str = ""
    previous_value: Optional[float] = None
    current_value: float
    absolute_change: Optional[float] = None
    percent_change: Optional[float] = None
    direction: TrendDirection
    unit: str = ""


# ---------------------------------------------------------------------------
# Context / combination findings
# ---------------------------------------------------------------------------

class ContextFinding(BaseModel):
    """A cross-test or context-tag-driven pattern worth surfacing to the
    patient as part of "the bigger picture" -- never a diagnosis.
    """

    rule_id: str
    matched_tests: list[str]
    priority: int = 1
    headline: str
    patient_message: str
    question_tags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Full patient analysis + visit brief
# ---------------------------------------------------------------------------

class PatientAnalysis(BaseModel):
    """The complete, structured output of the analysis pipeline for one
    patient (scenario or manual input) -- everything ui.py needs to render
    the results experience, with no further backend logic required.
    """

    classified_results: list[ClassifiedLabResult] = Field(default_factory=list)
    trends: dict[str, TrendResult] = Field(default_factory=dict)
    context_findings: list[ContextFinding] = Field(default_factory=list)
    questions_by_test: dict[str, list[str]] = Field(default_factory=dict)
    sex: Optional[Sex] = None
    age: Optional[int] = None
    notes: Optional[str] = None
    context_tags: list[str] = Field(default_factory=list)
    patient_label: Optional[str] = None
    is_synthetic: bool = False


class VisitBrief(BaseModel):
    """The deterministic, patient-facing 'ready for my appointment' summary."""

    key_findings: list[str] = Field(default_factory=list)
    combinations: list[ContextFinding] = Field(default_factory=list)
    trends: list[TrendResult] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    checklist: list[str] = Field(default_factory=list)
