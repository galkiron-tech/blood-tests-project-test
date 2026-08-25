"""
data_loader.py
----------------
Loads lab_tests.json and scenarios.json from disk and validates them through
the Pydantic models in models.py. Every other module receives validated,
typed LabDefinition / Scenario objects -- never a raw dict parsed straight
from JSON.

JSON remains the single source of truth for medical test metadata,
thresholds, explanations, question templates, and synthetic scenarios --
none of that is duplicated in Python.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError

from models import LabDefinition, LabDefinitionSet, Scenario, ScenarioSet

BASE_DIR = Path(__file__).resolve().parent


class ConfigurationError(Exception):
    """Raised when lab_tests.json or scenarios.json is missing or fails
    Pydantic validation. The application must fail safely and visibly here
    rather than silently continuing with bad or partial configuration.
    """


def _read_json(filename: str) -> object:
    path = BASE_DIR / filename
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError as exc:
        raise ConfigurationError(
            f"Required data file '{filename}' was not found at {path}. "
            "Make sure it is uploaded in the same directory as app.py."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"Data file '{filename}' is not valid JSON: {exc}") from exc


@lru_cache(maxsize=1)
def load_lab_definitions() -> dict[str, LabDefinition]:
    """Load and validate lab_tests.json, returning {test_key: LabDefinition}.

    Cached: the file is read and validated once per process. Raises
    ConfigurationError (wrapping the underlying pydantic.ValidationError)
    if the file is missing, not valid JSON, or fails schema validation --
    the app does not start with malformed medical configuration.
    """
    raw = _read_json("lab_tests.json")
    try:
        validated = LabDefinitionSet.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"lab_tests.json failed validation:\n{exc}") from exc
    return dict(validated.root)


@lru_cache(maxsize=1)
def load_scenarios() -> list[Scenario]:
    """Load and validate scenarios.json, returning a list of Scenario models.

    Cached: the file is read and validated once per process. Raises
    ConfigurationError if the file is missing, not valid JSON, or fails
    schema validation (e.g. a negative lab value, an unknown sex, a
    duplicate scenario id).
    """
    raw = _read_json("scenarios.json")
    try:
        validated = ScenarioSet.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"scenarios.json failed validation:\n{exc}") from exc
    return list(validated.root)
