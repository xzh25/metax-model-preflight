from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from metax_model_preflight.runtime.classifier import classify_runtime_error

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover - the project deliberately keeps this optional
    Draft202012Validator = None  # type: ignore[assignment,misc]
    FormatChecker = None  # type: ignore[assignment,misc]


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_CASE_DIR = ROOT / "cases" / "historical"
OBSERVED_CASE_DIR = ROOT / "cases" / "observed"
SCHEMA_PATH = ROOT / "schemas" / "regression-case.schema.json"
HISTORICAL_CASE_PATHS = sorted(HISTORICAL_CASE_DIR.glob("CASE-*.json"))
OBSERVED_CASE_PATHS = sorted(OBSERVED_CASE_DIR.glob("CASE-*.json"))
CASE_PATHS = [*HISTORICAL_CASE_PATHS, *OBSERVED_CASE_PATHS]

TOP_LEVEL_KEYS = {
    "$schema",
    "schema_version",
    "case_id",
    "title",
    "description",
    "kind",
    "authority",
    "provenance",
    "model",
    "environment",
    "capability",
    "execution",
    "expected",
    "metrics",
    "artifacts",
    "tags",
    "extensions",
}
CASE_ID = re.compile(r"^CASE-[A-Z0-9][A-Z0-9-]{2,63}$")
FORBIDDEN_TEXT = re.compile(
    r"(?:\bhf_[A-Za-z0-9]{16,}\b|password\s*[:=]|authorization\s*[:=]|"
    r"root\+vm-|/home/|/data/)",
    re.IGNORECASE,
)
IPV4_SHAPED_TEXT = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
SCHEMA_TO_CLASSIFIER = {
    "configuration_error": "CONFIGURATION",
    "kernel_missing": "KERNEL_MISSING",
    "weight_layout_mismatch": "WEIGHT_LAYOUT",
    "out_of_memory": "OUT_OF_MEMORY",
    "runtime_error": "UNCLASSIFIED_RUNTIME",
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict), f"{path} must contain one JSON object"
    return value


@pytest.mark.historical
def test_historical_case_set_is_bounded_and_unique() -> None:
    assert 5 <= len(HISTORICAL_CASE_PATHS) <= 8
    case_ids = [_load(path)["case_id"] for path in HISTORICAL_CASE_PATHS]
    assert len(case_ids) == len(set(case_ids))


@pytest.mark.historical
def test_observed_case_set_is_present_and_all_case_ids_are_unique() -> None:
    assert len(OBSERVED_CASE_PATHS) >= 2
    case_ids = [_load(path)["case_id"] for path in CASE_PATHS]
    assert len(case_ids) == len(set(case_ids))


@pytest.mark.historical
@pytest.mark.parametrize("path", CASE_PATHS, ids=lambda path: path.stem)
def test_dependency_free_case_contract_and_sanitization(path: Path) -> None:
    case = _load(path)
    assert set(case) == TOP_LEVEL_KEYS
    assert case["schema_version"] == "1.0.0"
    assert CASE_ID.fullmatch(case["case_id"])
    assert case["case_id"] == path.stem
    assert case["expected"]["final_status"] in {"PASS", "FAIL", "UNKNOWN"}
    assert case["expected"]["runtime_error_category"] in {
        None,
        *SCHEMA_TO_CLASSIFIER,
    }
    assert len(case["tags"]) == len(set(case["tags"]))
    if case["kind"] == "historical_failure":
        assert case["expected"]["final_status"] == "FAIL"
        assert "failure_recall" in case["metrics"]
    elif case["kind"] == "known_good":
        assert case["expected"]["final_status"] == "PASS"
        assert "false_block_rate" in case["metrics"]

    serialized = json.dumps(case, ensure_ascii=False)
    assert not FORBIDDEN_TEXT.search(serialized)
    version_values = json.dumps(
        case["environment"]["software_versions"],
        ensure_ascii=False,
    )
    allowed_version_shapes = set(IPV4_SHAPED_TEXT.findall(version_values))
    assert set(IPV4_SHAPED_TEXT.findall(serialized)) <= allowed_version_shapes


@pytest.mark.historical
@pytest.mark.parametrize("path", CASE_PATHS, ids=lambda path: path.stem)
def test_historical_case_matches_json_schema_when_available(path: Path) -> None:
    if Draft202012Validator is None or FormatChecker is None:
        pytest.skip("jsonschema is optional and is not installed")

    schema = _load(SCHEMA_PATH)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(_load(path)), key=lambda error: list(error.path))
    formatted = [
        f"{'/'.join(str(item) for item in error.path) or '<root>'}: {error.message}"
        for error in errors
    ]
    assert not formatted, "\n".join(formatted)


@pytest.mark.historical
@pytest.mark.parametrize(
    "path",
    [path for path in CASE_PATHS if "classifier" in _load(path)["extensions"]],
    ids=lambda path: path.stem,
)
def test_historical_runtime_classifier_expectation(path: Path) -> None:
    case = _load(path)
    expectation = case["extensions"]["classifier"]
    result = classify_runtime_error(expectation["input"])

    assert result["category"] == expectation["expected_category"]
    assert result["status"] == expectation["expected_status"]
    schema_category = case["expected"]["runtime_error_category"]
    assert SCHEMA_TO_CLASSIFIER[schema_category] == expectation["expected_category"]


@pytest.mark.historical
@pytest.mark.parametrize(
    "path",
    OBSERVED_CASE_PATHS,
    ids=lambda path: path.stem,
)
def test_observed_known_good_case_records_pinned_runtime_pass(path: Path) -> None:
    case = _load(path)
    observation = case["extensions"]["observation"]

    assert case["kind"] == "known_good"
    assert case["authority"] == "observed"
    assert case["model"]["source_kind"] == "huggingface"
    assert re.fullmatch(r"[0-9a-f]{40}", case["model"]["revision"])
    assert case["model"]["structure_fingerprint"]["algorithm"] == "sha256"
    assert case["environment"]["gpu_models"] == ["MetaX C500"]
    assert case["environment"]["minimum_device_count"] == 1
    assert case["environment"]["minimum_memory_gib"] == 64
    assert case["expected"]["stage_statuses"]["runtime"] == "PASS"
    assert observation["report_status"] == "PASS"
    assert observation["runtime_status"] == "PASS"
    assert observation["tensor_parallel_size"] == 1
    assert any(
        artifact["artifact_id"].endswith("evidence-manifest")
        and artifact["digest"] is not None
        for artifact in case["artifacts"]
    )
