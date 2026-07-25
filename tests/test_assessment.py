from __future__ import annotations

from metax_model_preflight.assessment import (
    CapabilityMatch,
    ComponentStatus,
    FinalDecision,
    RuntimeOutcome,
    assess_public_stages,
)
from metax_model_preflight.models import Status


def _stages(
    *,
    static: str = "PASS",
    environment: str = "PASS",
    capability: str = "UNKNOWN",
    runtime: str = "UNKNOWN",
    runtime_reason: str = "runtime.not_run",
) -> dict[str, object]:
    return {
        "static_model": {"status": static},
        "environment": {"status": environment},
        "capability_match": {"status": capability},
        "runtime": {
            "status": runtime,
            "reason_code": runtime_reason,
        },
    }


def test_clean_static_result_is_no_known_blocker_not_runtime_pass() -> None:
    result = assess_public_stages(
        _stages(),
        legacy_status=Status.UNKNOWN,
        legacy_summary="required runtime evidence is incomplete",
    )

    assert result.components.static_model is ComponentStatus.PASS
    assert result.components.environment_match is ComponentStatus.PASS
    assert result.components.capability_match is CapabilityMatch.UNDECLARED
    assert result.components.runtime_smoke_eager is RuntimeOutcome.NOT_RUN
    assert result.components.runtime_default_path is RuntimeOutcome.NOT_RUN
    assert result.final_decision is FinalDecision.NO_KNOWN_BLOCKER


def test_capability_status_has_a_dedicated_public_vocabulary() -> None:
    supported = assess_public_stages(
        _stages(capability="PASS"),
        legacy_status="UNKNOWN",
    )
    unsupported = assess_public_stages(
        _stages(capability="FAIL"),
        legacy_status="FAIL",
    )

    assert supported.components.capability_match is CapabilityMatch.SUPPORTED
    assert unsupported.components.capability_match is CapabilityMatch.UNSUPPORTED
    assert unsupported.final_decision is FinalDecision.BLOCKED


def test_deterministic_static_failure_blocks() -> None:
    result = assess_public_stages(
        _stages(static="FAIL"),
        legacy_status="FAIL",
        legacy_summary="one or more deterministic checks failed",
    )

    assert result.final_decision is FinalDecision.BLOCKED
    assert result.reason_code == "decision.blocked"


def test_complete_runtime_pass_requires_legacy_evidence_closure() -> None:
    stages = _stages(runtime="PASS", runtime_reason="runtime.passed")

    observed = assess_public_stages(stages, legacy_status=Status.PASS)
    unproven = assess_public_stages(
        stages,
        legacy_status=Status.UNKNOWN,
        legacy_summary="target C500 environment was not proven",
    )

    assert observed.final_decision is FinalDecision.OBSERVED_RUNTIME_PASS
    assert unproven.final_decision is FinalDecision.UNKNOWN


def test_executed_unknown_runtime_is_not_coerced_to_fail_or_not_run() -> None:
    result = assess_public_stages(
        _stages(runtime="UNKNOWN", runtime_reason="runtime.incomplete"),
        legacy_status="UNKNOWN",
    )

    assert result.components.runtime_smoke_eager is RuntimeOutcome.UNKNOWN
    assert result.final_decision is FinalDecision.UNKNOWN


def test_explicit_not_run_and_future_stage_aliases_are_supported() -> None:
    stages = {
        "static_model": {"status": "PASS"},
        "environment_match": {"status": "PASS"},
        "capability_match": {"status": "SUPPORTED"},
        "runtime_smoke_eager": {"status": "NOT_RUN"},
        "runtime_default_path": {"status": "NOT_RUN"},
    }

    result = assess_public_stages(stages, legacy_status="UNKNOWN")

    assert result.components.capability_match is CapabilityMatch.SUPPORTED
    assert result.components.runtime_smoke_eager is RuntimeOutcome.NOT_RUN
    assert result.final_decision is FinalDecision.NO_KNOWN_BLOCKER


def test_missing_required_eager_stage_remains_unknown() -> None:
    stages = {
        "static_model": {"status": "PASS"},
        "environment": {"status": "PASS"},
        "capability_match": {"status": "PASS"},
    }

    result = assess_public_stages(stages, legacy_status="UNKNOWN")

    assert result.components.runtime_smoke_eager is RuntimeOutcome.UNKNOWN
    assert result.components.runtime_default_path is RuntimeOutcome.NOT_RUN
    assert result.final_decision is FinalDecision.UNKNOWN


def test_runtime_pass_and_non_runtime_failure_is_an_evidence_conflict() -> None:
    result = assess_public_stages(
        _stages(static="FAIL", runtime="PASS", runtime_reason="runtime.passed"),
        legacy_status="UNKNOWN",
    )

    assert result.final_decision is FinalDecision.UNKNOWN
    assert result.reason_code == "evidence.conflict"


def test_declared_conflict_dominates_legacy_fail() -> None:
    result = assess_public_stages(
        _stages(static="FAIL"),
        legacy_status="FAIL",
        legacy_summary="runtime passed but conflicts with a deterministic check",
    )

    assert result.final_decision is FinalDecision.UNKNOWN
    assert result.reason_code == "evidence.conflict"


def test_unknown_default_path_is_not_hidden_by_eager_success() -> None:
    stages = {
        **_stages(runtime="PASS", runtime_reason="runtime.passed"),
        "runtime_default_path": {
            "status": "UNKNOWN",
            "reason_code": "runtime_default_path.incomplete",
        },
    }

    result = assess_public_stages(stages, legacy_status="PASS")

    assert result.components.runtime_smoke_eager is RuntimeOutcome.PASS
    assert result.components.runtime_default_path is RuntimeOutcome.UNKNOWN
    assert result.final_decision is FinalDecision.UNKNOWN


def test_result_serialization_uses_plain_public_strings() -> None:
    result = assess_public_stages(_stages(), legacy_status="UNKNOWN")

    assert result.to_dict() == {
        "static_model": "PASS",
        "environment_match": "PASS",
        "capability_match": "UNDECLARED",
        "runtime_smoke_eager": "NOT_RUN",
        "runtime_default_path": "NOT_RUN",
        "final_decision": "NO_KNOWN_BLOCKER",
        "reason_code": "decision.no_known_blocker",
        "summary": (
            "Static and known compatibility checks found no deterministic blocker."
        ),
    }
