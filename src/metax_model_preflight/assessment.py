"""Pure projection from public stage results to layered preflight decisions.

Rule findings and internal stages deliberately keep using ``Status``.  This
module gives the public assessment layer its own vocabularies without teaching
the rule engine that values such as ``SUPPORTED`` or ``NOT_RUN`` are generic
rule outcomes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .models import Status


class ComponentStatus(str, Enum):
    """Status of a static-model or environment-match component."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class CapabilityMatch(str, Enum):
    """Whether authoritative capability data covers the exact request."""

    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNDECLARED = "UNDECLARED"


class RuntimeOutcome(str, Enum):
    """Outcome of one explicitly identified runtime path."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_RUN = "NOT_RUN"


class FinalDecision(str, Enum):
    """Strength-limited conclusion derived from the component assessment."""

    BLOCKED = "BLOCKED"
    UNKNOWN = "UNKNOWN"
    NO_KNOWN_BLOCKER = "NO_KNOWN_BLOCKER"
    OBSERVED_RUNTIME_PASS = "OBSERVED_RUNTIME_PASS"


@dataclass(frozen=True)
class ComponentAssessment:
    """The five independently reported components in the layered contract."""

    static_model: ComponentStatus
    environment_match: ComponentStatus
    capability_match: CapabilityMatch
    runtime_smoke_eager: RuntimeOutcome
    runtime_default_path: RuntimeOutcome

    def to_dict(self) -> dict[str, str]:
        return {
            "static_model": self.static_model.value,
            "environment_match": self.environment_match.value,
            "capability_match": self.capability_match.value,
            "runtime_smoke_eager": self.runtime_smoke_eager.value,
            "runtime_default_path": self.runtime_default_path.value,
        }


@dataclass(frozen=True)
class AssessmentResult:
    """Layered components plus the final, evidence-bounded decision."""

    components: ComponentAssessment
    final_decision: FinalDecision
    reason_code: str
    summary: str

    def to_dict(self) -> dict[str, str]:
        return {
            **self.components.to_dict(),
            "final_decision": self.final_decision.value,
            "reason_code": self.reason_code,
            "summary": self.summary,
        }


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _stage(
    stages: Mapping[str, Any],
    *names: str,
) -> Mapping[str, Any] | None:
    for name in names:
        if name not in stages:
            continue
        value = stages[name]
        if isinstance(value, Mapping):
            return value
        return {"status": value}
    return None


def _raw_status(stage: Mapping[str, Any] | None) -> str:
    if stage is None:
        return ""
    value = stage.get("status")
    value = getattr(value, "value", value)
    return str(value).upper() if value is not None else ""


def _component_status(stage: Mapping[str, Any] | None) -> ComponentStatus:
    value = _raw_status(stage)
    if value == Status.PASS.value:
        return ComponentStatus.PASS
    if value == Status.FAIL.value:
        return ComponentStatus.FAIL
    return ComponentStatus.UNKNOWN


def _capability_match(stage: Mapping[str, Any] | None) -> CapabilityMatch:
    value = _raw_status(stage)
    if value in {Status.PASS.value, CapabilityMatch.SUPPORTED.value}:
        return CapabilityMatch.SUPPORTED
    if value in {Status.FAIL.value, CapabilityMatch.UNSUPPORTED.value}:
        return CapabilityMatch.UNSUPPORTED
    return CapabilityMatch.UNDECLARED


def _runtime_outcome(
    stage: Mapping[str, Any] | None,
    *,
    missing: RuntimeOutcome,
) -> RuntimeOutcome:
    if stage is None:
        return missing
    value = _raw_status(stage)
    if value == RuntimeOutcome.PASS.value:
        return RuntimeOutcome.PASS
    if value == RuntimeOutcome.FAIL.value:
        return RuntimeOutcome.FAIL
    if value == RuntimeOutcome.NOT_RUN.value:
        return RuntimeOutcome.NOT_RUN

    reason_code = str(stage.get("reason_code") or "").lower()
    if stage.get("executed") is False or reason_code.endswith(".not_run"):
        return RuntimeOutcome.NOT_RUN
    return RuntimeOutcome.UNKNOWN


def _legacy_status(value: Status | str) -> Status:
    raw = getattr(value, "value", value)
    try:
        return Status(str(raw).upper())
    except ValueError:
        return Status.UNKNOWN


def _declares_conflict(
    stages: Mapping[str, Any],
    legacy_summary: str,
) -> bool:
    lowered = legacy_summary.casefold()
    if "conflict" in lowered or "冲突" in lowered:
        return True
    return any(
        str(_mapping(stage).get("reason_code") or "").lower()
        == "evidence.conflict"
        for stage in stages.values()
    )


def _result(
    components: ComponentAssessment,
    decision: FinalDecision,
    reason_code: str,
    summary: str,
) -> AssessmentResult:
    return AssessmentResult(
        components=components,
        final_decision=decision,
        reason_code=reason_code,
        summary=summary,
    )


def assess_public_stages(
    stages: Mapping[str, Any],
    *,
    legacy_status: Status | str,
    legacy_summary: str = "",
) -> AssessmentResult:
    """Project public stages into layered statuses and one final decision.

    The current public names (``environment`` and ``runtime``) and their future
    layered aliases are both accepted.  A missing eager stage is conservative
    ``UNKNOWN`` because current reports are required to contain it.  A missing
    default-path stage is ``NOT_RUN`` during the transition because that path
    does not exist in the 1.0 report contract.

    ``legacy_status`` is used only as an evidence-closure signal.  In
    particular, a runtime phase cannot become ``OBSERVED_RUNTIME_PASS`` when
    the existing pipeline declined to prove the exact target environment.
    """

    static_model = _component_status(_stage(stages, "static_model"))
    environment_match = _component_status(
        _stage(stages, "environment_match", "environment")
    )
    capability_match = _capability_match(_stage(stages, "capability_match"))
    runtime_smoke_eager = _runtime_outcome(
        _stage(stages, "runtime_smoke_eager", "runtime"),
        missing=RuntimeOutcome.UNKNOWN,
    )
    runtime_default_path = _runtime_outcome(
        _stage(stages, "runtime_default_path"),
        missing=RuntimeOutcome.NOT_RUN,
    )
    components = ComponentAssessment(
        static_model=static_model,
        environment_match=environment_match,
        capability_match=capability_match,
        runtime_smoke_eager=runtime_smoke_eager,
        runtime_default_path=runtime_default_path,
    )

    legacy = _legacy_status(legacy_status)
    runtime_outcomes = (runtime_smoke_eager, runtime_default_path)
    runtime_passed = RuntimeOutcome.PASS in runtime_outcomes
    runtime_failed = RuntimeOutcome.FAIL in runtime_outcomes
    runtime_unknown = RuntimeOutcome.UNKNOWN in runtime_outcomes
    non_runtime_blocker = (
        static_model is ComponentStatus.FAIL
        or environment_match is ComponentStatus.FAIL
        or capability_match is CapabilityMatch.UNSUPPORTED
    )

    if _declares_conflict(stages, legacy_summary) or (
        runtime_passed and non_runtime_blocker
    ):
        return _result(
            components,
            FinalDecision.UNKNOWN,
            "evidence.conflict",
            legacy_summary
            or "Runtime evidence conflicts with a deterministic preflight result.",
        )

    if non_runtime_blocker or runtime_failed or legacy is Status.FAIL:
        return _result(
            components,
            FinalDecision.BLOCKED,
            "decision.blocked",
            legacy_summary or "A deterministic preflight blocker was found.",
        )

    # An attempted path with incomplete or unclassified evidence must not be
    # hidden by a different path's success.
    if runtime_unknown:
        return _result(
            components,
            FinalDecision.UNKNOWN,
            "decision.insufficient_evidence",
            legacy_summary or "Runtime evidence is incomplete or unclassified.",
        )

    if runtime_passed:
        if legacy is Status.PASS:
            return _result(
                components,
                FinalDecision.OBSERVED_RUNTIME_PASS,
                "decision.observed_runtime_pass",
                (
                    "The exact recorded model, environment, and parameters "
                    "completed a bounded runtime check."
                ),
            )
        return _result(
            components,
            FinalDecision.UNKNOWN,
            "decision.insufficient_evidence",
            legacy_summary
            or "Runtime passed, but the exact target evidence was not closed.",
        )

    runtimes_not_run = all(
        outcome is RuntimeOutcome.NOT_RUN for outcome in runtime_outcomes
    )
    if (
        legacy is not Status.PASS
        and static_model is ComponentStatus.PASS
        and environment_match is ComponentStatus.PASS
        and capability_match
        in {CapabilityMatch.SUPPORTED, CapabilityMatch.UNDECLARED}
        and runtimes_not_run
    ):
        return _result(
            components,
            FinalDecision.NO_KNOWN_BLOCKER,
            "decision.no_known_blocker",
            "Static and known compatibility checks found no deterministic blocker.",
        )

    return _result(
        components,
        FinalDecision.UNKNOWN,
        "decision.insufficient_evidence",
        legacy_summary or "The available evidence is insufficient for a stronger decision.",
    )
