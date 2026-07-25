"""Dependency-free domain models shared by all preflight stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Status(str, Enum):
    """A deliberately strict three-state result."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class Stage(str, Enum):
    RESOLUTION = "resolution"
    MODEL = "model"
    CAPABILITY = "capability"
    ENVIRONMENT = "environment"
    RUNTIME = "runtime"
    EVIDENCE = "evidence"


@dataclass(frozen=True)
class Finding:
    rule_id: str
    status: Status
    stage: Stage
    summary: str
    details: str = ""
    suggestion: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["status"] = self.status.value
        value["stage"] = self.stage.value
        return value


@dataclass
class StageResult:
    name: Stage
    status: Status
    required: bool
    executed: bool
    summary: str
    findings: list[Finding] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name.value,
            "status": self.status.value,
            "required": self.required,
            "executed": self.executed,
            "summary": self.summary,
            "duration_ms": self.duration_ms,
            "findings": [item.to_dict() for item in self.findings],
            "evidence": self.evidence,
        }


def aggregate_status(stages: list[StageResult]) -> Status:
    """Aggregate required stages without ever promoting missing evidence to PASS."""

    required = [stage for stage in stages if stage.required]
    if any(stage.status is Status.FAIL for stage in required):
        return Status.FAIL
    if any(
        not stage.executed or stage.status is Status.UNKNOWN
        for stage in required
    ):
        return Status.UNKNOWN
    return Status.PASS


def aggregate_findings(findings: list[Finding], *, empty: Status = Status.UNKNOWN) -> Status:
    if any(item.status is Status.FAIL for item in findings):
        return Status.FAIL
    if any(item.status is Status.UNKNOWN for item in findings):
        return Status.UNKNOWN
    if findings:
        return Status.PASS
    return empty

