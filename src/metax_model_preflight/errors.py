"""Expected errors that should become findings instead of tracebacks."""

from __future__ import annotations


class PreflightError(Exception):
    code = "preflight.error"

    def __init__(self, message: str, *, suggestion: str = "") -> None:
        super().__init__(message)
        self.suggestion = suggestion


class ModelResolutionError(PreflightError):
    code = "model.resolution"


class ModelInspectionError(PreflightError):
    code = "model.inspection"


class CapabilityError(PreflightError):
    code = "capability.invalid"


class EvidenceError(PreflightError):
    code = "evidence.invalid"

