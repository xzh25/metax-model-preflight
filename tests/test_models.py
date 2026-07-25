from __future__ import annotations

import unittest

from metax_model_preflight.models import (
    Finding,
    Stage,
    StageResult,
    Status,
    aggregate_status,
)


class StatusTests(unittest.TestCase):
    def _stage(self, status: Status, *, executed: bool = True) -> StageResult:
        return StageResult(
            name=Stage.MODEL,
            status=status,
            required=True,
            executed=executed,
            summary="test",
        )

    def test_fail_dominates(self) -> None:
        self.assertEqual(
            aggregate_status([self._stage(Status.UNKNOWN), self._stage(Status.FAIL)]),
            Status.FAIL,
        )

    def test_required_unknown_is_never_promoted(self) -> None:
        self.assertEqual(aggregate_status([self._stage(Status.UNKNOWN)]), Status.UNKNOWN)
        self.assertEqual(
            aggregate_status([self._stage(Status.PASS, executed=False)]),
            Status.UNKNOWN,
        )

    def test_all_required_evidence_can_pass(self) -> None:
        self.assertEqual(
            aggregate_status([self._stage(Status.PASS), self._stage(Status.PASS)]),
            Status.PASS,
        )

    def test_finding_serialization_uses_strings(self) -> None:
        finding = Finding(
            rule_id="TEST",
            status=Status.PASS,
            stage=Stage.MODEL,
            summary="ok",
        )
        self.assertEqual(finding.to_dict()["status"], "PASS")
        self.assertEqual(finding.to_dict()["stage"], "model")


if __name__ == "__main__":
    unittest.main()

