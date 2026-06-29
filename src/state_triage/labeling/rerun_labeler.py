from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from state_triage.interfaces.base import LabelStrategyABC


@dataclass(slots=True)
class RerunLabelStrategy(LabelStrategyABC):
    rerun_count: int = 8
    # Flaky if the primary run failed and at least one rerun passes within the budget.
    # This matches common CI practice: "non-reproducible failure under reruns".
    definition: str = "any_pass"  # {"any_pass", "mixed"}
    label_rule_version: str = "v2-r8-any-pass"

    def generate_label(self, run_id: str, rerun_results: list[str]) -> dict[str, Any]:
        if len(rerun_results) != self.rerun_count:
            return {
                "run_id": run_id,
                "flaky_label": -1,
                "label_status": "invalid",
                "rerun_count": len(rerun_results),
                "label_rule_version": self.label_rule_version,
            }

        unique = set(rerun_results)
        if not unique.issubset({"pass", "fail"}):
            return {
                "run_id": run_id,
                "flaky_label": -1,
                "label_status": "invalid",
                "rerun_count": len(rerun_results),
                "label_rule_version": self.label_rule_version,
            }

        if self.definition == "any_pass":
            label = 1 if "pass" in unique else 0
        elif self.definition == "mixed":
            # Legacy: flaky iff reruns include both pass and fail (excluding the primary failure outcome).
            label = 1 if unique == {"pass", "fail"} else 0
        else:
            raise ValueError(f"Unsupported definition: {self.definition}")
        return {
            "run_id": run_id,
            "flaky_label": label,
            "label_status": "valid",
            "rerun_count": len(rerun_results),
            "label_rule_version": self.label_rule_version,
        }

    def validate(self, label_record: dict[str, Any]) -> bool:
        required = {"run_id", "flaky_label", "label_status", "rerun_count", "label_rule_version"}
        if not required.issubset(set(label_record)):
            return False
        if label_record["label_status"] == "valid" and label_record["flaky_label"] not in {0, 1}:
            return False
        if label_record["label_status"] == "invalid" and label_record["flaky_label"] != -1:
            return False
        return True
