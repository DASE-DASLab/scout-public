from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from state_triage.domain.enums import TriageAction


@dataclass(slots=True)
class ReplayConfig:
    threshold: float


class OnlineReplaySimulator:
    def __init__(self, config: ReplayConfig) -> None:
        self.config = config

    def decide(self, prob: float) -> TriageAction:
        if prob >= self.config.threshold:
            return TriageAction.AUTO_RERUN
        if prob >= self.config.threshold * 0.7:
            return TriageAction.DEFER_AND_REQUEUE
        return TriageAction.ESCALATE_HUMAN

    def run(self, scores_df: pd.DataFrame) -> dict[str, Any]:
        if scores_df.empty:
            return {
                "threshold": self.config.threshold,
                "total_cases": 0,
                "manual_investigations_reduced": 0,
                "extra_reruns": 0,
                "queue_wait_saved_ms": 0.0,
                "action_distribution": {},
            }

        actions = scores_df["y_prob"].apply(lambda p: self.decide(float(p)).value)
        labeled = scores_df.assign(action=actions)

        baseline_manual = len(labeled)
        post_manual = int((labeled["action"] == TriageAction.ESCALATE_HUMAN.value).sum())

        extra_reruns = int((labeled["action"] == TriageAction.AUTO_RERUN.value).sum())
        defer_count = int((labeled["action"] == TriageAction.DEFER_AND_REQUEUE.value).sum())

        queue_saved = 0.0
        for _, row in labeled.iterrows():
            action = row["action"]
            label = int(row["flaky_label"])
            if action == TriageAction.AUTO_RERUN.value:
                queue_saved += 1800.0 if label == 1 else -120.0
            elif action == TriageAction.DEFER_AND_REQUEUE.value:
                queue_saved += 450.0 if label == 1 else -50.0

        return {
            "threshold": self.config.threshold,
            "total_cases": int(len(labeled)),
            "manual_investigations_reduced": int(baseline_manual - post_manual),
            "extra_reruns": extra_reruns,
            "defer_count": defer_count,
            "queue_wait_saved_ms": float(queue_saved),
            "action_distribution": labeled["action"].value_counts().to_dict(),
        }
