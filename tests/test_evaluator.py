import pandas as pd

from state_triage.evaluation.evaluator import BinaryEvaluator


def test_compute_metrics_returns_expected_keys() -> None:
    evaluator = BinaryEvaluator(fixed_fpr=0.1)
    y_true = pd.Series([0, 0, 1, 1, 0, 1])
    y_prob = pd.Series([0.1, 0.3, 0.7, 0.8, 0.2, 0.9])
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = evaluator.compute_metrics(y_true, y_pred, y_prob)

    assert set(metrics) == {"auc", "pr_auc", "f1", "mcc", "recall_at_fixed_fpr"}
    assert 0.0 <= metrics["auc"] <= 1.0


def test_stat_test_returns_required_fields() -> None:
    evaluator = BinaryEvaluator()
    a = pd.Series([0.61, 0.63, 0.65, 0.62, 0.64])
    b = pd.Series([0.57, 0.58, 0.61, 0.6, 0.59])

    result = evaluator.stat_test(a, b)

    assert set(result) == {"statistic", "p_value", "effect_size", "ci_low", "ci_high"}
