from state_triage.labeling.rerun_labeler import RerunLabelStrategy


def test_generate_flaky_label_when_any_pass() -> None:
    strategy = RerunLabelStrategy(rerun_count=8)
    results = ["pass", "fail", "pass", "pass", "fail", "pass", "pass", "fail"]
    label = strategy.generate_label("run_1", results)

    assert label["flaky_label"] == 1
    assert label["label_status"] == "valid"
    assert strategy.validate(label)


def test_generate_persistent_label_when_all_fail() -> None:
    strategy = RerunLabelStrategy(rerun_count=8)
    label = strategy.generate_label("run_2", ["fail"] * 8)

    assert label["flaky_label"] == 0
    assert label["label_status"] == "valid"


def test_generate_flaky_label_when_all_pass() -> None:
    strategy = RerunLabelStrategy(rerun_count=8)
    label = strategy.generate_label("run_2b", ["pass"] * 8)

    assert label["flaky_label"] == 1
    assert label["label_status"] == "valid"


def test_mixed_definition_is_legacy() -> None:
    strategy = RerunLabelStrategy(rerun_count=8, definition="mixed")
    label_all_pass = strategy.generate_label("run_2c", ["pass"] * 8)
    label_mixed = strategy.generate_label("run_2d", ["pass", "fail", "pass", "pass", "fail", "pass", "pass", "fail"])

    assert label_all_pass["flaky_label"] == 0
    assert label_mixed["flaky_label"] == 1


def test_invalid_label_for_wrong_rerun_count() -> None:
    strategy = RerunLabelStrategy(rerun_count=8)
    label = strategy.generate_label("run_3", ["pass", "fail"])

    assert label["label_status"] == "invalid"
    assert label["flaky_label"] == -1
