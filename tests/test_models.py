import pandas as pd

from state_triage.models.backends import SklearnModelBackend


def test_sklearn_backend_fit_and_predict() -> None:
    x = pd.DataFrame(
        {
            "f_a": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "f_b": [1.0, 0.9, 0.8, 0.1, 0.2, 0.3],
        }
    )
    y = pd.Series([0, 0, 0, 1, 1, 1])

    model = SklearnModelBackend(model_name="logistic_regression", params={"max_iter": 200})
    model.fit((x, y))

    prob = model.predict_proba(x)
    assert len(prob) == len(x)
    assert prob.between(0.0, 1.0).all()
