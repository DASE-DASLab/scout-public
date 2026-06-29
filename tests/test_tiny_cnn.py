import numpy as np

from state_triage.models.tiny_cnn import fit_tiny_cnn, predict_tiny_cnn_proba


def test_tiny_cnn_fit_and_predict_runs() -> None:
    rng = np.random.default_rng(42)
    n = 80
    t = 5
    m = 3
    s = 2
    x_seq = rng.normal(size=(n, t, m)).astype(np.float32)
    x_static = rng.normal(size=(n, s)).astype(np.float32)
    y = (rng.random(n) < 0.25).astype(np.float32)

    x_tr, x_va = x_seq[:60], x_seq[60:]
    st_tr, st_va = x_static[:60], x_static[60:]
    y_tr, y_va = y[:60], y[60:]

    fit = fit_tiny_cnn(
        x_seq_train=x_tr,
        x_static_train=st_tr,
        y_train=y_tr,
        x_seq_valid=x_va,
        x_static_valid=st_va,
        y_valid=y_va,
        epochs=6,
        patience=3,
        hidden_channels=8,
        kernel_size=3,
        batch_size=32,
        seed=123,
    )

    p = predict_tiny_cnn_proba(fit, x_seq=x_va, x_static=st_va)
    assert p.shape == (len(x_va),)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)

