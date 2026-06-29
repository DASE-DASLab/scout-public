from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class SequenceStandardizer:
    """Standardize sequence and static features using train-set moments."""

    seq_mean: np.ndarray  # (m,)
    seq_std: np.ndarray  # (m,)
    static_mean: np.ndarray  # (s,)
    static_std: np.ndarray  # (s,)

    @classmethod
    def fit(cls, x_seq: np.ndarray, x_static: np.ndarray) -> "SequenceStandardizer":
        xs = np.asarray(x_seq, dtype=np.float32)
        xst = np.asarray(x_static, dtype=np.float32)
        if xs.ndim != 3:
            raise ValueError(f"x_seq must have shape (n,t,m), got {xs.shape}")
        if xst.ndim != 2:
            raise ValueError(f"x_static must have shape (n,s), got {xst.shape}")
        seq_mean = xs.mean(axis=(0, 1))
        seq_std = xs.std(axis=(0, 1))
        seq_std = np.where(seq_std < 1e-6, 1.0, seq_std)
        static_mean = xst.mean(axis=0)
        static_std = xst.std(axis=0)
        static_std = np.where(static_std < 1e-6, 1.0, static_std)
        return cls(seq_mean=seq_mean, seq_std=seq_std, static_mean=static_mean, static_std=static_std)

    def transform_seq(self, x_seq: np.ndarray) -> np.ndarray:
        xs = np.asarray(x_seq, dtype=np.float32)
        return (xs - self.seq_mean.reshape(1, 1, -1)) / self.seq_std.reshape(1, 1, -1)

    def transform_static(self, x_static: np.ndarray) -> np.ndarray:
        xst = np.asarray(x_static, dtype=np.float32)
        return (xst - self.static_mean.reshape(1, -1)) / self.static_std.reshape(1, -1)


class TinyGRU(nn.Module):
    def __init__(self, *, input_dim: int, static_dim: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=int(input_dim), hidden_size=int(hidden_dim), batch_first=True)
        self.head = nn.Linear(int(hidden_dim) + int(static_dim), 1)

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        # x_seq: (B,T,M), x_static: (B,S)
        _, h = self.gru(x_seq)  # (1,B,H)
        h = h.squeeze(0)
        z = torch.cat([h, x_static], dim=1)
        return self.head(z).squeeze(1)


@dataclass(frozen=True, slots=True)
class TinyGruFitResult:
    model: TinyGRU
    standardizer: SequenceStandardizer
    train_loss: float
    valid_loss: float
    best_epoch: int
    epochs_ran: int
    latency_us_p50: float
    latency_us_p95: float
    params: dict[str, Any]


def fit_tiny_gru(
    *,
    x_seq_train: np.ndarray,
    x_static_train: np.ndarray,
    y_train: np.ndarray,
    x_seq_valid: np.ndarray,
    x_static_valid: np.ndarray,
    y_valid: np.ndarray,
    hidden_dim: int = 16,
    epochs: int = 60,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    seed: int = 42,
    patience: int = 10,
) -> TinyGruFitResult:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    torch.set_num_threads(1)

    y_tr = np.asarray(y_train, dtype=np.float32)
    y_va = np.asarray(y_valid, dtype=np.float32)
    if y_tr.ndim != 1:
        y_tr = y_tr.reshape(-1)
    if y_va.ndim != 1:
        y_va = y_va.reshape(-1)

    std = SequenceStandardizer.fit(x_seq_train, x_static_train)
    xtr_seq = std.transform_seq(x_seq_train)
    xva_seq = std.transform_seq(x_seq_valid)
    xtr_static = std.transform_static(x_static_train)
    xva_static = std.transform_static(x_static_valid)

    device = torch.device("cpu")
    model = TinyGRU(input_dim=int(xtr_seq.shape[2]), static_dim=int(xtr_static.shape[1]), hidden_dim=int(hidden_dim)).to(
        device
    )

    n_pos = float((y_tr > 0.5).sum())
    n_neg = float((y_tr <= 0.5).sum())
    pos_weight = 1.0
    if n_pos > 0 and n_neg > 0:
        pos_weight = float(n_neg / n_pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    # Torch tensors.
    xtr_seq_t = torch.tensor(xtr_seq, dtype=torch.float32, device=device)
    xtr_static_t = torch.tensor(xtr_static, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    xva_seq_t = torch.tensor(xva_seq, dtype=torch.float32, device=device)
    xva_static_t = torch.tensor(xva_static, dtype=torch.float32, device=device)
    yva_t = torch.tensor(y_va, dtype=torch.float32, device=device)

    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_val = float("inf")
    bad = 0

    n = int(len(y_tr))
    idx_all = np.arange(n, dtype=int)

    for epoch in range(int(epochs)):
        model.train()
        np.random.shuffle(idx_all)
        losses = []
        for i in range(0, n, int(batch_size)):
            idx = idx_all[i : i + int(batch_size)]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr_seq_t[idx], xtr_static_t[idx])
            loss = loss_fn(logits, ytr_t[idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        model.eval()
        with torch.no_grad():
            va_logits = model(xva_seq_t, xva_static_t)
            va_loss = float(loss_fn(va_logits, yva_t).detach().cpu().item())

        tr_loss = float(np.mean(losses)) if losses else float("nan")
        if va_loss + 1e-6 < best_val:
            best_val = va_loss
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Latency microbench: single-example forward pass, amortized.
    model.eval()
    with torch.no_grad():
        x1_seq = xva_seq_t[:1].contiguous()
        x1_static = xva_static_t[:1].contiguous()
        # Warmup.
        for _ in range(20):
            _ = model(x1_seq, x1_static)

        reps = 400
        lat = []
        for _ in range(25):
            t0 = time.perf_counter()
            for _j in range(reps):
                _ = model(x1_seq, x1_static)
            dt = (time.perf_counter() - t0) * 1e6 / float(reps)
            lat.append(float(dt))
        lat = np.asarray(lat, dtype=float)
        p50 = float(np.percentile(lat, 50))
        p95 = float(np.percentile(lat, 95))

    params_blob = io.BytesIO()
    torch.save(model.state_dict(), params_blob)
    params = {
        "input_dim": int(xtr_seq.shape[2]),
        "timesteps": int(xtr_seq.shape[1]),
        "static_dim": int(xtr_static.shape[1]),
        "hidden_dim": int(hidden_dim),
        "param_count": int(sum(int(p.numel()) for p in model.parameters())),
        "state_dict_bytes": int(len(params_blob.getvalue())),
        "pos_weight": float(pos_weight),
    }

    # Final losses for reporting (on normalized tensors).
    model.eval()
    with torch.no_grad():
        tr_logits = model(xtr_seq_t, xtr_static_t)
        tr_loss2 = float(loss_fn(tr_logits, ytr_t).detach().cpu().item())
        va_logits2 = model(xva_seq_t, xva_static_t)
        va_loss2 = float(loss_fn(va_logits2, yva_t).detach().cpu().item())

    return TinyGruFitResult(
        model=model,
        standardizer=std,
        train_loss=float(tr_loss2),
        valid_loss=float(va_loss2),
        best_epoch=int(best_epoch),
        epochs_ran=int(best_epoch + 1 if best_epoch >= 0 else 0),
        latency_us_p50=p50,
        latency_us_p95=p95,
        params=params,
    )


def predict_tiny_gru_proba(
    fit: TinyGruFitResult,
    *,
    x_seq: np.ndarray,
    x_static: np.ndarray,
) -> np.ndarray:
    std = fit.standardizer
    xs = std.transform_seq(x_seq)
    xst = std.transform_static(x_static)
    x_seq_t = torch.tensor(xs, dtype=torch.float32)
    x_static_t = torch.tensor(xst, dtype=torch.float32)
    fit.model.eval()
    with torch.no_grad():
        logits = fit.model(x_seq_t, x_static_t)
        prob = torch.sigmoid(logits).cpu().numpy().astype(float)
    return np.clip(prob, 0.0, 1.0)

