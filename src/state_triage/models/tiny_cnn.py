from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from state_triage.models.tiny_gru import SequenceStandardizer


class TinyCNN(nn.Module):
    """A tiny temporal CNN baseline for strict-causal telemetry timepoints.

    Design goals:
    - CPU-only and extremely low-latency inference (sub-ms per example).
    - Minimal capacity (to be comparable to window-aggregate baselines).
    - Accepts (B,T,M) telemetry and (B,S) static context.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        static_dim: int,
        hidden_channels: int = 16,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        k = int(kernel_size)
        if k <= 0 or k % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")

        c_in = int(input_dim)
        c = int(hidden_channels)
        pad = k // 2

        self.conv1 = nn.Conv1d(c_in, c, kernel_size=k, padding=pad)
        self.conv2 = nn.Conv1d(c, c, kernel_size=k, padding=pad)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(c + int(static_dim), 1)

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        # x_seq: (B,T,M) -> conv expects (B,M,T)
        x = x_seq.transpose(1, 2).contiguous()
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        z = torch.cat([x, x_static], dim=1)
        return self.head(z).squeeze(1)


@dataclass(frozen=True, slots=True)
class TinyCnnFitResult:
    model: TinyCNN
    standardizer: SequenceStandardizer
    train_loss: float
    valid_loss: float
    best_epoch: int
    epochs_ran: int
    latency_us_p50: float
    latency_us_p95: float
    params: dict[str, Any]


def fit_tiny_cnn(
    *,
    x_seq_train: np.ndarray,
    x_static_train: np.ndarray,
    y_train: np.ndarray,
    x_seq_valid: np.ndarray,
    x_static_valid: np.ndarray,
    y_valid: np.ndarray,
    hidden_channels: int = 16,
    kernel_size: int = 3,
    epochs: int = 60,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    seed: int = 42,
    patience: int = 10,
) -> TinyCnnFitResult:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    torch.set_num_threads(1)

    y_tr = np.asarray(y_train, dtype=np.float32).reshape(-1)
    y_va = np.asarray(y_valid, dtype=np.float32).reshape(-1)

    std = SequenceStandardizer.fit(x_seq_train, x_static_train)
    xtr_seq = std.transform_seq(x_seq_train)
    xva_seq = std.transform_seq(x_seq_valid)
    xtr_static = std.transform_static(x_static_train)
    xva_static = std.transform_static(x_static_valid)

    device = torch.device("cpu")
    model = TinyCNN(
        input_dim=int(xtr_seq.shape[2]),
        static_dim=int(xtr_static.shape[1]),
        hidden_channels=int(hidden_channels),
        kernel_size=int(kernel_size),
    ).to(device)

    n_pos = float((y_tr > 0.5).sum())
    n_neg = float((y_tr <= 0.5).sum())
    pos_weight = 1.0
    if n_pos > 0 and n_neg > 0:
        pos_weight = float(n_neg / n_pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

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
        losses: list[float] = []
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

        if va_loss + 1e-6 < best_val:
            best_val = va_loss
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(patience):
                break

        if not losses:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Latency microbench: single-example forward pass (amortized).
    model.eval()
    with torch.no_grad():
        x1_seq = xva_seq_t[:1].contiguous()
        x1_static = xva_static_t[:1].contiguous()
        for _ in range(20):
            _ = model(x1_seq, x1_static)

        reps = 500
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
        "hidden_channels": int(hidden_channels),
        "kernel_size": int(kernel_size),
        "param_count": int(sum(int(p.numel()) for p in model.parameters())),
        "state_dict_bytes": int(len(params_blob.getvalue())),
        "pos_weight": float(pos_weight),
    }

    model.eval()
    with torch.no_grad():
        tr_logits = model(xtr_seq_t, xtr_static_t)
        tr_loss = float(loss_fn(tr_logits, ytr_t).detach().cpu().item())
        va_logits2 = model(xva_seq_t, xva_static_t)
        va_loss2 = float(loss_fn(va_logits2, yva_t).detach().cpu().item())

    return TinyCnnFitResult(
        model=model,
        standardizer=std,
        train_loss=float(tr_loss),
        valid_loss=float(va_loss2),
        best_epoch=int(best_epoch),
        epochs_ran=int(best_epoch + 1 if best_epoch >= 0 else 0),
        latency_us_p50=float(p50),
        latency_us_p95=float(p95),
        params=params,
    )


def predict_tiny_cnn_proba(
    fit: TinyCnnFitResult,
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

