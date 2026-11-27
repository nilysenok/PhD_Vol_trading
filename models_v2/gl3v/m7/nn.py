"""LSTM и GRU архитектуры диссертации (21 признак, последовательность 22 дня, 2×64, dropout 0,2) — карточка разд. 2.

Одна модель на (бумага, h, шаг Y, зерно); обучение — пары с t⁺ <= 31.12.(Y−2); валидация (ранняя остановка по val-MSE,
patience 10, лучшие веса) — пары года Y−1 с t⁺ <= 31.12.(Y−1); цель ln RV_{t+h}, стандартизация X и y по обучению.
Прогноз строится для ВСЕХ дат года Y с историей 22 дня (цели не нужны), чтобы один кэш обслуживал dev и full.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import spec


class Net(nn.Module):
    def __init__(self, arch: str, n_in: int):
        super().__init__()
        self.rnn = (nn.LSTM if arch == "lstm" else nn.GRU)(n_in, 64, 2, dropout=0.2, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        return self.fc(self.rnn(x)[0][:, -1]).squeeze(-1)


def features(g: pd.DataFrame) -> np.ndarray:
    """21 признак; пропуск = последнее известное, начало = 0 (только прошлое)."""
    return np.nan_to_num(g[spec.FC].ffill().fillna(0).values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def split(g: pd.DataFrame, h: int, Y: int):
    """Индексы строк обучения, валидации и прогноза (очистка по t⁺). Пары — строки с историей SEQ и y > 0."""
    y, tp = g[f"y{h}"].values, pd.to_datetime(g[f"tp{h}"]).values
    ok = np.isfinite(y) & (y > 0)
    idx = np.array([i for i in range(spec.SEQ - 1, len(g)) if ok[i]])
    yr = g["date"].dt.year.values
    tr = idx[tp[idx] <= np.datetime64(pd.Timestamp(Y - 2, 12, 31))]
    va = idx[(yr[idx] == Y - 1) & (tp[idx] <= np.datetime64(pd.Timestamp(Y - 1, 12, 31)))]
    te = np.array([i for i in range(spec.SEQ - 1, len(g)) if yr[i] == Y])
    return tr, va, te


def train_one(Xtr, Ytr, Xva, Yva, Xte, arch: str, seed: int):
    """(стандартизованный прогноз теста, число эпох, лучшая эпоха с 1)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net, mse = Net(arch, Xtr.shape[-1]), nn.MSELoss()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5) if arch == "lstm" else None
    gen = torch.Generator().manual_seed(seed)
    best, bst, wait, best_ep, ep = np.inf, None, 0, 0, 0
    for ep in range(1, spec.EPOCHS + 1):
        net.train()
        for b in torch.randperm(len(Xtr), generator=gen).split(32):
            opt.zero_grad()
            mse(net(Xtr[b]), Ytr[b]).backward()
            if arch == "lstm":
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(mse(net(Xva), Yva))
        if sch:
            sch.step(vl)
        if vl < best - 1e-9:
            best, bst, wait, best_ep = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0, ep
        else:
            wait += 1
            if wait >= spec.PATIENCE:
                break
    net.load_state_dict(bst)
    net.eval()
    with torch.no_grad():
        return net(Xte).numpy(), ep, best_ep


def run_step(g: pd.DataFrame, h: int, Y: int, arch: str) -> pd.DataFrame:
    """Три зерна на шаг (бумага g, h, Y): date, ticker, step, yh{seed} (ln RV), epochs{seed}, best{seed}, sec."""
    tr, va, te = split(g, h, Y)
    if len(tr) < 50 or len(va) < 20 or len(te) == 0:
        raise RuntimeError(f"{g['ticker'].iloc[0]} h={h} Y={Y}: пар обучения {len(tr)}, валидации {len(va)}, теста {len(te)}")
    F = features(g)
    mu, sd = F[: tr.max() + 1].mean(0), F[: tr.max() + 1].std(0) + 1e-8
    Z = ((F - mu) / sd).astype(np.float32)
    win = lambda ii: torch.tensor(np.stack([Z[i - spec.SEQ + 1: i + 1] for i in ii]))  # noqa: E731
    ly = np.log(g[f"y{h}"].values + 1e-10)
    ym, ys = ly[tr].mean(), ly[tr].std()
    yy = lambda ii: torch.tensor(((ly[ii] - ym) / ys).astype(np.float32))  # noqa: E731
    Xtr, Ytr, Xva, Yva, Xte = win(tr), yy(tr), win(va), yy(va), win(te)
    out = pd.DataFrame({"date": g["date"].values[te], "ticker": g["ticker"].iloc[0], "step": Y})
    t0 = time.time()
    for s in spec.SEEDS:
        p, ep, bp = train_one(Xtr, Ytr, Xva, Yva, Xte, arch, s)
        out[f"yh{s}"], out[f"epochs{s}"], out[f"best{s}"] = p * ys + ym, ep, bp
    out["sec"] = time.time() - t0
    out["n_train"], out["n_val"] = len(tr), len(va)
    return out
