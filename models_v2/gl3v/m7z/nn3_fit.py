"""Р3-NN: упрощённый вариант LSTM / GRU — та же реализация с меньшим числом скрытых нейронов (карточка `NN3_CARD.md`, п. 1).

Отличие от `m7/nn.py` одно: `HIDDEN = 32` вместо 64. Остальное — копия `nn.train_one` / `nn.run_step` (два слоя, dropout 0,2, Adam 1e-3,
пакет 32, ранняя остановка по val-MSE, patience 10, три зерна, окна обучения и валидации `nn.split`). `m7/nn.py` не правится: ширина там
жёсткая (64). При `hidden = 64` результат побитно равен основному (тест `test_gl3v_nn3_fit.py`). Потоки torch закреплены (класс № 152).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ..m7 import nn as MAIN  # noqa: E402
from ..m7 import spec  # noqa: E402

HIDDEN = 32
LAYERS = 2


class Net(nn.Module):
    def __init__(self, arch: str, n_in: int, hidden: int = HIDDEN):
        super().__init__()
        self.rnn = (nn.LSTM if arch == "lstm" else nn.GRU)(n_in, hidden, LAYERS, dropout=0.2, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.fc(self.rnn(x)[0][:, -1]).squeeze(-1)


def train_one(Xtr, Ytr, Xva, Yva, Xte, arch: str, seed: int, hidden: int = HIDDEN):  # xtask: длинная — копия nn.train_one с параметром ширины
    """(стандартизованный прогноз теста, число эпох, лучшая эпоха с 1) — как `nn.train_one`."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net, mse = Net(arch, Xtr.shape[-1], hidden), nn.MSELoss()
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


def run_step(g: pd.DataFrame, h: int, Y: int, arch: str, hidden: int = HIDDEN) -> pd.DataFrame:
    """Как `nn.run_step` (те же столбцы), сеть шириной `hidden`."""
    tr, va, te = MAIN.split(g, h, Y)
    if len(tr) < 50 or len(va) < 20 or len(te) == 0:
        raise RuntimeError(f"{g['ticker'].iloc[0]} h={h} Y={Y}: пар обучения {len(tr)}, валидации {len(va)}, теста {len(te)}")
    F = MAIN.features(g)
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
        p, ep, bp = train_one(Xtr, Ytr, Xva, Yva, Xte, arch, s, hidden)
        out[f"yh{s}"], out[f"epochs{s}"], out[f"best{s}"] = p * ys + ym, ep, bp
    out["sec"] = time.time() - t0
    out["n_train"], out["n_val"] = len(tr), len(va)
    return out
