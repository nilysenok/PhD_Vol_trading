"""G5 (продолжение): обучение по очищенной от дневного шума цели (dev h22, потолок/просмотр (71)).

Цель ОЦЕНКИ не меняется: y22 = RV дня t⁺ (`common/data.py:74`). Меняется только цель ПОДГОНКИ весов/поправки:
ȳ_k = среднее RV строк бумаги [t⁺ − k, t⁺ + k] (вкл. t⁺); пара входит в пул года Y, только если дата строки t⁺ + k < 1.1.Y
(закрыта к началу Y; мутант — по t⁺). Довод: минимизатор QLIKE — условное среднее; E[ȳ_k | F_d] ≈ E[y22 | F_d] при
малых k, а дисперсия шума цели падает (оракул O1 v2: 0,275 против 0,496).

Ряды: TS0, TS1, TSg, ASY (как v3) и CORE-ML: η = ln ядра + g(x), g = θᵀx̃ без свободного члена, x̃ — 7 признаков дня d
(ℓ5, ℓ1, ln RV_d − ln RV^m, ln RV^m − ln RV^y, vov, доля скачков, ln M22 − ln ядра), стандартизация по пулу, L2,
ядро = HAR-J FINAL КЛ1 (lk1) или HS22; k ∈ {0, 5, 10}.
"""
import sys

import numpy as np
import pandas as pd
import v0_common as V
import v3_fit as F

f = V.frame()
y = f["y"].to_numpy()
tk = f["ticker"].to_numpy()
M, HS, P5, H1, LK1 = (f[c].to_numpy() for c in ("M22", "HS22", "P5", "H1", "lk1"))
l5, l1 = P5 - M, H1 - M
S = np.column_stack([l5, f["lrv0"] - f["lrvm"], f["lrvm"] - f["lrvy"], f["vov"], f["js"]])
X7 = np.column_stack([l5, l1, f["lrv0"] - f["lrvm"], f["lrvm"] - f["lrvy"], f["vov"], f["js"]])

p = V.K.panel()[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
p["rv"] = p["rv"].where(p["rv"] > 0)
g = p.groupby("ticker", sort=False)
TGT = {0: (y, f["tp"].to_numpy())}
for k in (5, 10):
    p[f"s{k}"] = g["rv"].transform(lambda s, k=k: s.rolling(2 * k + 1, center=True, min_periods=k + 1).mean())
    p[f"e{k}"] = g["date"].shift(-k)
    m = f[["tp", "ticker"]].rename(columns={"tp": "date"}).merge(p[["date", "ticker", f"s{k}", f"e{k}"]], on=["date", "ticker"], how="left")
    TGT[k] = (m[f"s{k}"].to_numpy(), m[f"e{k}"].to_numpy())


def walk_k(k, make):
    yt, close = TGT[k]
    out = HS.copy()
    dt = f["date"].to_numpy()
    for Y in F.YEARS:
        jan = np.datetime64(f"{Y}-01-01")
        pool = (close < jan) & np.isfinite(yt)       # NaT < jan — False: пара без t⁺ + k вне пула
        rows = (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        out[rows] = make(yt, pool, rows)
    return out


def mk_lin(off, Z, bounds, std=False, lam=0.0):
    def make(yt, pool, rows):
        Zs = F.stdz(Z, pool) if std else Z
        th = F.fit_lin(yt[pool], off[pool], Zs[pool], tk[pool], bounds=bounds, lam=lam)
        return off[rows] + Zs[rows] @ th
    return make


def mk_gate(Lc, Xraw=None):
    def make(yt, pool, rows):
        X = np.ones((len(y), 1)) if Xraw is None else np.column_stack([np.ones(len(y)), F.stdz(Xraw, pool)])
        A = F.fit_gate(yt[pool], Lc[pool], X[pool], tk[pool], lam=1e-3)
        return F.gate_eta(Lc[rows], X[rows], A)[0]
    return make


cand = {
    "TS0": mk_lin(M, l5[:, None], [(0, 1)]),
    "ASY": mk_lin(M, np.column_stack([np.maximum(l5, 0), np.minimum(l5, 0)]), [(0, 1)] * 2),
    "TS1": mk_gate(np.column_stack([M, P5, H1, LK1])),
    "TSg": mk_gate(np.column_stack([M, P5, LK1]), S),
    "CORE-ML(HAR-J КЛ1)": mk_lin(LK1, np.column_stack([X7, M - LK1]), None, std=True, lam=1e-3),
    "ML над HS22": mk_lin(HS, np.column_stack([X7, M - HS]), None, std=True, lam=1e-3),
}
act = (f["year"] >= 2018).to_numpy()
fa = f[act].reset_index(drop=True)
print(V.HEAD)
for nm, mk in cand.items():
    for k in (0, 5, 10):
        v = walk_k(k, mk)
        print(V.fmt(V.row(f, y, HS, v, 22, f"{nm} k={k}", "HS22")))
        if nm.startswith("CORE"):
            print("   к ядру:", V.fmt(V.row(f, y, LK1, v, 22, f"{nm} k={k}", "HAR-J КЛ1")))
    print()
print("оракул-проверка: доля пар пула 2021 при k=10 —", round(float(np.mean(TGT[10][1] < np.datetime64("2021-01-01"))), 3))
print("OK v3b")
sys.exit(0)
