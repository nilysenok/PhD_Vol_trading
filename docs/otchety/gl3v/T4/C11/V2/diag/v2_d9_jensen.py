"""В2, d9: условный член Йенсена с адаптивной памятью (dev, PIT, потолок) и расширенная сетка стресса S2 (d8).

QLIKE-оптимальный прогноз — E[y | I_d] = exp(μ_d + ½σ²_d) при логнормальной ошибке. HS22 калиброван на средний σ²; если σ²_d
меняется во времени, поправка ½(σ̂²_d − σ̄²_d) с коэффициентом ½ из теории (без подгонки) снимает часть ошибки уровня.
σ̂²_d — EWMA квадратов закрытых ошибок u = ln(y/HS22) − ū (пары с t⁺ ≤ d), полураспад H ∈ {22, 66} закрытых пар;
бумаги отдельно (J_i) и рынок (J_m: по всем бумагам на дату t⁺); σ̄²_d — расширяющееся среднее тех же квадратов (≤ d).
Варианты: коэффициент ½ (теория) и λ PIT помесячно (сетка 0…1). Отличие от L22s C9: не терцили состояния, а память ошибок.
Контроль: σ̂² даты d − 252 (плацебо памяти).
S2x: ln F = ln HS22 + β·max(z_RVI, 0), β ∈ {−0,4…0,4} PIT — знак β на dev (d8 упирался в −0,1).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d9_jensen.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d9_jensen.txt")
C = V.C
k = V.frame()
y = k["y"].to_numpy()
HS = k["HS22"].to_numpy()
M22 = k["M22"].to_numpy()
tk = k["ticker"].to_numpy()
dt = k["date"].to_numpy()
tp = k["tp"].to_numpy()
per = k["date"].dt.to_period("M").to_numpy()
yrs = k["date"].dt.year.to_numpy()
u = np.log(y) - HS


def ewma_closed(groups, H):
    """Для строки (d, группа): EWMA u² пар группы с t⁺ ≤ d (в порядке t⁺), u центрировано расширяющимся средним; и среднее."""
    s_hat = np.full(len(u), np.nan)
    s_bar = np.full(len(u), np.nan)
    a = 1 - 0.5 ** (1 / H)
    for _, idx in pd.Series(np.arange(len(u))).groupby(groups).indices.items():
        idx = np.asarray(idx)
        o = idx[np.argsort(tp[idx], kind="stable")]
        uu = u[o]
        mu = np.cumsum(uu) / np.arange(1, len(uu) + 1)
        sq = (uu - mu) ** 2
        ew = np.empty(len(sq))
        acc = sq[0]
        for j in range(len(sq)):
            acc = (1 - a) * acc + a * sq[j] if j else sq[0]
            ew[j] = acc
        cm = np.cumsum(sq) / np.arange(1, len(sq) + 1)
        tps = tp[o]
        rows = idx[np.argsort(dt[idx], kind="stable")]
        pos = np.searchsorted(tps, dt[rows], side="right") - 1  # последняя пара с t⁺ ≤ d
        okp = pos >= 60
        s_hat[rows[okp]] = ew[pos[okp]]
        s_bar[rows[okp]] = cm[pos[okp]]
    return s_hat, s_bar


def lam_pit(dirv):
    lam = np.zeros(len(u))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        lam[per == P] = min(((C.m17(k, C.qlike(y, HS + g * dirv), pool), g, g) for g in np.linspace(0, 1, 11)))[2]
    return lam


L(C.HEAD)
for H in (22, 66):
    for nm, grp in (("J_i (бумага)", tk), ("J_m (рынок)", np.zeros(len(u), int))):
        sh, sb = ewma_closed(grp, H)
        dv = np.nan_to_num(0.5 * (sh - sb))
        dvp = V.C.shift_sessions(k, dv, 252, fill=np.zeros(len(dv)))
        L(C.fmt(C.row(k, y, HS, HS + dv, 22, f"{nm} H={H}, ½ (теория)", "HS22")))
        lam = lam_pit(dv)
        L(C.fmt(C.row(k, y, HS, HS + lam * dv, 22, f"{nm} H={H}, λ PIT (ср. {lam[lam > 0].mean() if (lam > 0).any() else 0:.2f})", "HS22")))
        L(C.fmt(C.row(k, y, HS + dvp, HS + dv, 22, f"{nm} H={H}, ½", "плацебо d−252")))
        L(f"   ½(σ̂² − σ̄²) по годам (среднее):", {int(Y): round(float(dv[yrs == Y].mean()), 3) for Y in range(2017, 2022)})
p = V.panel_state()
ms = V.market_state(p).sort_values("date").reset_index(drop=True)
lr = pd.Series(np.log(ms["close_RVI"]))
ms["S2"] = np.maximum(((lr - lr.expanding(252).mean().shift(1)) / lr.expanding(252).std().shift(1)).fillna(0), 0)
sv = k[["date"]].merge(ms[["date", "S2"]], on="date", how="left")["S2"].to_numpy()
b = np.zeros(len(u))
for P in sorted(set(per)):
    pool = tp < np.datetime64(P.start_time)
    if len(np.unique(tp[pool])) < 252:
        continue
    b[per == P] = min(((C.m17(k, C.qlike(y, HS + g * sv), pool), abs(g), g) for g in np.round(np.arange(-0.4, 0.41, 0.05), 2)))[2]
L(C.fmt(C.row(k, y, HS, HS + b * sv, 22, "S2x (β ∈ −0,4…0,4)", "HS22")), "| β по годам",
  {int(Y): round(float(b[yrs == Y].mean()), 3) for Y in (2018, 2019, 2020, 2021)})
L("S2 > 0: доля строк", round(float((sv > 0).mean()), 3), "; средний S2 при > 0:", round(float(sv[sv > 0].mean()), 3))
L.save()
