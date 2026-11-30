"""В2, d8: причинный режим рыночного стресса как страховка уровня (QLIKE-асимметрия), dev, PIT, потолок.

ln F = ln HS22 + β·s_d, s_d — величина стресса рынка дня d (только данные ≤ d), β — PIT помесячно по сетке {0, ±0,05, …, 0,6}
на парах с t⁺ < начала месяца (≥ 252 дат), ничья — меньший |β|; β = 0 ⇒ HS22 побитно.
  S1: s = 1[RVI_d выше PIT-квантиля 0,8 прошлых дат];   S2: s = max(z_RVI, 0), z — по PIT-среднему и σ прошлых дат;
  S3: s = 1[просадка IMOEX от максимума 252 ниже PIT-квантиля 0,2];
  S4: s = max(z_disp, 0) (односторонний разброс уровней бумаг);   S5: s = z_disp (двусторонний, как d6 (в)).
Контроли: s даты d − 252 сессий рынка (плацебо); для S5 — (б-П): β, подобранный на одной половине дат dev, применён к другой.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d8_stress.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d8_stress.txt")
C = V.C
k = V.frame()
y = k["y"].to_numpy()
HS = k["HS22"].to_numpy()
M22 = k["M22"].to_numpy()
tk = k["ticker"].to_numpy()
p = V.panel_state()
ms = V.market_state(p).sort_values("date").reset_index(drop=True)
lc = np.log(ms["close_IMOEX"])
ms["dd"] = lc - lc.rolling(252, min_periods=120).max()


def pit_q(v, qq):
    out = np.full(len(v), np.nan)
    for j in range(len(v)):
        past = v[:j][np.isfinite(v[:j])]
        if len(past) >= 252:
            out[j] = np.quantile(past, qq)
    return out


def pit_z(v):
    s = pd.Series(v)
    mu = s.expanding(252).mean().shift(1)
    sd = s.expanding(252).std().shift(1)
    return ((s - mu) / sd).to_numpy()


rvi = ms["close_RVI"].to_numpy()
ms["S1"] = (rvi > pit_q(rvi, 0.8)).astype(float)
ms["S2"] = np.maximum(np.nan_to_num(pit_z(np.log(rvi))), 0)
ddv = ms["dd"].to_numpy()
ms["S3"] = (ddv < pit_q(ddv, 0.2)).astype(float)
zd = np.nan_to_num(pit_z(ms["disp"].to_numpy()))
ms["S4"] = np.maximum(zd, 0)
ms["S5"] = zd
S = ["S1", "S2", "S3", "S4", "S5"]
for s in S:
    ms[s + "p"] = ms[s].shift(252).fillna(0)
k = k.merge(ms[["date"] + S + [s + "p" for s in S]], on="date", how="left", validate="many_to_one")
per = k["date"].dt.to_period("M").to_numpy()
tp = k["tp"].to_numpy()
yrs = k["date"].dt.year.to_numpy()
G = np.array([0.0, 0.05, -0.05, 0.1, -0.1, 0.15, 0.2, 0.3, 0.4, 0.6])


def pit_beta(sv):
    b = np.zeros(len(k))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        b[per == P] = min(((C.m17(k, C.qlike(y, HS + g * sv), pool), abs(g), g) for g in G))[2]
    return b


L("доля дат стресса (активные 2018–2021):", {s: round(float(k.loc[k["date"] >= "2018-03-01", s].astype(bool).mean()), 3) for s in ("S1", "S3")})
L(C.HEAD)
for s in S:
    sv = k[s].to_numpy()
    svp = k[s + "p"].to_numpy()
    b = pit_beta(sv)
    bp = pit_beta(svp)
    F, Fp = HS + b * sv, HS + bp * svp
    L(C.fmt(C.row(k, y, HS, F, 22, s, "HS22")), "| β по годам", {int(Y): round(float(b[yrs == Y].mean()), 3) for Y in (2018, 2019, 2020, 2021)})
    L(C.fmt(C.row(k, y, Fp, F, 22, s, s + " плацебо d−252")))
    L(C.fmt(C.row(k, y, M22, F, 22, s, "M22")))
# (б-П) для S5
d = k["date"]
half = (d <= np.sort(d.unique())[d.nunique() // 2]).to_numpy()
sv = k["S5"].to_numpy()
bh = [min(((C.m17(k, C.qlike(y, HS + g * sv), m), abs(g), g) for g in np.linspace(-0.3, 0.6, 19)))[2] for m in (half, ~half)]
lf = np.where(half, HS + bh[1] * sv, HS + bh[0] * sv)
L("S5 (б-П): β половин", [round(float(v), 3) for v in bh])
L(C.fmt(C.row(k, y, HS, lf, 22, "S5 (б-П)", "HS22")))
L.save()
