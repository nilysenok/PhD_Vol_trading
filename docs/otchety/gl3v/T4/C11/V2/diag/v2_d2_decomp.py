"""В2, d2: декомпозиция QLIKE h22 (dev, потолок) на ошибку уровня и ошибку динамики, по годам.

Для ряда F: r = y/F. Оракул уровня группы g — множитель c_g = mean_g(r) (QLIKE-оптимальная константа внутри группы,
подогнан на самой группе — потолок, не прогноз). Группы:
  T  — бумага за весь dev (постоянный уровень бумаги);
  TY — бумага × год (долгосрочный уровень бумаги, меняющийся по годам);
  MM — месяц даты d × все бумаги (общерыночный уровень месяца);
  MM+TY — последовательно: сначала MM, затем TY по остатку;
  TM — бумага × месяц (весь «уровень» на шкале горизонта).
Шум — QLIKE оракула локального уровня F* = среднее RV 21 соседних строк бумаги вокруг t⁺ (без самой t⁺; ±10 строк + 1),
то есть знание месячного уровня у даты цели: нижняя граница для прогноза «уровня месяца».
Доли: уровень рынка = (Q − Q_MM)/(Q − Q*), уровень бумаги-года сверх рынка = (Q_MM − Q_MM+TY)/(Q − Q*),
динамика (внутри месяца сверх уровней) = (Q_MM+TY − Q*)/(Q − Q*). Q — М17-свёртка (среднее по бумагам), по годам d.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d2_decomp.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d2_decomp.txt")
k = V.frame()
p = V.panel_state()
y = k["y"].to_numpy()
tk = k["ticker"].to_numpy()
yr = k["date"].dt.year.to_numpy()
mon = k["date"].dt.to_period("M").astype(str).to_numpy()

# оракул локального уровня у t⁺: среднее RV строк бумаги t⁺−10…t⁺+10 без t⁺ (панель dev; у края — сколько есть, ≥ 10)
pp = p[["date", "ticker", "rvx"]].copy()
g = pp.groupby("ticker", sort=False)["rvx"]
s21 = g.transform(lambda s: s.rolling(21, center=True, min_periods=11).sum())
c21 = g.transform(lambda s: s.rolling(21, center=True, min_periods=11).count())
pp["loc"] = (s21 - pp["rvx"]) / (c21 - 1)
loc = k[["tp", "ticker"]].rename(columns={"tp": "date"}).merge(pp[["date", "ticker", "loc"]], on=["date", "ticker"],
                                                                 how="left", validate="one_to_one")["loc"].to_numpy()
L("оракул шума: строк без локального уровня", int(np.isnan(loc).sum()))
lnstar = np.log(loc)


def m17y(lnf, mask):
    q = V.C.qlike(y[mask], lnf[mask])
    return float(pd.Series(q).groupby(tk[mask]).mean().mean())


def orc(lnf, groups):
    r = pd.Series(y / np.exp(lnf))
    c = r.groupby(groups).transform("mean").to_numpy()
    return lnf + np.log(c)


rows = []
for name in ("HS22", "M22", "P5", "K"):
    f = k[name].to_numpy()
    o_t = orc(f, tk)
    o_ty = orc(f, pd.Series(tk) + "_" + yr.astype(str))
    o_mm = orc(f, mon)
    o_mmty = orc(o_mm, pd.Series(tk) + "_" + yr.astype(str))
    o_tm = orc(f, pd.Series(tk) + "_" + mon)
    for Y in ["all", 2017, 2018, 2019, 2020, 2021]:
        msk = np.ones(len(y), bool) if Y == "all" else (yr == Y)
        q, qs = m17y(f, msk), m17y(lnstar, msk)
        qt, qty, qmm, qmmty, qtm = (m17y(v, msk) for v in (o_t, o_ty, o_mm, o_mmty, o_tm))
        red = q - qs
        rows.append(dict(series=name, year=Y, Q=round(q, 4), Q_noise=round(qs, 4), Q_T=round(qt, 4), Q_TY=round(qty, 4),
                         Q_MM=round(qmm, 4), Q_MMTY=round(qmmty, 4), Q_TM=round(qtm, 4),
                         reducible=round(red, 4),
                         sh_market=round((q - qmm) / red, 3), sh_tickyear=round((qmm - qmmty) / red, 3),
                         sh_dyn=round((qmmty - qs) / red, 3), sh_TM=round((q - qtm) / red, 3),
                         bias=round(float(np.mean(np.log(y[msk]) - f[msk])), 3)))
T = pd.DataFrame(rows)
T.to_csv(V.OUT / "d2_decomp.csv", index=False)
pd.set_option("display.width", 250)
L(T.to_string(index=False))
# общая (рыночная) часть ошибки ln: доля дисперсии e = ln(y/F), объяснённая средним по бумагам на дату
for name in ("HS22", "M22", "K"):
    e = pd.Series(np.log(y) - k[name].to_numpy())
    ebar = e.groupby(k["date"].to_numpy()).transform("mean")
    L(f"{name}: var(e) {e.var():.4f}, доля общей части даты {ebar.var() / e.var():.3f}; "
      f"доля средней по месяцу общей части {e.groupby(mon).transform('mean').var() / e.var():.3f}")
L.save()
