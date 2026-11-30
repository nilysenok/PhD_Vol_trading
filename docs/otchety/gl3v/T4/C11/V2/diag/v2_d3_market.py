"""В2, d3: (1) насколько общерыночные величины дня d объясняют общую (рыночную) ошибку уровня HS22 h22;
(2) скорость возврата к долгому уровню (half-life) по причинным режимам — факт и то, что заложено в прогнозах.

(1) e = ln(y/F_HS22); ē_d — среднее e по бумагам даты d (общая часть). Регрессоры дня d (только данные ≤ d, Д1 — d1_shift):
  mdev = mf22 − mfL (рынок против своего годового уровня), msh = mf5 − mf22 (короткий импульс), viv = 2 ln RVI − mf22
  (подразумеваемая против реализованной), corr = ln mean22(rv_IMOEX) − mf22 (индекс против средней бумаги ≈ средняя корреляция),
  dd = просадка IMOEX от максимума 252 сессий, r22 = доходность IMOEX за 22 сессии, disp = разброс ln RV^m по бумагам.
  R² в выборке (потолок) и PIT вне выборки: помесячно, МНК на парах с t⁺ < начала месяца (≥ 252 дат t⁺), база — PIT-среднее.
(2) Возврат: z = ln RV^m_i,d − ln RV^252_i,d; факт u = ln y − ln RV^252_i,d; прогноз v = ln F − ln RV^252_i,d.
  φ22 = наклон (со свободными членами бумаг); half-life = 22·ln ½ / ln φ22 сессий. Режимы — PIT-терцили mdev
  (пороги по датам < d, ≥ 252 дат истории рынка с 2015) и направление (msh > 0 — рост).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d3_market.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d3_market.txt")
k = V.frame()
p = V.panel_state()
ms = V.market_state(p).sort_values("date").reset_index(drop=True)
ms["l_imx"] = np.log(ms["rv_IMOEX"].where(ms["rv_IMOEX"] > 0)).ffill()
ms["imx22"] = np.log(np.exp(ms["l_imx"]).rolling(22, min_periods=22).mean())
ms["mdev"] = ms["mf22"] - ms["mfL"]
ms["msh"] = ms["mf5"] - ms["mf22"]
ms["viv"] = 2 * np.log(ms["close_RVI"]) - ms["mf22"]
ms["corr"] = ms["imx22"] - ms["mf22"]
lc = np.log(ms["close_IMOEX"])
ms["dd"] = lc - lc.rolling(252, min_periods=120).max()
ms["r22"] = lc - lc.shift(22)
X_COLS = ["mdev", "msh", "viv", "corr", "dd", "r22", "disp"]
# PIT-режим рынка: терциль mdev по прошлым датам (< d), ≥ 252 дат
mv = ms["mdev"].to_numpy()
reg = np.full(len(ms), 1)
for j in range(len(ms)):
    past = mv[:j][np.isfinite(mv[:j])]
    if len(past) >= 252 and np.isfinite(mv[j]):
        q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
        reg[j] = 0 if mv[j] <= q1 else (2 if mv[j] > q2 else 1)
ms["reg"] = reg
k = k.drop(columns=[c for c in ms.columns if c in k.columns and c != "date"]).merge(
    ms[["date"] + X_COLS + ["reg", "mf22", "mfL"]], on="date", how="left", validate="many_to_one")
y = k["y"].to_numpy()
e = np.log(y) - k["HS22"].to_numpy()
L("пропуски регрессоров:", {c: int(k[c].isna().sum()) for c in X_COLS})
dates = k["date"].to_numpy()
eb = pd.Series(e).groupby(dates).mean()
xd = k.groupby("date")[X_COLS].first().loc[eb.index]
L("## (1) общая ошибка уровня HS22 ē_d (среднее по бумагам)")
L("corr(ē_d, x_d) в выборке dev:", {c: round(float(np.corrcoef(eb, xd[c])[0, 1]), 3) for c in X_COLS})
A = np.column_stack([np.ones(len(eb)), xd.to_numpy()])
b = np.linalg.lstsq(A, eb.to_numpy(), rcond=None)[0]
r2 = 1 - np.sum((eb.to_numpy() - A @ b) ** 2) / np.sum((eb - eb.mean()) ** 2)
L(f"R2 в выборке (потолок), все 7: {r2:.3f}; коэффициенты", dict(zip(["c"] + X_COLS, np.round(b, 3))))
for c in X_COLS:
    A1 = np.column_stack([np.ones(len(eb)), xd[c].to_numpy()])
    b1 = np.linalg.lstsq(A1, eb.to_numpy(), rcond=None)[0]
    L(f"  R2 в выборке, только {c}: {1 - np.sum((eb.to_numpy() - A1 @ b1) ** 2) / np.sum((eb - eb.mean()) ** 2):.3f}")
# PIT вне выборки: помесячно, пары с t⁺ < начала месяца
tp = k["tp"].to_numpy()
per = k["date"].dt.to_period("M").to_numpy()
pred = {s: np.full(len(k), np.nan) for s in ("const", "all", "mdev", "viv", "corr", "mdev+viv+corr")}
sets = {"all": X_COLS, "mdev": ["mdev"], "viv": ["viv"], "corr": ["corr"], "mdev+viv+corr": ["mdev", "viv", "corr"]}
Xall = k[X_COLS].to_numpy(float)
for P in sorted(set(per)):
    pool = tp < np.datetime64(P.start_time)
    if len(np.unique(tp[pool])) < 252:
        continue
    rows = per == P
    pred["const"][rows] = e[pool].mean()
    for s, cols in sets.items():
        ix = [X_COLS.index(c) for c in cols]
        A = np.column_stack([np.ones(pool.sum()), Xall[pool][:, ix]])
        bb = np.linalg.lstsq(A, e[pool], rcond=None)[0]
        pred[s][rows] = np.column_stack([np.ones(rows.sum()), Xall[rows][:, ix]]) @ bb
act = np.isfinite(pred["const"])
ebar_r = pd.Series(e).groupby(dates).transform("mean").to_numpy()
L(f"PIT: активных строк {act.sum()} (с {pd.Timestamp(k.loc[act, 'date'].min()).date()})")
for s in sets:
    num = np.sum((ebar_r[act] - pred[s][act]) ** 2)
    den = np.sum((ebar_r[act] - pred["const"][act]) ** 2)
    L(f"  R2 PIT вне выборки ē против PIT-константы, {s}: {1 - num / den:.3f}")
yrs = k["date"].dt.year.to_numpy()
for s in ("all", "mdev+viv+corr"):
    L(f"  по годам R2 PIT {s}:", {int(Y): round(1 - np.sum((ebar_r[act & (yrs == Y)] - pred[s][act & (yrs == Y)]) ** 2)
                                            / np.sum((ebar_r[act & (yrs == Y)] - pred["const"][act & (yrs == Y)]) ** 2), 3)
                                  for Y in (2018, 2019, 2020, 2021)})

L("## (2) возврат к долгому уровню: φ22 и half-life (сессий), факт и прогнозы")
z = np.log(k["rv22"].to_numpy()) - np.log(k["rv252"].to_numpy())
u = np.log(y) - np.log(k["rv252"].to_numpy())
tk = k["ticker"].to_numpy()


def slope(dep, m):
    d = pd.DataFrame({"z": z[m], "v": dep[m], "t": tk[m]})
    d["z"] -= d.groupby("t")["z"].transform("mean")
    d["v"] -= d.groupby("t")["v"].transform("mean")
    return float((d["z"] * d["v"]).sum() / (d["z"] ** 2).sum())


def hl(ph):
    return round(22 * np.log(0.5) / np.log(ph), 1) if 0 < ph < 1 else float("nan")


msh = k["msh"].to_numpy()
L("режим | строк | φ22 факт | half-life факт | φ22 HS22 | φ22 M22 | φ22 P5½ | φ22 ядро K | ср. e HS22 | QLIKE HS22")
for nm, m in [("все", np.ones(len(k), bool)),
              ("низк. рынок (mdev терциль 0)", k["reg"].to_numpy() == 0),
              ("сред. рынок", k["reg"].to_numpy() == 1),
              ("выс. рынок", k["reg"].to_numpy() == 2),
              ("рост (msh > 0)", msh > 0), ("спад (msh ≤ 0)", msh <= 0),
              ("выс. и рост", (k["reg"].to_numpy() == 2) & (msh > 0)), ("выс. и спад", (k["reg"].to_numpy() == 2) & (msh <= 0))]:
    f_ph = {c: slope(k[c].to_numpy() - np.log(k["rv252"].to_numpy()), m) for c in ("HS22", "M22", "P5", "K")}
    ph = slope(u, m)
    q = V.C.m17(k, V.C.qlike(y, k["HS22"].to_numpy()), m)
    L(f"{nm} | {m.sum()} | {ph:.3f} | {hl(ph)} | " + " | ".join(f"{f_ph[c]:.3f}" for c in ("HS22", "M22", "P5", "K"))
      + f" | {e[m].mean():.3f} | {q:.4f}")
L("по годам: φ22 факт / HS22:", {int(Y): (round(slope(u, yrs == Y), 3), round(slope(k['HS22'].to_numpy() - np.log(k['rv252'].to_numpy()), yrs == Y), 3))
                                for Y in (2017, 2018, 2019, 2020, 2021)})
# рыночный уровень: возврат рыночного фактора (по датам)
mz = (ms["mf22"] - ms["mfL"]).to_numpy()
mu = (ms["mf1"].shift(-22) - ms["mfL"]).to_numpy()
ok = np.isfinite(mz) & np.isfinite(mu) & (ms["date"] >= pd.Timestamp("2016-01-01")).to_numpy() & (ms["date"].shift(-22) <= V.END).to_numpy()
phm = float(np.polyfit(mz[ok], mu[ok], 1)[0])
L(f"рынок (среднее ln RV 17 бумаг), даты 2016–2021: φ22 {phm:.3f}, half-life {hl(phm)} сессий; строк {ok.sum()}")
L.save()
