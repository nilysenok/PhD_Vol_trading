"""В2, d6: (а) двухкомпонентное ядро «рынок + отклонение бумаги» MC22 как новый канал; (б) доверие HS22 ↔ P5½ по причинному
режиму рынка (адаптивная память: доля короткого горизонта); (в) страховочный множитель по разбросу рыночного фактора.

(а) Панель dev с 2014-06 (`data.load("dev", "mix")`), пары (d, t⁺ = строка бумаги d + 22), y — RV дня t⁺ (цель не меняется).
  DIRo:  ln y = a_i + b·[l1, l5, l22] (как DIR22 C10, только своя история бумаги) — контроль «без рынка»;
  DIRo+L: + l252 (долгий уровень бумаги);
  MC22:  ln y = a_i + b_M·[mf1, mf5, mf22, mfL, 2·ln RVI] + b_I·[l1 − mf1, l5 − mf5, l22 − mf22, l252 − mfL];
  MC22n: MC22 без RVI;  MC22p: рыночный блок даты d − 252 сессий рынка (плацебо, тот же разброс).
  Наклоны общие для 17 бумаг, a_i свои; оценка раз в год Y по парам t⁺ < 1.1.Y и d ≥ 2015-07-01; уровень c_Y — обрезанная
  QLIKE-константа пула (Q0,99, веса 1/n_i, как DIR22 C10). Прогноз строк d ∈ Y. Эмбарго: t⁺ пула < 1.1.Y ≤ d.
  Смеси с HS22: геометрическая ⅓ (без параметров) и PIT κ помесячно (`c9_common.pit_weight`, сетка 21, ≥ 252 дат).
(б) ln F = (1 − κ_s) ln HS22 + κ_s ln P5½, κ_s PIT помесячно по режиму рынка s (терцили mdev) — `pit_weight_state`.
(в) ln F = ln HS22 + β·(v_d − v̄_d), v = разброс ln RV^m по бумагам (disp) или σ(Δ mf1) за 22 сессии (vov); v̄ — PIT-среднее
  по прошлым датам; β ∈ сетка {0…0,6} PIT помесячно.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d6_comp.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d6_comp.txt")
C = V.C
k = V.frame()
y = k["y"].to_numpy()
tk = k["ticker"].to_numpy()
HS, M22, P5 = (k[c].to_numpy() for c in ("HS22", "M22", "P5"))
p = V.panel_state()
ms = V.market_state(p).sort_values("date").reset_index(drop=True)
ms["iv"] = 2 * np.log(ms["close_RVI"])
ms["mdev"] = ms["mf22"] - ms["mfL"]
ms["vov"] = ms["mf1"].diff().rolling(22, min_periods=22).std()
MK = ["mf1", "mf5", "mf22", "mfL", "iv"]
for c in MK:
    ms[c + "_p"] = ms[c].shift(252)
q = p.merge(ms[["date"] + MK + [c + "_p" for c in MK] + ["disp", "vov", "mdev"]], on="date", how="left", validate="many_to_one")
q = q.sort_values(["ticker", "date"]).reset_index(drop=True)
g = q.groupby("ticker", sort=False)
q["y"] = g["rv"].shift(-22)
q["tp"] = g["date"].shift(-22)
q["l1"], q["l5"], q["l22"], q["l252"] = (np.log(q[c]) for c in ("rvx", "rv5", "rv22", "rv252"))


def design(kind):
    if kind == "DIRo":
        return q[["l1", "l5", "l22"]].to_numpy()
    if kind == "DIRo+L":
        return q[["l1", "l5", "l22", "l252"]].to_numpy()
    sfx = "_p" if kind == "MC22p" else ""
    mk = [c + sfx for c in MK if not (kind == "MC22n" and c == "iv")]
    M = q[mk].to_numpy()
    base = [q[c + sfx].to_numpy() for c in ("mf1", "mf5", "mf22", "mfL")]
    idio = np.column_stack([q[o].to_numpy() - b for o, b in zip(("l1", "l5", "l22", "l252"), base)])
    return np.column_stack([M, idio])


def fit_fe(X, yl, t):
    Xd, yd = X.copy(), yl.copy()
    mx, my = {}, {}
    for s in np.unique(t):
        r = t == s
        mx[s], my[s] = Xd[r].mean(0), yd[r].mean()
        Xd[r] -= mx[s]
        yd[r] -= my[s]
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    return b, {s: my[s] - mx[s] @ b for s in mx}


def cal(yv, lnf, t):
    w = 1.0 / pd.Series(t).map(pd.Series(t).value_counts()).to_numpy()
    r = yv / np.exp(lnf)
    r = np.minimum(r, np.quantile(r, 0.99))
    return float(np.log(np.sum(w * r) / w.sum()))


dt = q["date"].to_numpy()
tpq = q["tp"].to_numpy()
tq = q["ticker"].to_numpy()
fc = {}
for kind in ("DIRo", "DIRo+L", "MC22", "MC22n", "MC22p"):
    X = design(kind)
    out = np.full(len(q), np.nan)
    for Y in (2017, 2018, 2019, 2020, 2021):
        jan = np.datetime64(f"{Y}-01-01")
        ok = np.isfinite(X).all(1)
        tr = ok & (q["y"].to_numpy() > 0) & (tpq < jan) & (dt >= np.datetime64("2015-07-01"))
        te = ok & (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        b, a = fit_fe(X[tr], np.log(q["y"].to_numpy()[tr]), tq[tr])
        av = np.array([a.get(s, np.nan) for s in tq])
        lf = av + X @ b
        c = cal(q["y"].to_numpy()[tr], lf[tr], tq[tr])
        out[te] = lf[te] + c
        if kind == "MC22":
            L(f"MC22 {Y}: пар {tr.sum()}, b {np.round(b, 3)}, c_Y {c:.3f}")
    fc[kind] = out
f = q[["date", "ticker"]].assign(**fc)
m = k[["date", "ticker"]].merge(f, on=["date", "ticker"], how="left", validate="one_to_one")
ser = {c: m[c].to_numpy() for c in fc}
L("пропуски в каналах на ключе:", {c: int(np.isnan(v).sum()) for c, v in ser.items()})
L("## (а) каналы и смеси против HS22 (М17 HS22 0.4958)")
L(C.HEAD)
for nm, v in ser.items():
    L(C.fmt(C.row(k, y, HS, v, 22, nm, "HS22")))
L(C.fmt(C.row(k, y, ser["DIRo"], ser["MC22"], 22, "MC22", "DIRo")))
L(C.fmt(C.row(k, y, ser["DIRo+L"], ser["MC22"], 22, "MC22", "DIRo+L")))
L(C.fmt(C.row(k, y, ser["MC22p"], ser["MC22"], 22, "MC22", "MC22p")))
L(C.fmt(C.row(k, y, ser["MC22n"], ser["MC22"], 22, "MC22", "MC22n (без RVI)")))
for nm in ("DIRo", "MC22", "MC22n", "MC22p"):
    third = (2 * HS + ser[nm]) / 3
    L(C.fmt(C.row(k, y, HS, third, 22, f"HS22^⅔·{nm}^⅓", "HS22")))
    w, _ = C.pit_weight(k, y, HS, ser[nm])
    L(C.fmt(C.row(k, y, HS, (1 - w) * HS + w * ser[nm], 22, f"PIT κ HS22→{nm} (ср. κ {w[w > 0].mean() if (w > 0).any() else 0:.2f})", "HS22")))
e = pd.DataFrame({n: np.log(y) - v for n, v in {"HS22": HS, "MC22": ser["MC22"], "DIRo": ser["DIRo"], "M22": M22, "P5": P5}.items()})
L("corr ошибок ln:", e.corr().round(3).to_dict())

L("## (б) доверие HS22 → P5½ по режиму рынка (адаптивная память горизонта)")
mv = ms["mdev"].to_numpy()
reg = np.ones(len(ms), int)
for j in range(len(ms)):
    past = mv[:j][np.isfinite(mv[:j])]
    if len(past) >= 252 and np.isfinite(mv[j]):
        q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
        reg[j] = 0 if mv[j] <= q1 else (2 if mv[j] > q2 else 1)
R = k[["date"]].merge(pd.DataFrame({"date": ms["date"], "reg": reg}), on="date", how="left")["reg"].to_numpy()
w_all, _ = C.pit_weight(k, y, M22, P5)
w_st = C.pit_weight_state(k, y, M22, P5, R)
L(C.HEAD)
L(C.fmt(C.row(k, y, HS, (1 - w_all) * M22 + w_all * P5, 22, "M22→P5½ PIT κ общий", "HS22")))
L(C.fmt(C.row(k, y, HS, (1 - w_st) * M22 + w_st * P5, 22, "M22→P5½ PIT κ по режиму рынка", "HS22")))
L(C.fmt(C.row(k, y, (1 - w_all) * M22 + w_all * P5, (1 - w_st) * M22 + w_st * P5, 22, "по режиму", "общий κ")))
yrs = k["date"].dt.year.to_numpy()
L("κ по режиму (среднее за год, низк/сред/выс):", {int(Y): [round(float(w_st[(yrs == Y) & (R == s)].mean()), 2) for s in (0, 1, 2)] for Y in (2018, 2019, 2020, 2021)})

L("## (в) страховочный множитель по разбросу рынка")
per = k["date"].dt.to_period("M").to_numpy()
tp = k["tp"].to_numpy()
for vn in ("disp", "vov"):
    vd = ms[["date", vn]].copy()
    vd["bar"] = vd[vn].expanding(252).mean().shift(1)
    vd["sd"] = vd[vn].expanding(252).std().shift(1)  # PIT-масштаб (первый прогон делил на σ всей выборки — не PIT, исправлено)
    z = k[["date"]].merge(vd, on="date", how="left")
    zz = ((z[vn] - z["bar"]) / z["sd"]).fillna(0).to_numpy()
    beta = np.zeros(len(k))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        best = min(((C.m17(k, C.qlike(y, HS + b * zz), pool), abs(b), b) for b in (0.0, 0.05, -0.05, 0.1, -0.1, 0.2, 0.3, 0.4, 0.6)))
        beta[per == P] = best[2]
    L(C.fmt(C.row(k, y, HS, HS + beta * zz, 22, f"HS22 + β·{vn}", "HS22")), "| β по годам",
      {int(Y): round(float(beta[yrs == Y].mean()), 3) for Y in (2018, 2019, 2020, 2021)})
L.save()
