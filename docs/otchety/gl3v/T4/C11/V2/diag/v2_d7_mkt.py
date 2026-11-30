"""В2, d7: двухуровневый прогноз — уровень рынка от отдельной модели рыночного фактора, поперечная структура от HS22.

d2: 83 % устранимой QLIKE HS22 на dev — общий уровень месяца (рынок), 9 % — уровень бумаги-года, 8 % — динамика внутри месяца.
Рыночный фактор (среднее по 17 бумагам) шумит меньше бумаги, поэтому его отдельная модель может точнее оценить общий уровень.
Модель рынка (по датам d, история 2015-07…; оценка раз в год Y на датах с t⁺ < 1.1.Y; цель — Ȳ_t⁺ = ln mean_j y_j,t⁺):
  MK0: Ȳ = c + b·[mf1, mf5, mf22]                (HAR рынка, без долгого уровня — урок d4/d6);
  MK1: MK0 + b_iv·2 ln RVI                        (подразумеваемая волатильность — взгляд вперёд на 30 дней);
  MK2: MK1 + b_L·mfL                              (с долгим уровнем — для сравнения с уроком d4);
  MK1p: RVI даты d − 252 (плацебо).
Сравнение уровня рынка: H̄_d = ln mean_j F_HS22,j,d (уровень рынка, заложенный в HS22) против MK. Ошибка — QLIKE на Ȳ.
Пересадка: ln F_i = ln HS22_i + κ·(MK_d − H̄_d) — сдвиг всех бумаг даты на одну величину; κ = ⅓ (без параметров) и PIT κ
помесячно (сетка 0…1, `c9_common.pit_weight` на рядах ln HS22 и ln HS22 + (MK − H̄)). κ = 0 ⇒ HS22 побитно.
Контроль: тот же сдвиг с MK1p; и сдвиг на PIT-константу (средняя разность MK − H̄ по закрытым датам) — «тот же уровень».
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d7_mkt.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d7_mkt.txt")
C = V.C
k = V.frame()
y = k["y"].to_numpy()
HS = k["HS22"].to_numpy()
M22 = k["M22"].to_numpy()
p = V.panel_state()
ms = V.market_state(p).sort_values("date").reset_index(drop=True)
ms["iv"] = 2 * np.log(ms["close_RVI"])
ms["iv_p"] = ms["iv"].shift(252)
# цель рынка: ln среднего по бумагам RV строки d + 22 каждой бумаги (только пары с t⁺ ≤ 2021-12-31, панель dev)
pp = p[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).copy()
g = pp.groupby("ticker", sort=False)
pp["y"] = g["rv"].shift(-22)
pp["tp"] = g["date"].shift(-22)
tgt = pp[pp["y"] > 0].groupby("date").agg(ybar=("y", "mean"), tpmax=("tp", "max"), ny=("y", "size"))
ms = ms.merge(tgt, left_on="date", right_index=True, how="left")
ms["Y"] = np.log(ms["ybar"])
SPEC = {"MK0": ["mf1", "mf5", "mf22"], "MK1": ["mf1", "mf5", "mf22", "iv"], "MK2": ["mf1", "mf5", "mf22", "iv", "mfL"],
        "MK1p": ["mf1", "mf5", "mf22", "iv_p"]}
dts = ms["date"].to_numpy()
fc = {}
for nm, cols in SPEC.items():
    X = np.column_stack([np.ones(len(ms)), ms[cols].to_numpy()])
    out = np.full(len(ms), np.nan)
    for Yr in (2017, 2018, 2019, 2020, 2021):
        jan = np.datetime64(f"{Yr}-01-01")
        ok = np.isfinite(X).all(1)
        tr = ok & np.isfinite(ms["Y"].to_numpy()) & (ms["tpmax"].to_numpy() < jan) & (dts >= np.datetime64("2015-07-01")) & (ms["ny"].to_numpy() >= 15)
        te = ok & (dts >= jan) & (dts < np.datetime64(f"{Yr + 1}-01-01"))
        b = np.linalg.lstsq(X[tr], ms["Y"].to_numpy()[tr], rcond=None)[0]
        res = ms["Y"].to_numpy()[tr] - X[tr] @ b
        r = np.exp(res)
        cY = float(np.log(np.mean(np.minimum(r, np.quantile(r, 0.99)))))  # уровень QLIKE: E[ȳ/exp(Xb)] на пуле
        out[te] = (X[te] @ b) + cY
        if nm == "MK1":
            L(f"MK1 {Yr}: дат {tr.sum()}, b {np.round(b, 3)}, c {cY:.3f}")
    fc[nm] = out
mk = pd.DataFrame({"date": ms["date"], **fc})
k = k.merge(mk, on="date", how="left", validate="many_to_one")
Hbar = pd.Series(np.exp(HS)).groupby(k["date"].to_numpy()).transform("mean").pipe(np.log).to_numpy()
Ybar = pd.Series(y).groupby(k["date"].to_numpy()).transform("mean").pipe(np.log).to_numpy()
first = ~k.duplicated("date").to_numpy()


def ql(a, b):
    r = np.exp(a - b)
    return float(np.mean(r - np.log(r) - 1))


L("## уровень рынка: QLIKE по датам на Ȳ (среднее RV 17 бумаг), dev")
yrs = k["date"].dt.year.to_numpy()
L("ряд | все | " + " | ".join(str(Y) for Y in range(2017, 2022)))
for nm, v in [("H̄ (HS22)", Hbar), ("M̄ (M22)", pd.Series(np.exp(M22)).groupby(k["date"].to_numpy()).transform("mean").pipe(np.log).to_numpy())] + [(n, k[n].to_numpy()) for n in SPEC]:
    L(f"{nm} | {ql(Ybar[first], v[first]):.4f} | " + " | ".join(f"{ql(Ybar[first & (yrs == Y)], v[first & (yrs == Y)]):.4f}" for Y in range(2017, 2022)))
L("## пересадка уровня рынка в HS22")
L(C.HEAD)
per = k["date"].dt.to_period("M").to_numpy()
tp = k["tp"].to_numpy()
for nm in ("MK0", "MK1", "MK2", "MK1p"):
    d = k[nm].to_numpy() - Hbar
    L(C.fmt(C.row(k, y, HS, HS + d / 3, 22, f"HS22 + ⅓·({nm} − H̄)", "HS22")))
    w, _ = C.pit_weight(k, y, HS, HS + d)
    L(C.fmt(C.row(k, y, HS, HS + w * d, 22, f"HS22 + κ·({nm} − H̄), PIT κ (ср. {w[w > 0].mean() if (w > 0).any() else 0:.2f})", "HS22")))
    # контроль того же уровня: PIT-среднее d по закрытым датам (t⁺ < начала месяца)
    lev = np.zeros(len(k))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) >= 252:
            lev[per == P] = d[pool].mean()
    L(C.fmt(C.row(k, y, HS + lev / 3, HS + d / 3, 22, f"⅓·({nm} − H̄) против того же уровня", "⅓·уровень")))
d1 = k["MK1"].to_numpy() - Hbar
d1p = k["MK1p"].to_numpy() - Hbar
L(C.fmt(C.row(k, y, HS + d1p / 3, HS + d1 / 3, 22, "⅓·(MK1 − H̄)", "⅓·(MK1p − H̄)")))
L(C.fmt(C.row(k, y, M22, HS + d1 / 3, 22, "HS22 + ⅓·(MK1 − H̄)", "M22")))
L("corr(MK1 − H̄, Ȳ − H̄) по датам:", round(float(np.corrcoef(d1[first], (Ybar - Hbar)[first])[0, 1]), 3),
  "; MK0:", round(float(np.corrcoef((k["MK0"].to_numpy() - Hbar)[first], (Ybar - Hbar)[first])[0, 1]), 3))
L.save()
