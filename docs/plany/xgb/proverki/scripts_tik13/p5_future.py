"""Пункт 5: «будущее не влияет» на ячейках T12_13_a. В копии панели в памяти признаки и rv со 2-го торгового дня прогнозного года Y заменены шумом:
опора (коэффициенты настройки и итога), модель, s²-обуч, s²-вал и ŷ первого дня года обязаны совпасть побитно. Контроли (положительные):
шум в признаках позднее первого дня меняет ŷ следующих дней; шум в обучающей области (с ~1 ноября Y-1) меняет опору и модель.
Доп.: для первой ячейки пересчитываются 34 x 5 точек кривой T13_5a (настройка того же якоря) на чистых и зашумлённых данных и сверяются с записью.
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p5_future.py SBER 1 2022 | VTBR 22 2019"""
import sys, json
import numpy as np, pandas as pd
from v13_lib import *

tk, h, Y = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
CURVE = len(sys.argv) > 4 and sys.argv[4] == "curve"
G34 = setka("SETKA_T5.csv")
_, js = stored("T12_13_a", tk, h, Y)
pt, n = js["point"], js["n_estimators"]


def poison(since):
    def tr(a):
        rng = np.random.default_rng(123)
        m = (a["date"] >= since).to_numpy()
        a = a.copy()
        for c in OWN23:
            if c == "rv":
                a.loc[m, c] = np.exp(rng.normal(-5, 2, m.sum()))
            else:
                v = a[c].to_numpy(float)
                a.loc[m, c] = rng.normal(0, 50 * (np.nanstd(v) or 1.0), m.sum())
        return a
    return tr


clean_p = panel()
dates = np.sort(clean_p["date"].unique())
second = pd.Timestamp(dates[dates >= np.datetime64(j1(Y))][1])
fut = refit_cell(panel(transform=poison(second)), tk, h, Y, G34, pt, n)
clean = refit_cell(clean_p, tk, h, Y, G34, pt, n)
early = refit_cell(panel(transform=poison(j1(Y - 1) + pd.Timedelta(days=304))), tk, h, Y, G34, pt, n)
q, _ = stored("T12_13_a", tk, h, Y)
eq = lambda a, b: bool(np.array_equal(np.asarray(a, float), np.asarray(b, float)))
print(f"ячейка T12_13_a {tk} h{h} Y{Y}: точка {pt}, n {n}; шум с {str(second)[:10]} (2-й торговый день)")
print("clean против записи автора: max|dŷ| =", float(np.abs(clean["yhat"] - q["yhat"].to_numpy(float)).max()))
print("будущее=шум: опора итога идентична:", eq(clean["har_final"], fut["har_final"]), "; опора настройки:", eq(clean["har_tune"], fut["har_tune"]),
      "; s2_tr:", clean["s2_tr"] == fut["s2_tr"], "; s2_val:", clean["s2_val"] == fut["s2_val"],
      "; опора 1-го дня:", clean["base_te"][0] == fut["base_te"][0], "; ŷ 1-го дня:", clean["yhat"][0] == fut["yhat"][0],
      "(дата", str(clean["d"].loc[clean["te"], "date"].iloc[0])[:10], "=", str(fut["d"].loc[fut["te"], "date"].iloc[0])[:10], ")")
print("контроль: ŷ дней со 2-го отличается у доли", float((clean["yhat"][1:] != fut["yhat"][1:]).mean()), "; опора со 2-го дня отличается у доли",
      float((clean["base_te"][1:] != fut["base_te"][1:]).mean()))
print("контроль: шум в обучающей области (с ~1.11.Y-1): опора итога меняется:", not eq(clean["har_final"], early["har_final"]),
      "; s2_tr меняется:", clean["s2_tr"] != early["s2_tr"], "; ŷ 1-го дня меняется:", clean["yhat"][0] != early["yhat"][0])
if CURVE:
    # кривая настройки T13_5a того же якоря: 34 точки, n по 5 значениям; обучение t⁺ < 1.01.(Y-1), опора на тех же строках
    def curve(df):
        d, rv, y = prep(df, tk, h)
        tr, va, fin, te = windows(d, h, Y)
        ct, _ = har_fit(d, y, tr)
        bt = har_pred(d, ct, float(np.mean(y[tr])))
        X = lambda m: d.loc[m, OWN23].to_numpy(np.float32)
        dtr, dva = dmat(X(tr), y[tr], bt[tr]), dmat(X(va), bm=bt[va])
        out = {}
        for i, p in enumerate(G34):
            b = fit_xgb(p, dtr, max(NS))
            for k in NS:
                out[(i, k)] = qlike(rv[va], b.predict(dva, iteration_range=(0, k)))
        return out
    c0, c1 = curve(clean_p), curve(panel(transform=poison(second)))
    _, jt = stored("T13_5a", tk, h, Y)
    ref = {(int(i), int(k)): float(v) for i, k, v in jt["qlike_val"]}
    print("кривая T13_5a (170 точек): мой clean против записи max|d| =", max(abs(c0[k] - ref[k]) for k in ref),
          "; clean против шума в будущем: идентична:", c0 == c1)
