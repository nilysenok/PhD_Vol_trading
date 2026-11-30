"""G3: что знает GRU h22 (dev, потолок/просмотр (71)). Полный разбор full — `M7/GRU_H22/PRICHINY.md` (не повторяется).

1. М17 по годам и бумагам: GRU КЛ1, GRU без КЛ, HS22, M22, HAR-J КЛ1.
2. «Двойник» GRU без сети: ln F = ln RV^y_d (среднее RV 250 сессий ≤ d) + ½·ln RV^m-поправка? — нет: ровно две PIT-формы
   G250 = lrvy + c_Y и G66 = lrvq + c_Y, c_Y = ln mean min(y/F, Q₀,₉₉) по пулу t⁺ < 1.1.Y (уровень как КЛ2, годовой).
   Если двойник ≈ GRU, сеть на h22 — это сглаженный долгий уровень плюс калибровка.
3. Корреляция ошибок ln(y/F) GRU с остальными — по годам; лучшая постоянная доля GRU в пуле с HS22 на всей dev (оракул веса).
"""
import sys

import numpy as np
import pandas as pd
import v0_common as V

f = V.frame()
y = f["y"].to_numpy()
tk = f["ticker"].to_numpy()
yr = f["year"].to_numpy()
ser = {k: f[c].to_numpy() for k, c in (("GRU КЛ1", "gru"), ("GRU сырой", "gru_raw"), ("LSTM КЛ1", "lstm"), ("HS22", "HS22"),
                                         ("M22", "M22"), ("HAR-J КЛ1", "lk1"))}
dt, tp = f["date"].to_numpy(), f["tp"].to_numpy()
for nm, col in (("двойник G250", "lrvy"), ("двойник G66", "lrvq"), ("двойник G22", "lrvm")):
    base = f[col].to_numpy()
    out = np.full(len(y), np.nan)
    for Y in (2017, 2018, 2019, 2020, 2021):
        jan = np.datetime64(f"{Y}-01-01")
        pool = tp < jan
        rows = (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        if pool.sum() < 1000:
            r = y[rows] / np.exp(base[rows])       # 2017: пула нет — строки 2017 не участвуют в сравнении ниже
            continue
        r = y[pool] / np.exp(base[pool])
        out[rows] = base[rows] + np.log(np.mean(np.minimum(r, np.quantile(r, 0.99))))
    ser[nm] = out

act = (yr >= 2018)
print("## 1. М17 по годам (dev) и число бумаг лучше HS22 (2018–2021)")
rows = []
for nm, v in ser.items():
    d = {"ряд": nm, "2018–21": round(V.m17(f, V.qlike(y, v), act), 4)}
    for Y in (2017, 2018, 2019, 2020, 2021):
        m = yr == Y
        d[str(Y)] = round(V.m17(f, V.qlike(y, v), m), 4) if np.isfinite(v[m]).all() else None
    qa, qb = V.qlike(y, v), V.qlike(y, ser["HS22"])
    d["бумаг лучше HS22"] = int(sum(qa[act & (tk == t)].mean() < qb[act & (tk == t)].mean() for t in np.unique(tk)))
    rows.append(d)
print(pd.DataFrame(rows).to_string(index=False))

print("\n## 2. Близость двойников к GRU (2018–2021): корреляция ln F внутри бумаги, sd разности")
g = ser["GRU сырой"]
for nm in ("двойник G250", "двойник G66", "двойник G22", "HAR-J КЛ1", "M22"):
    v = ser[nm]
    a = pd.Series(g[act]).groupby(tk[act]).transform(lambda s: s - s.mean())
    b = pd.Series(v[act]).groupby(tk[act]).transform(lambda s: s - s.mean())
    print(f"{nm:14s} corr {np.corrcoef(a, b)[0, 1]:.3f} | sd(ln GRU − ln ряд) внутри бумаги {np.std(a - b):.3f}")

print("\n## 3. Корреляция ошибок GRU КЛ1 с HS22 по годам; оракульный вес GRU в пуле с HS22 (вся dev, не прогноз)")
e_g, e_h = np.log(y) - ser["GRU КЛ1"], np.log(y) - ser["HS22"]
print({int(Y): round(float(np.corrcoef(e_g[yr == Y], e_h[yr == Y])[0, 1]), 3) for Y in (2017, 2018, 2019, 2020, 2021)})
for w in (0.0, 0.1, 0.2, 0.3, 0.5):
    v = (1 - w) * ser["HS22"] + w * ser["GRU КЛ1"]
    print(f"  w = {w:.1f}: М17 {V.m17(f, V.qlike(y, v)):.4f}; 2020 {V.m17(f, V.qlike(y, v), yr == 2020):.4f}; без 2020 "
          f"{V.m17(f, V.qlike(y, v), yr != 2020):.4f}")
print("OK v1")
sys.exit(0)
