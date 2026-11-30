"""C13 a5: h22 — эконометрическое ядро h22 с уровнем Йенсена (HAR-C h22 + КЛ1, свойство GRU) внутри гибрида; структуры без параметров.

HC22K = `T1c9.HARC22` (ряд full, даты ≤ 2025-12-31) с КЛ1 `kal.calc.calibrate` (множитель по закрытым парам t⁺ < d, PIT).
Сверка: М17 dev = `T1/C9/harc_dev.csv` KL1 (0,49677). dev — выбор (потолок); W22 — описание (не выбор, (70), (127)).
Структуры объявлены здесь до просмотра их чисел (веса ⅓/½ — без подгонки). Только stdout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import c13_common as K
from models_v2.gl3v.kal import calc as kcalc, spec as kspec

k = K.frame(22)
W = K.windows(k)
y = k["y"].to_numpy(float)
d = K.rd("T1/T1c9.HARC22.full.h22.parquet")
cols = d.columns.tolist()
fcol = next(c for c in ("f", "F", "f_s0") if c in cols)
rvc = next(c for c in ("rv", "y") if c in cols)
d = d.rename(columns={rvc: "rv", fcol: "f"})
if "tp" not in d:
    d = d.rename(columns={"t_plus": "tp"})
d["tp"] = pd.to_datetime(d["tp"])
d = d[(d["date"].dt.year >= 2017)][["date", "ticker", "rv", "f", "tp"]].sort_values(["date", "ticker"]).reset_index(drop=True)
cell = kspec.Cell("BASE", "BASE", 22, "BASE", False, kspec.NO5, ())
cal = kcalc.calibrate(d, "KL1", cell)
cal["lk1"] = np.log(cal["f"])
d["lk0"] = np.log(d["f"])
m = k[["date", "ticker"]].merge(cal[["date", "ticker", "lk1"]].merge(d[["date", "ticker", "lk0"]], on=["date", "ticker"]), on=["date", "ticker"], how="left")
if m["lk1"].isna().any():
    raise SystemExit(f"HC22: нет {int(m['lk1'].isna().sum())} строк")
k["HC22K"], k["HC22"] = m["lk1"].to_numpy(), m["lk0"].to_numpy()
print(f"сверка: HC22 КЛ0 dev {K.m17(k, K.qlike(y, k['HC22'].to_numpy()), W['dev']):.5f} (C7 lk {K.m17(k, K.qlike(y, k['HARC22'].to_numpy()), W['dev']):.5f}); "
      f"HC22K КЛ1 dev {K.m17(k, K.qlike(y, k['HC22K'].to_numpy()), W['dev']):.5f} (harc_dev.csv 0,49677)")

S = {
    "HS22 (база)": k["HS22"],
    "HC22K отдельно": k["HC22K"],
    "GRU КЛ1 отдельно": k["GRU"],
    "P5½(d) отдельно": k["P5d"],
    "a: ⅔·⅓(X+L+HC22K) + ⅓ P5½(d)": 2 / 3 * (k["X"] + k["L"] + k["HC22K"]) / 3 + k["P5d"] / 3,
    "b: ⅓ M22 + ⅓ HC22K + ⅓ P5½(d)": (k["M22"] + k["HC22K"] + k["P5d"]) / 3,
    "c: ½ HC22K + ½ P5½(d)": (k["HC22K"] + k["P5d"]) / 2,
    "d: ½ M22 + ½ HC22K": (k["M22"] + k["HC22K"]) / 2,
    "e: ⅔ M22 + ⅓ HC22K (h5-путь заменён ядром h22)": 2 / 3 * k["M22"] + k["HC22K"] / 3,
    "f: ¼(X + L + HC22K + P5½(d))": (k["X"] + k["L"] + k["HC22K"] + k["P5d"]) / 4,
    "контроль: b с HC22 КЛ0": (k["M22"] + k["HC22"] + k["P5d"]) / 3,
    "контроль: b с GRU вместо HC22K": (k["M22"] + k["GRU"] + k["P5d"]) / 3,
}
lb = k["HS22"].to_numpy()
yr = k["tp"].dt.year.to_numpy()
print("\nряд | dev М17, Δ к HS22 %, p, SE, MDE, годы dev % | W22 М17, Δ % (описание) | full")
for nm, s in S.items():
    lf = s.to_numpy()
    out = []
    for w in ("dev", "W22"):
        a, b = K.m17(k, K.qlike(y, lf), W[w]), K.m17(k, K.qlike(y, lb), W[w])
        r = K.dm(k[W[w]].reset_index(drop=True), K.qlike(y, lf)[W[w]], K.qlike(y, lb)[W[w]], 22)
        extra = ""
        if w == "dev":
            yd = [K.pct(K.m17(k, K.qlike(y, lf), W[w] & (yr == Y)), K.m17(k, K.qlike(y, lb), W[w] & (yr == Y))) for Y in range(2017, 2022)]
            tk = k["ticker"].to_numpy()
            nt = sum(K.qlike(y, lf)[W[w] & (tk == t)].mean() < K.qlike(y, lb)[W[w] & (tk == t)].mean() for t in np.unique(tk))
            extra = f" SE {r['se_pct']} MDE {r['mde_pct']} годы {yd} бумаг {nt}"
        out.append(f"{a:.5f} Δ {K.pct(a, b):+.2f} p {r['p']}{extra}")
    full = K.m17(k, K.qlike(y, lf), W["full"])
    print(f"{nm:46s} | " + " | ".join(out) + f" | full {full:.4f}")

print("\nразложение (бумага × год t⁺): уровень / динамика; возврат φ (см. a1)")
grp = k["ticker"].astype(str) + "_" + k["tp"].dt.year.astype(str)
xl = (K.attach(k[["date", "ticker"]], K.states(K.panel())))
for w in ("dev", "W22"):
    msk = W[w]
    for c in ("HS22", "HC22K", "HC22", "GRU"):
        r = y[msk] / np.exp(k.loc[msk, c].to_numpy())
        g = pd.DataFrame({"g": grp[msk].to_numpy(), "t": k.loc[msk, "ticker"].to_numpy(), "r": r, "lr": np.log(r)})
        a = g.groupby("g").agg(mr=("r", "mean"), mlr=("lr", "mean"), t=("t", "first"), n=("r", "size"))
        a["lev"], a["dyn"] = a["mr"] - 1 - np.log(a["mr"]), np.log(a["mr"]) - a["mlr"]
        tt = a.groupby("t").apply(lambda z: pd.Series({"lev": np.average(z["lev"], weights=z["n"]), "dyn": np.average(z["dyn"], weights=z["n"])})).mean()
        x = (xl["lR5"] - xl["lR250"]).to_numpy()
        ok = msk & np.isfinite(x)
        xx = x[ok] - x[ok].mean()
        vv = k.loc[ok, c].to_numpy() - xl.loc[ok, "lR250"].to_numpy()
        phi = float(np.sum(xx * (vv - vv.mean())) / np.sum(xx * xx))
        print(f"[{w}] {c:6s} уровень {tt['lev']:.4f} динамика {tt['dyn']:.4f} φ {phi:.3f}")
