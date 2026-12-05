"""G3: H5-7.SREZ — ряд full из рядов GF175 (dev + add) своим кодом; сверка с рядом автора (F, G, w по зёрнам), М17 full версии и базы, по годам, по зёрнам."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import json

import numpy as np
import pandas as pd

import h5lib as H
from h5lib import Q

P = H.panel()
fr = H.frames(P)
A = Q.anchor_col(P)
la = Q.la_of(fr[0], A)
Fs, Gs, Ws = H.run(fr, la)
print(f"панель {len(P)} строк, до {P['date'].max().date()}; ряд зерна {len(fr[0])} строк, {fr[0]['date'].min().date()}…{fr[0]['date'].max().date()}; строк с m252 NaN {int(np.isnan(la).sum())}")

mine = fr[0][["date", "ticker", "tp", "y"]].copy()
for s, F, G, W in zip(H.SEEDS, Fs, Gs, Ws):
    mine[f"F_s{s}"], mine[f"G_s{s}"], mine[f"w_s{s}"] = F, G, W
mine["la"] = la
mine.to_parquet(H.SCR / "h5_mine.parquet")
a = H.rd(H.AUTH)
m = mine.merge(a, on=["date", "ticker"], how="outer", suffixes=("", "_a"), validate="one_to_one", indicator=True)
print("ключи: только у меня", int((m["_merge"] == "left_only").sum()), "только у автора", int((m["_merge"] == "right_only").sum()))
m = m[m["_merge"] == "both"]
rows, worst = [], 0.0
for s in H.SEEDS:
    for k in ("F", "G"):
        d = float(np.abs(np.log(m[f"{k}_s{s}"]) - np.log(m[f"{k}_s{s}_a"])).max())
        rows.append((f"max|Δ ln {k}| зерно {s}", d))
        worst = max(worst, d)
    rows.append((f"max|Δ w| зерно {s}", float(np.abs(m[f"w_s{s}"] - m[f"w_s{s}_a"]).max())))
for n, v in rows:
    print(f"{n}: {v:.3e}")
lnG = {s: np.log(m[f"G_s{s}"].to_numpy()) for s in H.SEEDS}
lnGa = {s: np.log(m[f"G_s{s}_a"].to_numpy()) for s in H.SEEDS}
ens = float(np.abs(np.mean([lnG[s] for s in H.SEEDS], axis=0) - np.mean([lnGa[s] for s in H.SEEDS], axis=0)).max())
print(f"max|Δ| ансамбль (среднее ln G по зёрнам): {ens:.3e}; ВСЕГО max |Δ ln| (F, G, зёрна) {worst:.3e}")

Lb, Lc = H.lossy(fr[0], Fs), H.lossy(fr[0], Gs)
mb, mc = H.m17(Lb), H.m17(Lc)
print(f"строк в М17 {len(Lb)}; М17 full: база {mb:.9f} (известный ответ {H.BASE_KNOWN}; Δ {mb - H.BASE_KNOWN:+.2e}), версия {mc:.9f} (автор {H.VER_KNOWN}; Δ {mc - H.VER_KNOWN:+.2e}); эффект {100 * (1 - mc / mb):+.4f} %")
res = pd.read_csv("docs/plany/lgbm/vorota/H5-7.SREZ/VOROTA_REZULTAT.csv").iloc[0]
by = json.loads(res["by_year"])
yb, yc = H.year_table(Lb), H.year_table(Lc)
out, okY = [], True
for y in H.YEARS:
    n = int((Lb["yr"] == y).sum())
    ea = by[str(y)]
    e = 100 * (1 - yc[y] / yb[y])
    d = max(abs(yb[y] - ea["base"]), abs(yc[y] - ea["cand"]))
    okY &= d <= 5e-7 and n == ea["rows"] and abs(e - ea["effect_pct"]) <= 1e-4
    out.append({"год": y, "строк": n, "строк_автор": ea["rows"], "база_моя": yb[y], "база_автор": ea["base"], "версия_моя": yc[y], "версия_автор": ea["cand"], "эффект_%_мой": e, "эффект_%_автор": ea["effect_pct"], "max_abs_diff_М17": d})
pd.DataFrame(out).to_csv(H.OUT / "H5_SVERKA_GODY.csv", index=False)
print(pd.DataFrame(out)[["год", "строк", "база_моя", "версия_моя", "эффект_%_мой", "эффект_%_автор", "max_abs_diff_М17"]].round(6).to_string(index=False))
sd = json.loads(res["by_seed"])
sr = []
for i, s in enumerate(H.SEEDS):
    Lbs, Lcs = H.lossy(fr[0], [Fs[i]]), H.lossy(fr[0], [Gs[i]])
    b, c = H.m17(Lbs), H.m17(Lcs)
    sr.append({"зерно": s, "база_моя": b, "версия_моя": c, "эффект_%_мой": 100 * (1 - c / b), "база_автор": sd[str(s)]["base"], "версия_автор": sd[str(s)]["cand"], "эффект_%_автор": sd[str(s)]["effect_pct"]})
pd.DataFrame(sr).to_csv(H.OUT / "H5_SVERKA_ZERNA.csv", index=False)
print(pd.DataFrame(sr).round(6).to_string(index=False))
ch = {s: int((np.abs(np.log(mine[f"G_s{s}"]) - np.log(mine[f"F_s{s}"])) > 0).sum()) for s in H.SEEDS}
print("строк с G ≠ F (изменено срезом), у меня:", ch, "(автор: 39352 из 39488 по строкам с RV > 0)")
ok = worst <= 1e-9 and ens <= 1e-9 and abs(mb - H.BASE_KNOWN) <= 5e-7 and abs(mc - H.VER_KNOWN) <= 5e-7 and okY
print("G3", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
