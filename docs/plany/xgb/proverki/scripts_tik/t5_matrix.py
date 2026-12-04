"""Пункт 5а: снимок матрицы — 234 признака, группы 23/99/80/32, значения против источников, даты <= 31.12.2025."""
import re
import numpy as np, pandas as pd
from vt_lib import R, OWN, PIT, OWN23, cols234, panel, LAST

M = pd.read_parquet(R / "data/regen/gl3v/XGBTIK/matrica_234.parquet")
cols = cols234()
extra = [c for c in M.columns if c not in cols]
print("столбцов в снимке:", M.shape[1], "признаков из config:", len(cols), "в снимке есть все:", all(c in M.columns for c in cols),
      "порядок как в config:", list(M.columns[2:2 + 234]) == cols, "прочие:", extra)
print("строк", len(M), "дата min/max", M["date"].min().date(), M["date"].max().date(), "после 31.12.2025:", int((M["date"] > LAST).sum()),
      "max tp:", {h: str(M[f"tp{h}"].max().date()) for h in (1, 5, 22)})
IDX = re.compile(r"^(rv|close|idx)_(MOEXMM|IMOEX|MOEXTL|MOEXEU|CNYRUB_TOM|RVI|MOEXCH|MOEXFN|MOEXCN|RGBI|MOEXOG)(_|$)")
GLB = {"brent", "vix", "sp500", "gold", "dxy", "eem", "wti", "tbill_3m", "treasury_10y", "treasury_5y"}
g = {"own": [c for c in cols if c in OWN23],
     "idx": [c for c in cols if c not in OWN23 and IDX.match(c)],
     "glob": [c for c in cols if c not in OWN23 and not IDX.match(c) and (c.startswith("yahoo_") or c in GLB)]}
g["macro"] = [c for c in cols if c not in g["own"] + g["idx"] + g["glob"]]
print("группы:", {k: len(v) for k, v in g.items()}, "macro:", sorted(set(c.split("_lag1")[0].split("_diff")[0] for c in g["macro"])))
P = panel(cols)
assert len(P) == len(M)
a = M.sort_values(["ticker", "date"]).reset_index(drop=True)
bad = {}
for c in cols + [f"y{h}" for h in (1, 5, 22)]:
    x, y = a[c].to_numpy(float), P[c].to_numpy(float)
    y = np.where(np.isinf(y), np.nan, y)
    same = (np.isnan(x) & np.isnan(y)) | (x == y)
    if not same.all():
        bad[c] = int((~same).sum())
print("расхождений снимка с моей сборкой из источников (признаки+цели):", bad)
print("tp: ", all((a[f"tp{h}"].fillna(pd.Timestamp(0)) == P[f"tp{h}"].fillna(pd.Timestamp(0))).all() for h in (1, 5, 22)))
print("inf в источниках → NaN в снимке; inf в снимке:", int(np.isinf(a[cols].to_numpy(float)).sum()))
# точечная сверка с сырьём: 3 даты x 3 бумаги, прямое чтение строк parquet
rng = np.random.default_rng(7)
dates = pd.to_datetime(rng.choice(a["date"].unique(), 3, replace=False))
tick = list(rng.choice(sorted(a["ticker"].unique()), 3, replace=False))
oc = [c for c in cols if c in OWN23]
ec = [c for c in cols if c not in OWN23]
o = pd.read_parquet(OWN, columns=["date", "ticker"] + oc, filters=[("date", "in", [d.date() for d in dates])])
e = pd.read_parquet(PIT, columns=["date", "ticker"] + ec, filters=[("date", "in", list(dates))])
o["date"], e["date"] = pd.to_datetime(o["date"]), pd.to_datetime(e["date"])
n_bad = n_cmp = 0
for d in dates:
    for t in tick:
        r = a[(a["date"] == d) & (a["ticker"] == t)]
        ro = o[(o["date"] == d) & (o["ticker"] == t)]
        re_ = e[(e["date"] == d) & (e["ticker"] == t)]
        if len(r) != 1 or len(ro) != 1 or len(re_) != 1:
            print("нет строки", d.date(), t, len(r), len(ro), len(re_))
            continue
        src = pd.concat([ro[oc].reset_index(drop=True), re_[ec].reset_index(drop=True)], axis=1)[cols].iloc[0].to_numpy(float)
        src = np.where(np.isinf(src), np.nan, src)
        snap = r[cols].iloc[0].to_numpy(float)
        ok = (np.isnan(src) & np.isnan(snap)) | (src == snap)
        n_cmp += 234
        n_bad += int((~ok).sum())
print("точечная сверка:", [d.date().isoformat() for d in dates], tick, "значений", n_cmp, "расхождений", n_bad)
