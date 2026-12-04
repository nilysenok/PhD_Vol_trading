"""Дополнительные проверки: сверка с записанными числами манифеста FIX_h5.json и STUPENI.csv (собственные числа из vr_lib),
КЛ4 узла 1 (своя реализация), статистика множителя КЛ1 по узлам и годам, смещение mean(rv/f), КЛ1 только на dev-кадре.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vr_lib as V  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
tp = V.tp_panel()
raw = {n: V.seed_frames(n) for n in range(0, 7)}
cal = {n: [V.kl1(f, tp) for f in fl] for n, fl in raw.items()}
rawL = V.loss_table({f"n{n}": raw[n] for n in raw})
calL = V.loss_table({f"n{n}": cal[n] for n in cal})

# 1. записанные числа манифеста
man = json.load(open(V.ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json"))
ids = {"T2-FULL.r2": 1, "T2U.Kv.r2": 2, "T2S2.D1": 3, "T2S5.K2": 4, "UPR8.XG5.I5": 5}
rows = []
for v in man["versions"]:
    n = ids.get(v["series_id"])
    if n is None:
        continue
    nm = v["numbers"]
    for w, key_raw, key_cal in (("dev", "m17_dev_raw", "m17_dev"), ("full", "m17_full_raw", "m17_full")):
        Rw, Cw = V.window(rawL, tp, w), V.window(calL, tp, w)
        rows.append(dict(узел=n, id=v["series_id"], окно=w, вариант="без КЛ", записано=nm[key_raw], моё=V.m17(Rw, f"n{n}")))
        if v["kl"] == "KL1":
            rows.append(dict(узел=n, id=v["series_id"], окно=w, вариант="КЛ1", записано=nm[key_cal], моё=V.m17(Cw, f"n{n}")))

# 2. КЛ4 узла 1 (по бумагам: c = mean(y/f) по закрытым парам бумаги, n ≥ 60, иначе 1)
def kl4(fr, tp, min_pairs=60):
    m = fr.merge(tp, on=["date", "ticker"], how="left")
    out = fr.copy()
    c = np.ones(len(m))
    for t, ix in m.groupby("ticker").indices.items():
        g = m.iloc[ix]
        ok = ((g["rv"] > 0) & (g["f"] > 0) & g["tp"].notna()).to_numpy()
        r = (g["rv"] / g["f"]).to_numpy()[ok]
        tt = g["tp"].to_numpy("datetime64[ns]")[ok]
        o = np.argsort(tt, kind="stable")
        cs = np.concatenate([[0.0], np.cumsum(r[o])])
        n = np.searchsorted(tt[o], g["date"].to_numpy("datetime64[ns]"), side="right")
        c[ix] = np.where(n >= min_pairs, cs[n] / np.maximum(n, 1), 1.0)
    out["f"] = fr["f"].to_numpy() * c
    return out


k4L = V.loss_table({"n1": [kl4(f, tp) for f in raw[1]]})
for w in ("dev", "full", "strict", "2022-25"):
    rows.append(dict(узел=1, id="T2-FULL.r2", окно=w, вариант="КЛ4 (своя)", записано=np.nan, моё=V.m17(V.window(k4L, tp, w), "n1")))
pd.DataFrame(rows).assign(расх=lambda d: d["моё"] - d["записано"]).to_csv(OUT / "V_R_MANIFEST.csv", index=False)

# 3. STUPENI XL6
st = pd.read_csv(V.ROOT / "docs/plany/lestnicy/XG5/rezultat/STUPENI.csv")
x = st[st["id"].str.contains("XL6")]
print(x[["id", "М17_dev", "М17_full"]].to_string())
for w, c in (("dev", "М17_dev"), ("full", "М17_full")):
    print("XL6", w, "моё без КЛ", V.m17(V.window(rawL, tp, w), "n6"), "КЛ1", V.m17(V.window(calL, tp, w), "n6"))

# 4. статистика множителя КЛ1 и смещения по узлам
M = rawL.merge(tp, on=["date", "ticker"], how="left")
st_rows = []
for n in (0, 1, 2, 3, 4, 5, 6):
    c = (cal[n][0]["f"] / raw[n][0]["f"]).groupby(raw[n][0]["date"].dt.year).mean()
    f = raw[n][0]
    ratio = (f["rv"] / f["f"]).groupby(f["date"].dt.year).mean()  # смещение: mean(rv/f), оптимум QLIKE = 1
    st_rows.append(dict(узел=n, **{f"c_{y}": round(float(c.loc[y]), 3) for y in (2017, 2019, 2020, 2022, 2025)}, **{f"rv/f_{y}": round(float(ratio.loc[y]), 3) for y in (2017, 2020, 2022, 2025)},
                        rv_f_full=round(float((f["rv"] / f["f"]).mean()), 3)))
print(pd.DataFrame(st_rows).to_string())
pd.DataFrame(st_rows).to_csv(OUT / "V_R_FAKTORY.csv", index=False)

# 5. потери по годам: печатный ряд без КЛ / с КЛ1, узел 6 без КЛ / с КЛ1 (пул года)
yr = pd.DataFrame({"n0": rawL.groupby("year")["n0"].mean(), "n0_kl1": calL.groupby("year")["n0"].mean(),
                   "n6": rawL.groupby("year")["n6"].mean(), "n6_kl1": calL.groupby("year")["n6"].mean()})
print(yr.round(4).to_string())
yr.round(5).to_csv(OUT / "V_R_GODY.csv")

# 6. КЛ1 только на dev-кадре (проверка: для окна dev множитель не зависит от строк после 2021)
dev_only = {n: [V.kl1(f[f["date"] <= V.DEV_END], tp) for f in raw[n]] for n in (0, 6)}
dl = V.loss_table({f"n{n}": dev_only[n] for n in dev_only})
print("dev с КЛ1 на dev-кадре: n0", V.m17(V.window(dl, tp, "dev"), "n0"), "n6", V.m17(V.window(dl, tp, "dev"), "n6"))
