"""Р4-V3: таблицы 3.1, 3.3, 3.4, 3.5 (тест 2019) — срез 2019 (даты 2019, rv>0) сохранённых рядов своим кодом; производные ячейки пересчитаны."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import v3_core as C

TAB = C.TAB


def slice19(b, fs):
    y = b.rv.to_numpy()
    q = np.mean([y / f - np.log(y / f) - 1 for f in fs], axis=0)
    d = b.assign(q=q)
    d = d[(d.date >= "2019-01-01") & (d.date <= "2019-12-31") & (d.rv > 0)].drop_duplicates(["date", "ticker"])
    return float(d.groupby("ticker").q.mean().mean()), len(d), d.ticker.nunique()


def hyb(h):
    if h == 1:
        d = C.rd("data/regen/gl3v/T2019/T2019.HYB.d1_h1.parquet")
        return d[["date", "ticker", "rv"]].reset_index(drop=True), [d.f_s0.to_numpy()]
    return C.load_ver(C.ver(5, "T1-C3B-HARC-F")) if h == 5 else C.load_ver(C.ver(22, "T3c3.F3"))


def get(model, h, exact=False):
    if model == "Гибрид":
        return hyb(h)
    if model in ("GJR-GARCH", "LSTM", "GRU"):
        return C.load_m7(model, h)
    if exact and model == "HAR-J":
        return C.load_ver(C.ver(h, "T1-FULL-FINAL", "KL1" if h != 22 else None))
    return C.load_ver(C.rec(h, model))


def num(x):
    try:
        return float(str(x).replace(",", ".").replace("%", ""))
    except ValueError:
        return np.nan


V = {}
for m in ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU", "Гибрид"]:
    for h in (1, 5, 22):
        V[(m, h)] = slice19(*get(m, h))
for h in (1, 5):
    V[("HAR-J-exact", h)] = slice19(*get("HAR-J", h, True))
tot = bad = 0


def chk(tab, key, pub, mine, tol=6e-5):
    global tot, bad
    tot += 1
    if not (abs(pub - mine) <= tol):
        bad += 1
        print("РАСХ", tab, key, pub, mine)


# ---- 3.5 (итоговый) и 3.3 / 3.4 / 3.1 (те же ряды)
t5 = pd.read_csv(TAB / "TAB_ITOG_3.5.csv")
for _, r in t5.iterrows():
    if r["строка"] in ("первое место",):
        continue
    h = int(r["столбец"].split("=")[1])
    v = num(r["итоговый"])
    chk("3.5", (r["строка"], h), v, V[(r["строка"], h)][0])
    if not np.isnan(num(r["исправленный"])) and r["строка"] == "HAR-J" and h in (1, 5):
        chk("3.5 испр", (r["строка"], h), num(r["исправленный"]), V[("HAR-J-exact", h)][0])
# первое место: минимум среди 7 моделей (гибрид в h5, h22 — резерв, в сравнение не входит (47))
for _, r in t5[t5["строка"] == "первое место"].iterrows():
    h = int(r["столбец"].split("=")[1])
    cand = {m: V[(m, h)][0] for m in ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"] + (["Гибрид"] if h == 1 else [])}
    best = min(cand, key=cand.get)
    tot += 1
    if best != r["итоговый"]:
        bad += 1
        print("РАСХ первое место", h, r["итоговый"], best)
    print(f"   первое место h{h}: мой {best} ({cand[best]:.4f}), таблица {r['итоговый']}")
print("3.5: ячеек", tot, "расхождений", bad, "; n/бумаг:", sorted({(v[1], v[2]) for v in V.values()}))

tot = bad = 0
t3 = pd.read_csv(TAB / "TAB_ITOG_3.3.csv")
for _, r in t3.iterrows():
    s, c = r["строка"], r["столбец"]
    if "преимущество" in c:
        h = int(c.split("=")[1].split(":")[0])
        mine = 100 * (V[("HAR-J", h)][0] - V[(s, h)][0]) / V[("HAR-J", h)][0]
        chk("3.3 Δ%", (s, h), num(r["итоговый"]), mine, 0.02)
    else:
        h = int(c.split("=")[1])
        chk("3.3", (s, h), num(r["итоговый"]), V[(s, h)][0])
print("3.3: ячеек", tot, "расхождений", bad)

tot = bad = 0
t4 = pd.read_csv(TAB / "TAB_ITOG_3.4.csv")
for _, r in t4.iterrows():
    s, c = r["строка"], r["столбец"]
    if "Δ к XGBoost" in c:
        h = int(c.split("=")[1].split(":")[0])
        a, b2 = (num(x) for x in str(r["итоговый"]).split(" / "))
        chk("3.4 Δ/XGB", (s, h), a, 100 * (V[(s, h)][0] / V[("XGBoost", h)][0] - 1), 0.06)
        chk("3.4 Δ/HAR", (s, h), b2, 100 * (V[(s, h)][0] / V[("HAR-J", h)][0] - 1), 0.06)
    else:
        h = int(c.split("=")[1].split()[0])
        chk("3.4", (s, h), num(r["итоговый"]), V[(s, h)][0])
print("3.4: ячеек", tot, "расхождений", bad)

tot = bad = 0
t1 = pd.read_csv(TAB / "TAB_ITOG_3.1.csv")
for _, r in t1.iterrows():
    s, h, c = r["столбец"], int(r["строка"].split("=")[1]), r["столбец"]
    if c in ("HAR-J", "GJR-GARCH"):
        chk("3.1", (c, h), num(r["итоговый"]), V[(c, h)][0])
    elif c.startswith("GJR − HAR-J"):
        chk("3.1 абс", h, num(r["итоговый"]), V[("GJR-GARCH", h)][0] - V[("HAR-J", h)][0], 1e-4)
    else:
        chk("3.1 %", h, num(r["итоговый"]), 100 * (V[("GJR-GARCH", h)][0] / V[("HAR-J", h)][0] - 1), 0.02)
print("3.1: ячеек", tot, "расхождений", bad)
