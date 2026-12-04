"""Пересчёт узлов 0–6 (и 7 = узел 6 с КЛ1), обе лестницы, четыре окна; сверка с RAZL_M17.csv / RAZL_VKLAD.csv автора.

Запуск: OMP_NUM_THREADS=2 python3 -W ignore docs/plany/xgb/proverki/scripts_razl/vr_run.py
Пишет csv рядом (V_R_M17.csv, V_R_VKLAD.csv, V_R_SVERKA.csv, V_R_KL1.csv).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vr_lib as V  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
AUTH = V.ROOT / "docs/plany/xgb/razl"
WINS = {"dev": "dev", "full": "full", "full строгое": "strict", "2022–2025": "2022-25"}

tp = V.tp_panel()
raw = {n: V.seed_frames(n) for n in range(0, 7)}
for n, fl in raw.items():
    print(n, [len(f) for f in fl], fl[0]["date"].max().date())
cal = {n: [V.kl1(f, tp) for f in fl] for n, fl in raw.items()}

# --- сверка своей КЛ1 с brute-force на одном ряде (узел 6, зерно 42), на 40 датах ---
fr = raw[6][0]
ds = pd.to_datetime(sorted(fr["date"].unique())[::60])
br = V.kl1_brute(fr, tp, ds)
k = V.kl1(fr, tp)
c_fast = (k["f"] / fr["f"]).groupby(fr["date"]).first()
dmax = max(abs(c_fast.loc[d] - br[d]) for d in ds)
print("КЛ1 cumsum vs brute, макс. расхождение множителя:", dmax)
pd.DataFrame({"date": ds, "c_cumsum": [c_fast.loc[d] for d in ds], "c_brute": [br[d] for d in ds]}).to_csv(OUT / "V_R_KL1.csv", index=False)

# --- таблицы потерь: «без КЛ» (rawL) и «КЛ1» (calL), общие ключи по всем 7 узлам ---
rawL = V.loss_table({f"n{n}": raw[n] for n in raw})
calL = V.loss_table({f"n{n}": cal[n] for n in cal})
assert (rawL[["date", "ticker"]].values == calL[["date", "ticker"]].values).all()
print("общих строк (без КЛ):", len(rawL), "максимальная дата:", rawL["date"].max().date())
assert rawL["date"].max() <= V.LAST

rows = []
for wl, w in WINS.items():
    Rw, Cw = V.window(rawL, tp, w), V.window(calL, tp, w)
    for n in range(7):
        rows.append(dict(окно=wl, узел=n, строк=len(Rw), m17_raw=V.m17(Rw, f"n{n}"), m17_kl1=V.m17(Cw, f"n{n}"),
                         d1_raw=V.d1(Rw, f"n{n}"), d1_kl1=V.d1(Cw, f"n{n}")))
M = pd.DataFrame(rows)
M.to_csv(OUT / "V_R_M17.csv", index=False)

vk = []
for wl in WINS:
    s = M[M["окно"] == wl].set_index("узел")
    A_vals = [s.loc[n, "m17_raw"] for n in range(7)] + [s.loc[6, "m17_kl1"]]          # узел 7 = узел 6 с КЛ1
    A = V.ladder(A_vals, list(range(8)))
    B_vals = [s.loc[0, "m17_raw"]] + [s.loc[n, "m17_kl1"] for n in range(7)] + [s.loc[6, "m17_kl1"]]
    B = V.ladder(B_vals, ["0raw", 0, 1, 2, 3, 4, 5, 6, 7][:len(B_vals)])
    for lad, rowsL in (("A", A), ("B", B)):
        for i, (a, b, va, vb, st, sh) in enumerate(rowsL, 1):
            vk.append(dict(лестница=lad, окно=wl, шаг=i, от=a, к=b, m17_от=va, m17_к=vb, вклад=st, доля_пути_pct=sh, строк=int(s.loc[0, "строк"])))
VK = pd.DataFrame(vk)
VK.to_csv(OUT / "V_R_VKLAD.csv", index=False)

# --- сверка с автором ---
am = pd.read_csv(AUTH / "RAZL_M17.csv")
sv = []
for _, r in am.iterrows():
    wl = r["окно"]
    if wl not in WINS:
        continue
    s = M[(M["окно"] == wl) & (M["узел"] == r["узел"])]
    if s.empty:
        continue
    col = "m17_raw" if r["вариант"] == "без КЛ" else ("m17_kl1" if r["вариант"] == "КЛ1" else None)
    if col is None:
        continue
    mine = float(s[col].iloc[0])
    sv.append(dict(окно=wl, узел=r["узел"], вариант=r["вариант"], автор=r["М17 общие"], моё=mine, расх=mine - r["М17 общие"], строк_автор=r["строк общих"], строк_моё=int(s["строк"].iloc[0])))
SV = pd.DataFrame(sv)
SV.to_csv(OUT / "V_R_SVERKA.csv", index=False)
print(SV.assign(a=SV["расх"].abs()).sort_values("a", ascending=False).head(8).to_string())
print("макс |расх| по узлам:", SV["расх"].abs().max(), "строк совпали:", (SV["строк_автор"] == SV["строк_моё"]).all(), "n=", len(SV))

av = pd.read_csv(AUTH / "RAZL_VKLAD.csv")
print(av.columns.tolist())
av["лест"] = av["лестница"].str[0]
cmp = []
for _, r in av.iterrows():
    wl = r["окно"]
    if wl not in WINS:
        continue
    m = VK[(VK["лестница"] == r["лест"]) & (VK["окно"] == wl) & (VK["шаг"] == r["шаг"])]
    cmp.append(dict(лест=r["лест"], окно=wl, шаг=r["шаг"], автор=r["вклад ΔQLIKE"], моё=float(m["вклад"].iloc[0]), расх=float(m["вклад"].iloc[0]) - r["вклад ΔQLIKE"],
                    доля_автор=r["доля полного пути, %"], доля_моя=float(m["доля_пути_pct"].iloc[0])))
CM = pd.DataFrame(cmp)
CM.to_csv(OUT / "V_R_SVERKA_VKLAD.csv", index=False)
print("вклады: n=", len(CM), "макс |расх| вклад:", CM["расх"].abs().max(), "макс |расх| доля:", (CM["доля_автор"] - CM["доля_моя"]).abs().max())
print(VK[VK["окно"].isin(["full"])].to_string())
