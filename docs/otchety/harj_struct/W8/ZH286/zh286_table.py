"""Координатор, Ж-286: единая таблица 11 рядов W8 против Q1, Q2, W1-A, A/K 50/50, S-RCK, S-RCD, XGBoost, LightGBM; годы и вклад 24.02.2022
для основных рядов. Только чтение сохранённых рядов; статистика — те же функции оценщика (`a_eval_tab._row`: DM NW односторонний, бутстрап B 10 000,
блок 20, seed 0). Поправка — Бонферрони min(1, N·p), N = 1038 из `S.W8.*.registered` (верхняя граница Холма программы; у строк семейства оценщика
Холм N 1038 — сверка с EVAL_STATS)."""
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_data as WKD

OUT = sys.argv[1]
H = WKD.ROOT / "data/regen/harj_struct"
W8 = {"W8-S1n": "S", "W8-S1c": "S", "W8-S2n": "S", "W8-S1ne": "S", "W8-T1": "T", "W8-T1d": "T", "W8-T1e": "T",
      "W8-U1": "U", "W8-U1c": "U", "W8-U1t": "U", "W8-U1e": "U"}
SAVED = {"W6-Q1": H / "W6/Q/W6-Q1.parquet", "W6-Q2": H / "W6/Q/W6-Q2.parquet", "W1-A": H / "W1/A/W1-A1.parquet",
         "W4-O1a": H / "W4/O/W4-O1a.parquet", "S-RCD": H / "RD/rcd.parquet"}
BASES = ["W6-Q1", "W6-Q2", "W1-A", "W4-O1a", "S-RCK", "S-RCD", "K2", "K3"]
OWN = {"W8-S1n": "W6-Q1", "W8-S1c": "W6-Q1", "W8-S2n": "W6-Q2", "W8-T1": "W6-Q2", "W8-U1": "W1-A"}
N = 1038

rk = pd.read_parquet(WFD.RCK)
tp = pd.DatetimeIndex(rk["t_plus"])
paths = {**SAVED, **{k: H / "W8" / t / (k + ".parquet") for k, t in W8.items()}}
F = {k: C.frame(k, p, rk)["F"].to_numpy(float) for k, p in paths.items()}
F["S-RCK"] = rk["F"].to_numpy(float)
rc = C.real_controls(rk)
F["K2"], F["K3"] = np.asarray(rc["K2"], float), np.asarray(rc["K3"], float)
rv = rk["rv"].to_numpy(float)
ls = AT.losses(rv, F)
allm = np.ones(len(tp), bool)
day = tp == pd.Timestamp("2022-02-24")
assert day.sum() == 1

rows = []
for h in W8:
    for b in BASES:
        r = AT._row("full", "M", "", h, b, ls, tp, allm)
        rows.append(dict(series=h, base=b, qlike_h=r["qlike_h"], qlike_b=r["qlike_b"], delta_pct=r["delta_pct"], lo90=r["lo90"], hi90=r["hi90"],
                         p_dm=r["p_dm"], p_boot=r["p_boot"], p_bonf=min(1.0, N * r["p_dm"])))
T = pd.DataFrame(rows)
T.to_csv(OUT + "/zh286_all.csv", index=False)

# сверка с EVAL_STATS оценщика (строки, которые там есть)
bad = 0
for t in "STU":
    st = pd.read_csv(WKD.ROOT / ("docs/otchety/harj_struct/W8/%s/EVAL_STATS.csv" % t), comment="#")
    st = st[st["window"] == "M"]
    for _, f in st.iterrows():
        m = T[(T["series"] == f["series"]) & (T["base"] == f["base"])]
        if len(m) and abs(float(m["delta_pct"].iloc[0]) - float(f["delta_pct"])) > 1e-9 or len(m) and abs(float(m["p_dm"].iloc[0]) - float(f["p_dm"])) > 1e-9:
            bad += 1
print("сверка с EVAL_STATS: расхождений", bad)

# годы и 24.02.2022 для основных рядов
Q = {k: float(v.mean()) for k, v in ls.items()}
yr = tp.year.to_numpy()
per = [(str(y), yr == y) for y in range(2018, 2027)]
rows = []
for h in OWN:
    for b in (OWN[h], "K2", "K3"):
        d = ls[h] - ls[b]
        rec = dict(series=h, base=b, delta_pct=100 * d.mean() / Q[b], day_pp=100 * d[day].sum() / len(d) / Q[b])
        rec["delta_wo_day_pct"] = 100 * d[~day].mean() / ls[b][~day].mean()
        for y, m in per:
            rec["c" + y] = 100 * d[m].sum() / len(d) / Q[b]
            rec["d" + y] = 100 * d[m].mean() / ls[b][m].mean()
        rows.append(rec)
Y = pd.DataFrame(rows)
Y.to_csv(OUT + "/zh286_years.csv", index=False)
pd.set_option("display.width", 250)
print(T.assign(**{c: T[c].round(4) for c in ("delta_pct", "lo90", "hi90", "p_dm", "p_boot", "p_bonf")}).to_string(index=False))
print(Y.round(3).to_string(index=False))
