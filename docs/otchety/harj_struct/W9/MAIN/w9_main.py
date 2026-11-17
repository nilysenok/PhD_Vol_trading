"""Координатор, Ж-287 п. 4 по плану W9 (`W9/W9_STAT_PLAN.md`, разд. 4): строки W9-U1n против сохранённых каналов (основной блок — вне `w1_eval`,
`a_eval_tab._row`, p Холма = min(1, 1040·p DM)); Q2 → S2n (тот же расчёт, N 1038 из W8); диагностика D-base d_t = (l_U1n − l_U1) − (l_S2n − l_Q2)
в единицах QLIKE, двусторонний DM NW 8; вклад 24.02.2022, годы. Только чтение сохранённых рядов; сверка со строками `W9/X/EVAL_STATS.csv`."""
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_data as WKD

OUT = sys.argv[1]
H = WKD.ROOT / "data/regen/harj_struct"
P = {"W9-U1n": "W9/X/W9-U1n.parquet", "W9-U1ne": "W9/X/W9-U1ne.parquet", "W8-U1": "W8/U/W8-U1.parquet", "W8-S2n": "W8/S/W8-S2n.parquet",
     "W8-S1c": "W8/S/W8-S1c.parquet", "W6-Q2": "W6/Q/W6-Q2.parquet", "W1-A": "W1/A/W1-A1.parquet", "W4-O1a": "W4/O/W4-O1a.parquet", "S-RCD": "RD/rcd.parquet"}
rk = pd.read_parquet(WFD.RCK)
tp = pd.DatetimeIndex(rk["t_plus"])
F = {k: C.frame(k, H / p, rk)["F"].to_numpy(float) for k, p in P.items()}
F["S-RCK"] = rk["F"].to_numpy(float)
rc = C.real_controls(rk)
F["K2"], F["K3"] = np.asarray(rc["K2"], float), np.asarray(rc["K3"], float)
ls = AT.losses(rk["rv"].to_numpy(float), F)
allm, day = np.ones(len(tp), bool), np.asarray(tp == pd.Timestamp("2022-02-24"))
yr = tp.year.to_numpy()
MAIN = ["W8-U1", "W8-S2n", "W8-S1c"]
rows = []
for h, b, N in [("W9-U1n", b, 1040) for b in MAIN + ["W9-U1ne", "S-RCK", "K2", "K3", "S-RCD", "W1-A", "W4-O1a", "W6-Q2"]] + [("W8-S2n", "W6-Q2", 1038)]:
    r = AT._row("full", "M", "", h, b, ls, tp, allm)
    w = AT._row("wo", "M-0224", "", h, b, ls, tp, ~day)
    d, qb = ls[h] - ls[b], float(ls[b].mean())
    blk = "main" if (h == "W9-U1n" and b in MAIN) else "prior W8" if h == "W8-S2n" else "family/ref"
    rec = dict(block=blk, series=h, base=b, qlike_h=r["qlike_h"], qlike_b=r["qlike_b"], delta_pct=r["delta_pct"], lo90=r["lo90"], hi90=r["hi90"],
               p_dm=r["p_dm"], p_boot=r["p_boot"], N=N, p_adj=min(1.0, N * r["p_dm"]), day_pp=100 * float(d[day].sum()) / len(d) / qb,
               delta_wo_pct=w["delta_pct"], p_dm_wo=w["p_dm"])
    for y in range(2020, 2027):
        m = yr == y
        rec["c%d" % y] = 100 * float(d[m].sum()) / len(d) / qb
        rec["d%d" % y] = 100 * float(d[m].mean()) / float(ls[b][m].mean())
    rows.append(rec)
T = pd.DataFrame(rows)
st = pd.read_csv(WKD.ROOT / "docs/otchety/harj_struct/W9/X/EVAL_STATS.csv", comment="#")
st = st[st["window"] == "M"]
bad = 0
for _, f in st.iterrows():
    m = T[(T["series"] == f["series"]) & (T["base"] == f["base"])]
    if len(m) and (abs(m["delta_pct"].iloc[0] - f["delta_pct"]) > 1e-9 or abs(m["p_dm"].iloc[0] - f["p_dm"]) > 1e-9):
        bad += 1
print("сверка с W9/X/EVAL_STATS: расхождений", bad)
# D-base
dt = (ls["W9-U1n"] - ls["W8-U1"]) - (ls["W8-S2n"] - ls["W6-Q2"])
lag = S.nw_lag(len(dt))
dm = S.dm_nw(np.zeros_like(dt), dt, lag)
dm_wo = S.dm_nw(np.zeros_like(dt[~day]), dt[~day], S.nw_lag(int((~day).sum())))
two = lambda p: min(1.0, 2 * min(p, 1 - p))  # noqa: E731
eff_A = float(ls["W9-U1n"].mean() - ls["W8-U1"].mean())
eff_R = float(ls["W8-S2n"].mean() - ls["W6-Q2"].mean())
D = dict(dbar=float(dt.mean()), eff_over_A=eff_A, eff_over_RCK=eff_R, ident=float(dt.mean()) - (eff_A - eff_R), dm_stat=dm["stat"], p_two=two(dm["p_one"]),
         day=float(dt[day].sum()) / len(dt), dbar_wo=float(dt[~day].mean()), p_two_wo=two(dm_wo["p_one"]),
         **{"y%d" % y: float(dt[yr == y].sum()) / len(dt) for y in range(2018, 2027)})
assert abs(D["ident"]) < 1e-12
assert abs(sum(D["y%d" % y] for y in range(2018, 2027)) - D["dbar"]) < 1e-12
T.to_csv(OUT + "/w9_main.csv", index=False)
pd.DataFrame([D]).to_csv(OUT + "/w9_dbase.csv", index=False)
pd.set_option("display.width", 260)
print(T.round(4).to_string(index=False))
print(pd.Series(D).to_string())
