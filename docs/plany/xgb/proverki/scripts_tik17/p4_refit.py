"""Пункт 4: переобучение ячеек T12_17o (опора + деревья на 25 входах, base_margin): ŷ, s²-обуч, s²-вал против сохранённых (допуск 1e-5); 6 ячеек из п. 2 + 4 дополнительные (+ 2 ячейки T12_16s для контроля моего кода).
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p4_refit.py -> V17_REFIT.csv"""
import numpy as np, pandas as pd
from lib17 import *

CELLS_ = [("T12_17o", "AFLT", 1, 2017), ("T12_17o", "LSRG", 1, 2019), ("T12_17o", "SBER", 5, 2022), ("T12_17o", "LSRG", 5, 2025), ("T12_17o", "MTLR", 22, 2019), ("T12_17o", "VTBR", 22, 2025),
          ("T12_17o", "MOEX", 1, 2019), ("T12_17o", "PHOR", 1, 2025), ("T12_17o", "NVTK", 5, 2022), ("T12_17o", "TATN", 22, 2025),
          ("T12_16s", "SBER", 1, 2022), ("T12_16s", "LSRG", 1, 2019)]
G34 = setka()
df = panel()
rows = []
for st, t, h, Y in CELLS_:
    q, js = stored(st, t, h, Y)
    r = refit_cell(df, t, h, Y, G34, js["point"], js["n_estimators"], VAR[st])
    assert (r["d"].loc[r["te"], "date"].to_numpy() == pd.to_datetime(q["date"]).to_numpy()).all() and len(q) == int(r["te"].sum())
    dy = float(np.abs(r["yhat"] - q["yhat"].to_numpy(float)).max())
    f_mine, f_auth = np.exp(r["yhat"] + 0.25 * r["s2_tr"]), np.exp(q["yhat"].to_numpy(float) + 0.25 * js["s2_tr"])
    rows.append(dict(stage=st, ticker=t, h=h, Y=Y, point=js["point"], n=js["n_estimators"], n_test=len(q), d_yhat=dy, d_s2tr=abs(r["s2_tr"] - js["s2_tr"]),
                     d_s2val=abs(r["s2_val"] - js["s2_val"]), d_T2p_rel=float(np.abs(f_mine - f_auth).max() / np.abs(f_auth).max()),
                     d_rv=float(np.abs(r["rv"][r["te"]] - q["rv"].to_numpy(float)).max()), d_y=float(np.abs(r["y"][r["te"]] - q["y"].to_numpy(float)).max()),
                     ok_1e5=int(dy < 1e-5 and abs(r["s2_tr"] - js["s2_tr"]) < 1e-5 and abs(r["s2_val"] - js["s2_val"]) < 1e-5)))
    print(rows[-1], flush=True)
R_ = pd.DataFrame(rows)
R_.to_csv("V17_REFIT.csv", index=False)
print("ячеек", len(R_), "; в допуске 1e-5:", int(R_["ok_1e5"].sum()), "; max |dŷ|", R_["d_yhat"].max(), "; max |d s2_tr|", R_["d_s2tr"].max(), "; max |d s2_val|", R_["d_s2val"].max())
