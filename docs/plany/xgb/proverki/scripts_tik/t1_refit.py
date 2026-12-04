"""Пункты 1 и 4: переобучение 6 ячеек Т3а и сверка с записанным (json/parquet ячеек). Запуск: OMP_NUM_THREADS=1 python3 t1_refit.py"""
import json
import numpy as np, pandas as pd
from vt_lib import *

SET = R / "docs/plany/xgb/tik/SETKA.csv"
CELL = [("AFLT", 1, 2017), ("IRAO", 22, 2017), ("SBER", 5, 2019), ("MTSS", 1, 2019), ("LKOH", 22, 2021), ("NVTK", 5, 2021)]
grid = setka(SET)
df = panel(OWN23)
rows = []
for tk, h, Y in CELL:
    o = refit(df, OWN23, h, Y, grid, tk)
    js = json.loads((CELLS / "T3a" / f"{tk}_h{h}_{Y}.json").read_text())
    pq = pd.read_parquet(CELLS / "T3a" / f"{tk}_h{h}_{Y}.parquet")
    tr, va, fi, te = o["masks"]
    d = o["d"]
    tp = d[f"tp{h}"]
    assert (d["ticker"] == tk).all()
    cur = {(i, n): q for i, n, q in js["qlike_val"]}
    dq = max(abs(cur[(i, n)] - q) for i, n, q in o["curve"])
    ok = len(pq) == len(o["yhat"])
    dy = float(np.max(np.abs(pq["yhat"].to_numpy(float) - o["yhat"]))) if ok else float("nan")
    same_dates = bool((pd.to_datetime(pq["date"]).to_numpy() == o["dates"]).all()) if ok else False
    rows.append(dict(cell=f"{tk}_h{h}_{Y}", n_tune=o["n_tr"], n_tune_rec=js["n_train_tune"], n_val=o["n_va"], n_val_rec=js["n_val"],
                     n_fin=o["n_fin"], n_fin_rec=js["n_train_final"], n_te=o["n_te"], n_te_rec=js["n_test"],
                     point=o["point"], point_rec=js["point"], n_est=o["n"], n_est_rec=js["n_estimators"],
                     max_dq40=dq, max_dyhat=dy, dates_same=same_dates,
                     leak_fin=int((tp[fi] >= j1(Y)).sum()), leak_tune=int((tp[tr] >= j1(Y - 1)).sum()), leak_val=int((tp[va] >= j1(Y)).sum()),
                     s2_tr=o["s2_tr"], s2_tr_rec=js["s2_tr"], s2_val=o["s2_val"], s2_val_rec=js["s2_val"],
                     ds2_tr=abs(o["s2_tr"] - js["s2_tr"]), ds2_val=abs(o["s2_val"] - js["s2_val"]),
                     max_tp_val=str(tp[va].max().date()), max_tp_fin=str(tp[fi].max().date()),
                     yhat_dtype=str(pq["yhat"].dtype)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("VT_REFIT.csv", index=False)
