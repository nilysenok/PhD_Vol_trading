"""Пункт 4: переобучение ячеек T12_18gp12 (опора с полом и границами v0 + деревья на 12 отобранных + w0, m0, base_margin): ŷ, s²-обуч, s²-вал против сохранённых (допуск 1e-5).
6 ячеек из п. 2 + 4 других + 2 ячейки T12_18g12 (контроль моего кода без пола). Отбор признаков берётся из МОЕГО пересчёта total_gain T6_5a якоря Y−1 (моделей переобучается 17 штук на ячейку).
Чувствительность на 6 ячейках: без границ v0 / без пола / 25 входов (23 + w0, m0) — на сколько меняется ŷ первого года (должно отличаться от сохранённого, иначе проверка не различает).
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p4_refit.py -> V18_REFIT.csv"""
import numpy as np, pandas as pd
from lib18 import *

CELLS_ = [("T12_18gp12", "AFLT", 1, 2017), ("T12_18gp12", "LSRG", 1, 2019), ("T12_18gp12", "IRAO", 5, 2022), ("T12_18gp12", "SBER", 22, 2025), ("T12_18gp12", "LSRG", 22, 2022), ("T12_18gp12", "IRAO", 1, 2025),
          ("T12_18gp12", "SBER", 1, 2022), ("T12_18gp12", "MOEX", 5, 2019), ("T12_18gp12", "PHOR", 22, 2025), ("T12_18gp12", "VTBR", 1, 2025),
          ("T12_18g12", "LSRG", 1, 2019), ("T12_18g12", "SBER", 22, 2025)]
G34 = setka()
df = panel()
_gain_cache = {}


def sel_for(h, Y):
    if Y == FIRST:
        return list(OWN23)
    if (h, Y) not in _gain_cache:
        _gain_cache[(h, Y)] = select12({t: gain_model(df, t, h, Y - 1, G34)[0] for t in TK})[0]
    return _gain_cache[(h, Y)]


rows = []
for st, t, h, Y in CELLS_:
    q, js = stored(st, t, h, Y)
    cols = tree_cols(sel_for(h, Y))
    assert cols == js["cols"], (cols, js["cols"])
    fl = st == "T12_18gp12"
    r = refit18(df, t, h, Y, G34, js["point"], js["n_estimators"], cols, floor_on=fl)
    assert (r["d"].loc[r["te"], "date"].to_numpy() == pd.to_datetime(q["date"]).to_numpy()).all() and len(q) == int(r["te"].sum())
    dy = float(np.abs(r["yhat"] - q["yhat"].to_numpy(float)).max())
    rec = dict(stage=st, ticker=t, h=h, Y=Y, point=js["point"], n=js["n_estimators"], n_cols=len(cols), n_test=len(q), d_yhat=dy, d_s2tr=abs(r["s2_tr"] - js["s2_tr"]), d_s2val=abs(r["s2_val"] - js["s2_val"]),
               d_rv=float(np.abs(r["rv"][r["te"]] - q["rv"].to_numpy(float)).max()), d_y=float(np.abs(r["y"][r["te"]] - q["y"].to_numpy(float)).max()),
               d_coef_fin=float(np.abs(r["out"]["fin"]["coef"] - np.array(js["har_final"])).max()), n_clip_te=r["n_clip_te"], n_clip_va=r["n_clip_va"])
    rec["ok_1e5"] = int(dy < 1e-5 and rec["d_s2tr"] < 1e-5 and rec["d_s2val"] < 1e-5)
    if st == "T12_18gp12" and (t, h, Y) in {(c[1], c[2], c[3]) for c in CELLS_[:6]}:
        for nm, kw, cc in (("bez_granic", dict(clip_on=False), cols), ("bez_pola", dict(floor_on=False), cols), ("25_vhodov", {}, list(OWN23) + TREE_EXTRA)):
            ra = refit18(df, t, h, Y, G34, js["point"], js["n_estimators"], cc, **kw)
            rec[f"alt_{nm}_max_dyhat"] = float(np.abs(ra["yhat"] - q["yhat"].to_numpy(float)).max())
            rec[f"alt_{nm}_d_s2tr"] = abs(ra["s2_tr"] - js["s2_tr"])
    rows.append(rec)
    print(rec, flush=True)
R_ = pd.DataFrame(rows)
R_.to_csv("V18_REFIT.csv", index=False)
print("ячеек", len(R_), "; в допуске 1e-5:", int(R_["ok_1e5"].sum()), "; max |dŷ|", R_["d_yhat"].max(), "; max |d s2_tr|", R_["d_s2tr"].max(), "; max |d s2_val|", R_["d_s2val"].max(),
      "; max |d rv|, |d y|:", R_["d_rv"].max(), R_["d_y"].max())
print("чувствительность (мин. по 6 ячейкам max|dŷ|):", {c: float(R_[c].min()) for c in R_.columns if c.startswith("alt_") and c.endswith("dyhat")},
      "; без границ v0: ячейки, где n_clip_te > 0:", int((R_.loc[:5, "n_clip_te"] > 0).sum()))
