"""Q1 шаг 2: 20 строк с наибольшим вкладом в разность М17 (X - st) на h1, с разложением ln-прогноза опоры X по членам регрессии.
Прогноз пересчитывается кодом опоры (`st31_engine.forecast`, только чтение; побитно сверяется с рядом `load_opora`)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_ryad, st31_engine as E, st31_reg as G, st31_ryad
from r02_lib import R, BEST, diff_rows, load
from r06_fit import run

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
H = 1
NAMES = sys.argv[1:] or ["lpeg", "lp62g", "l062k", "lpek"]
P = st25_ryad.load_panel()
PR = G.prep(P)
J = K.j_components(P)
P["rvw"] = PR.R[:, 0]
for k in J.columns:
    P[k] = J[k].to_numpy()
LABELS = ["const", "lnRVd", "lnRVw", "lnRVm", "J0", "J5", "J6", "J8", "J10", "J12", "sn0", "v0"]


def terms(name: str, info: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Для строк (ticker, date) — вклад каждого члена регрессии опоры в ln-прогноз (до границ и замен), и границы."""
    own = E.parse(name)[0]
    out = []
    key = P.set_index(["ticker", "date"]).index
    pos = pd.Series(np.arange(len(P)), index=key)
    for t, d in zip(rows["ticker"], rows["date"]):
        i = int(pos[(t, d)])
        f = info.get((d.year, t))
        if f is None:
            out.append({}); continue
        X, ok = G.design_rows(PR, own, f["floor"], np.array([i]))
        x = X[0].copy()
        v0raw = x[-1] if own != "0" else np.nan
        if f["v0b"] is not None:
            x[-1] = np.clip(x[-1], f["v0b"][0], f["v0b"][1])
        b = np.array(f["coef"])
        c = x * b
        rec = {lab: c[j] for j, lab in enumerate(LABELS[:len(c)])}
        rec.update(z=c.sum(), lo=np.log(f["stats"][0]), hi=np.log(f["stats"][1]) + np.log(G.K_UP) / G.LAM, mean_ln=f["stats"][2], b_J0=b[4], v0_raw=v0raw, n_par=f["n"],
                   min_rv=f["stats"][0], max_rv=f["stats"][1])
        out.append(rec)
    return pd.DataFrame(out, index=rows.index)


for name in NAMES:
    print(f"\n===== {name} против st, h{H}: 20 строк с наибольшим вкладом =====")
    a, b = load(f"T27st_0", H, "T2v"), load(f"T27{name}_0", H, BEST[name])
    m = diff_rows(a, b).sort_values("dc", ascending=False)
    top = m.head(20).copy()
    fr, info = E.forecast(P, name, H, PR)
    ry = st31_ryad.load_opora(name, H)  # сверка пересчёта с рядом
    chk = fr.merge(ry, on=["ticker", "date"], suffixes=("", "_r"))
    assert np.array_equal(chk["opora"].to_numpy(), chk["opora_r"].to_numpy(), equal_nan=True), "пересчёт опоры не совпал с рядом"
    top = top.merge(P[["ticker", "date", "j0", "j5", "j6", "j8", "j10", "j12", "rvw", "tp1"]], on=["ticker", "date"], how="left")
    top = top.merge(ry[["ticker", "date", "repl"]], on=["ticker", "date"], how="left")
    dg = run(P, name, H, "base", PR)
    top = top.merge(dg[["ticker", "date", "why", "z", "lo", "hi", "mean_ln"]], on=["ticker", "date"], how="left", suffixes=("", "_d"))
    tm = terms(name, info, top)
    top = pd.concat([top, tm], axis=1)
    top["ln_f_st"] = np.log(top["f_a"])
    top["ln_f_X"] = np.log(top["f_b"])
    top["Jлаги"] = top[[c for c in ("J5", "J6", "J8", "J10", "J12") if c in top]].sum(axis=1)
    top["lnRV_d"] = top["lnRVd"]
    show = top[["ticker", "date", "tp1", "rv","f_a", "f_b", "j0", "j5", "j6", "j8", "j10", "j12", "J0", "Jлаги", "b_J0", "z", "lo", "hi", "repl", "why", "dc"]].copy()
    show["date"] = show["date"].dt.strftime("%Y-%m-%d")
    show["tp1"] = pd.to_datetime(show["tp1"]).dt.strftime("%m-%d")
    print(show.round(4).to_string(index=False))
    top.to_csv(R / f"top20_h{H}_{name}.csv", index=False)
    full = m.merge(P[["ticker", "date", "j0"]], on=["ticker", "date"], how="left")
    full.to_parquet(R / f"diff_h{H}_{name}.parquet")
