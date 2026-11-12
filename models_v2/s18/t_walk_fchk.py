"""W.G4 (`t_walk --check`): состав и самосогласованность выхода одного ряда `T/<var>.parquet`. Только чтение."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM
from models_v2.s18 import t_walk as TW

ACT = ("2020-08-03", 75)


def check_file(var: str, df: pd.DataFrame, x) -> list:
    rck, form = TW.base_inputs()[3], TM.SRC[var][0]
    dn, lim = ("theta0", "theta1") if form == "DT" else ("delta0", "delta1"), (3.0 if form == "DT" else 1.0)
    bad, act = [], df[df["active"]]
    same = {k: np.array_equal(df[k].to_numpy(), rck[k].to_numpy()) for k in ("d", "t_plus", "rv", "cfg8")}
    th = df[list(CM.NAMES["CK"])].to_numpy()
    ok = len(df) == 2198 and all(same.values()) and np.array_equal(th, rck[list(CM.NAMES["CK"])].to_numpy())
    ok = ok and act["refit_R"].nunique() == ACT[1] and str(pd.Timestamp(act["refit_R"].min()).date()) == ACT[0]
    ok = ok and set(act["lam"].unique()) <= {0.0, *RL.GRID} and df.loc[~df["active"], "lam"].isna().all()
    ok = ok and np.isfinite(df[["F", "X1_R", "C"]].to_numpy()).all() and (df[["F", "X1_R", "C"]] > 0).all().all()
    ok = ok and (df[list(dn)].abs().to_numpy() <= lim).all()
    zero = (~df["active"].to_numpy()) | (df["lam"].to_numpy() == 0.0)
    ok = ok and np.array_equal(df["C"].to_numpy()[zero], rck["C"].to_numpy()[zero])
    print("%s: строк %d, активных месяцев %d (с %s), λ* %s, d/t_plus/rv/cfg8 = rck: %s: %s" % (var, len(df), act["refit_R"].nunique(), pd.Timestamp(act["refit_R"].min()).date(), sorted(set(act["lam"])), same, "ok" if ok else "FAIL"))
    bad += ["%s: состав выхода" % var] * (not ok)
    xd, x0 = pd.DatetimeIndex(x["d"]), df["rv"].to_numpy() / rck["F_fr"].to_numpy(float)
    for r0, g in act.groupby("refit_R"):
        r, a = g.iloc[0], int(xd.get_loc(pd.Timestamp(r0)))
        G = {lam: [r["G_%s_b%d" % (k, b)] for b in (1, 2, 3)] for lam, k in zip(RW.LAMS, RW.LK)}
        lam, w = RW.decide(G, "blocks")
        c, m = RL.clip_stats(x0, RL.pool_of("CK", None, x, a))
        bad += ["%s %s: λ*/w не по правилу" % (var, r0.date())] * (lam != r["lam"] or tuple(w[k] for k in RW.LAMS) != tuple(r["w_" + k] for k in RW.LK))
        bad += ["%s %s: δ ≡ 0 ⇔ λ* = 0 нарушено" % (var, r0.date())] * (bool((g[list(dn)].to_numpy() == 0).all()) != (r["lam"] == 0.0))
        bad += ["%s %s: c, m ≠ clip_stats по P" % (var, r0.date())] * (not (np.isclose(c, r["c"], rtol=1e-12, atol=0) and np.isclose(m, r["m"], rtol=1e-12, atol=0)))
    return bad
