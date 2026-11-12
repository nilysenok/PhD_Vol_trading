"""S-B10-EVAL-2 (Ж-260; `S_B10_SPEC.md`, разд. 6.3–6.4): устойчивость по месяцам и перезапускам, справочная корреляция по обратной матрице Гессе. Только чтение рядов и перезапусков.
Публичное API: `month_table(d, rs, var) -> DataFrame` (по активным месяцам: λ*, b̂, θ̂, ω, c, m, сдвиг C, перезапуски), `summary(mt) -> dict` (доли и медианы разд. 6.3–6.4),
`cluster_count(X, tol)`, `hess_corr(cx, d, a, b) -> (corr_b0, corr_b1, max|grad|)` (месяц позиции a, ряд S-B10)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: потоки torch до lightgbm / xgboost, класс № 152)

import numpy as np
import pandas as pd

from models_v2.s18 import b10_comp_m as M
from models_v2.s18 import b10_model as BM
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL

TN, BN = list(CM.NAMES["CK"]), list(BM.NAMES_B)
DIST_TOL = 0.01      # решения перезапусков в пределах 0,01 по max |Δ(θ, b)| — одно решение (определение «различных решений», разд. 6.4)


def cluster_count(X, tol: float = DIST_TOL) -> int:
    reps = []
    for x in np.asarray(X, float):
        if all(np.abs(x - r).max() > tol for r in reps):
            reps.append(x)
    return len(reps)


def month_table(d: pd.DataFrame, rs: pd.DataFrame, var: str) -> pd.DataFrame:
    """Строка на активный месяц (по `refit_B`): параметры, ω, c, m, w, сдвиг C (медиана |ln C − ln cfg8| по дням месяца) и статистика перезапусков главного набора."""
    r, rows = rs[(rs["var"] == var) & (rs["set"] == "main") & (rs["r"] >= 0)], []
    dd = d.assign(dlc=np.abs(np.log(d["C"]) - np.log(d["cfg8"])))
    for k, g in dd[dd["active"]].groupby("refit_B", sort=True):
        f, row = g.iloc[0], dict(refit_B=pd.Timestamp(k).date().isoformat(), days=len(g))
        row.update({c: float(f[c]) for c in ["lam", "om_0", "om_1", "c", "m", "spread", "n_train"] + TN + BN + [c for c in d.columns if c.startswith("w_")]})
        row["dlnC_med"], row["om_b_max"] = float(g["dlc"].median()), max(abs(row["om_0"] * row["b_0"]), abs(row["om_1"] * row["b_1"]))
        t = r[r["refit_B"] == k]
        near = t[t["L"] <= t["L"].min() + M.TH["l_tol"]] if len(t) else t
        row.update(n_runs=len(t), n_near=len(near), n_distinct=cluster_count(near[TN + BN]) if len(near) else 0,
                   b_ptp_near=float(np.ptp(near[BN].to_numpy(float), axis=0).max()) if len(near) else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def summary(mt: pd.DataFrame) -> dict:
    """Доли и медианы: b̂ ≠ 0 (max_s |ω_s b̂_s| ≥ 0,005), θ̂ ≠ 0 (медиана |ln C − ln C⁰| ≥ 0,005), расхождение перезапусков по b > 0,5, знак медианы b̂_s в месяцах λ* > 0, |Δb̂|."""
    n, pos = len(mt), mt[mt["lam"] > 0]
    out = dict(n_months=float(n), n_lam_pos=float(len(pos)), share_lam_pos=len(pos) / n,
               share_b_nonzero=float((mt["om_b_max"] >= M.TH["eps_b"]).mean()), share_theta_nonzero=float((mt["dlnC_med"] >= M.TH["eps_theta"]).mean()),
               div_share=float((mt["b_ptp_near"] > M.TH["b_div"]).sum() / n), n_distinct_max=float(mt["n_distinct"].max()))
    for s in (0, 1):
        b = pos["b_%d" % s].to_numpy(float)
        med = float(np.median(b)) if len(b) else float("nan")
        out.update({"b_med_%d" % s: med, "share_b_neg_%d" % s: float((b < 0).mean()) if len(b) else float("nan"),
                    "sign_hold_%d" % s: float((np.sign(b) == np.sign(med)).mean()) if len(b) else float("nan"),
                    "mean_abs_db_%d" % s: float(np.abs(np.diff(mt["b_%d" % s].to_numpy(float))).mean()) if n > 1 else float("nan")})
    return out


def hess_corr(cx, d: pd.DataFrame, a: int) -> tuple:
    """Справочно (разд. 6.3): корреляция b̂_s с направлением уровня C (θ_c0 + θ_p0) по обратной матрице Гессе потери L_R в финальной точке месяца позиции a (только свободные параметры:
    не на границе); состояние — слои над выпущенным префиксом, как в обучении. Возвращает (corr_b0, corr_b1, max |градиент| по свободным параметрам)."""
    nan, row = float("nan"), d.iloc[a]
    v0 = np.r_[row[TN].to_numpy(float), row[BN].to_numpy(float)]
    if not row["lam"] > 0:
        return nan, nan, nan
    c0, s = cx.x["C"].to_numpy(float), cx.x["s"].to_numpy(int)
    lv = BW.lv_of(cx, c0, a, d["C"].to_numpy(float), d[BN].to_numpy(float))
    V = BM.view(cx.D, lv, RL.pool_of("CK", cx.D, cx.x, a), s, c0)
    f = lambda z: BM.loss(z, V, "joint", float(row["lam"]), float(row["c"]), float(row["m"]), "R", (float(row["om_0"]), float(row["om_1"])))
    v = torch.as_tensor(v0).clone().requires_grad_(True)
    f(v).backward()
    H = torch.autograd.functional.hessian(f, torch.as_tensor(v0)).numpy()
    lo, hi = np.array([b[0] for b in BM.bounds("joint")]), np.array([b[1] for b in BM.bounds("joint")])
    free = (v0 > lo + 1e-6) & (v0 < hi - 1e-6)
    g = float(np.abs(v.grad.numpy()[free]).max()) if free.any() else nan
    if not (free[2] and free[3]):
        return nan, nan, g
    idx, u = np.flatnonzero(free), np.zeros(int(free.sum()))
    u[[list(idx).index(2), list(idx).index(3)]] = 1.0
    S = np.linalg.pinv(H[np.ix_(idx, idx)])
    out = []
    for k in (6, 7):
        if not free[k]:
            out.append(nan)
            continue
        j = list(idx).index(k)
        den = float(np.sqrt(S[j, j] * (u @ S @ u)))
        out.append(float(S[j] @ u / den) if den > 0 and np.isfinite(den) else nan)
    return out[0], out[1], g
