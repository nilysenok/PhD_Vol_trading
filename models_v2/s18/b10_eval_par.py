"""S-B10-EVAL-1 (Ж-260; `S_B10_SPEC.md`, разд. 1.2, 6.4): параметры и выбор по месяцам пяти рядов Б10. Читает СОХРАНЁННЫЕ `B10/*.parquet`; ничего не обучает и не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на раскрытой истории, не OOS.
Публичное API:
- `params(frames) -> long(variant, kind, item, key, value)`: месяцы (активных, (θ, b) = 0, доля ≠ 0), число месяцев по λ*, c, m, κ (R-ряды) или малый пул (S-B10F), разброс L по перезапускам (spread), квантили θ и b, доля месяцев с b на границе и с max_s |ω_s b_s| ≥ 0,005, доля b_s < 0;
- `sel(frames) -> DataFrame`: по месяцам: variant, refit_B, n_train, c, m, κ, λ*, w_λ, G_λ,b, ω_s, b_s, θ, val_* (S-B10F), spread."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import b10_eval_cfg as C

B_BOUND = 3.0   # границы b ∈ [−3; 3], S_B10_SPEC.md разд. 1.2
THETA, BB =("gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"), ("b_0", "b_1")
QS, EPS, ESS = (0.05, 0.5, 0.95), 1e-9, 0.005
HAS_THETA, HAS_B, R_PROTO = ("S-B10", "S-B10C", "S-B10F"), ("S-B10", "S-B10P", "S-B10S", "S-B10F"), ("S-B10", "S-B10P", "S-B10C", "S-B10S")
SELCOLS = (["variant", "refit_B", "n_train", "c", "m", "kappa", "lam", "w_1e-1", "w_1e-2", "w_1e-3", "om_0", "om_1"] + list(BB) + list(THETA)
           + ["G_%s_b%d" % (k, b) for k in ("1e-1", "1e-2", "1e-3") for b in (1, 2, 3)] + ["val_1e-4", "val_1e-3", "val_1e-2", "spread"])


def _months(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["active"]].groupby("refit_B", sort=True).first().reset_index()


def _row(v, kind, item, key, value) -> dict:
    return dict(variant=v, kind=kind, item=item, key=key, value=value)


def _b(v: str, m: pd.DataFrame, nz: pd.DataFrame) -> list:
    out = [_row(v, "b_q", p, "q%02d" % round(100 * q), float(np.quantile(nz[p], q))) for p in BB for q in QS] if len(nz) else []
    if len(nz):
        om = np.abs(nz[["om_0", "om_1"]].to_numpy(float) * nz[list(BB)].to_numpy(float)).max(axis=1)
        out += [_row(v, "b_share", p, "at_bound ±%g" % B_BOUND, float((np.abs(np.abs(nz[p]) - B_BOUND) < EPS).mean())) for p in BB]
        out += [_row(v, "b_share", p, "negative", float((nz[p] < 0).mean())) for p in BB]
        out += [_row(v, "b_share", "max_s_abs_om_b", "ge_%g" % ESS, float((om >= ESS).mean()))]
    return out


def params(frames: dict) -> pd.DataFrame:
    out = []
    for v in C.B10S:
        m = _months(frames[v])
        nz = m[m["lam"] > 0]
        out += [_row(v, "months", "active", "", len(m)), _row(v, "months", "theta_b_zero", "", int((m["lam"] == 0.0).sum())), _row(v, "months", "share_nonzero", "", len(nz) / len(m))]
        out += [_row(v, "lam", "%g" % lam, "", int((m["lam"] == lam).sum())) for lam in sorted(m["lam"].unique())]
        if v == "S-B10F":
            out += [_row(v, "n_small_pool", "lam_1e-2_below_252", "", int((m["n_train"] < 252).sum()))]
        else:
            kap = m["c"] / m["m"]
            out += [_row(v, "clip", n, "", float(f(x))) for n, x, f in (("c_median", m["c"], np.median), ("c_min", m["c"], np.min), ("c_max", m["c"], np.max), ("m_median", m["m"], np.median), ("kappa_median", kap, np.median))]
        sp = nz["spread"].dropna()
        out += [_row(v, "spread", n, "", float(f(sp))) for n, f in (("median", np.median), ("max", np.max))] if len(sp) else []
        if v in HAS_THETA:
            out += [_row(v, "theta_q", p, "q%02d" % round(100 * q), float(np.quantile(nz[p], q))) for p in THETA for q in QS] if len(nz) else []
        if v in HAS_B:
            out += _b(v, m, nz)
    return pd.DataFrame(out)


def sel(frames: dict) -> pd.DataFrame:
    out = []
    for v in C.B10S:
        t = _months(frames[v])
        t["kappa"], t["variant"] = t["c"] / t["m"], v
        out.append(t.reindex(columns=SELCOLS))
    return pd.concat(out, ignore_index=True)
