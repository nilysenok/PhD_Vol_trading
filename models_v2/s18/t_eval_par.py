"""S-T-EVAL (Ж-262; `S_T_SPEC.md`, разд. 9.5, 9.6): параметры и выбор по месяцам пяти рядов N1.6, диагностика (эффект при замороженном π и реакция слоя, ln(C_T/C_R), число лаговых нулей и z_L-границ).
Читает СОХРАНЁННЫЕ `T/*.parquet`, `R/rck.parquet`, `T/feat_t.parquet`; ничего не обучает и не пишет. Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на раскрытой истории, не OOS.
Публичное API:
- `FORM` — ряд → форма (T / T0 / DT), `PNAMES` — имена параметров ряда в parquet; `NOTE` — отметка W.G6 (б) (δ̂ не восстанавливаются на синтетике; вклад читается контрастами F) — первая строка PARAMS.
- `params(inp) -> long(variant, kind, item, key, value)`: месяцы (активных, λ* = 0, доля δ ≠ 0), число месяцев по λ*, c, m, κ, ‖δ‖₀ (min / медиана / max), доля месяцев на границе, квантили параметров (месяцы λ* > 0),
  разложение Δ к S-RCK на замороженный π (F_fr) и реакцию слоя, квантили ln(C_T/C_R) на активных датах, число лаговых нулей и z_L-границ на D_M.
- `sel(frames) -> DataFrame`: по месяцам: variant, refit_R, n_train, c, m, κ, λ*, w_λ, G_λ,b, p0, p1 (δ0, δ1; θ0, θ1 у S-RCDT)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import r_eval_par as RP
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18 import t_model as TM

FORM = {"S-RCKT": "T", "S-RCKTp": "T", "S-RCKTs": "T", "S-RCKT0": "T0", "S-RCDT": "DT"}
PNAMES = {k: ("theta0", "theta1") if f == "DT" else ("delta0", "delta1") for k, f in FORM.items()}
NOTE = "W.G6 (б) красный — диагностика: δ̂ не восстанавливаются на синтетике; вклад читается контрастами F"
QS, EPS, LN_EPS = (0.01, 0.05, 0.5, 0.95, 0.99), 1e-9, 1e-3
SELCOLS = ["variant", "refit_R", "n_train", "c", "m", "kappa", "lam", "w_1e-1", "w_1e-2", "w_1e-3"] + ["G_%s_b%d" % (k, b) for k in ("1e-1", "1e-2", "1e-3") for b in (1, 2, 3)] + ["p0", "p1"]
_row, _months = RP._row, RP._months


def _theta(v: str, nz: pd.DataFrame) -> list:
    names, out = PNAMES[v][:TM.NP[FORM[v]]], []
    if len(nz):
        l0 = (np.abs(nz[list(names)].to_numpy(float)) > 0).sum(axis=1)
        out += [_row(v, "l0", n, "", float(f(l0))) for n, f in (("min", np.min), ("median", np.median), ("max", np.max))]
        for p, (lo, hi) in zip(names, TM.bounds(FORM[v])):
            at = (np.abs(nz[p] - lo) < EPS) | (np.abs(nz[p] - hi) < EPS)
            out += [_row(v, "at_bound", p, "[%g; %g]" % (lo, hi), float(at.mean()))] + [_row(v, "param_q", p, "q%02d" % round(100 * q), float(np.quantile(nz[p], q))) for q in (0.05, 0.5, 0.95)]
    return out


def _months_rows(v: str, df: pd.DataFrame) -> list:
    m = _months(df)
    nz = m[m["lam"] > 0]
    kap = m["c"] / m["m"]
    out = [_row(v, "months", "active", "", len(m)), _row(v, "months", "theta_zero", "", int((m["lam"] == 0.0).sum())), _row(v, "months", "share_theta_nonzero", "", len(nz) / len(m))]
    out += [_row(v, "lam", "%g" % lam, "", int((m["lam"] == lam).sum())) for lam in sorted(m["lam"].unique())]
    out += [_row(v, "clip", n, "", float(f(x))) for n, x, f in (("c_median", m["c"], np.median), ("c_min", m["c"], np.min), ("c_max", m["c"], np.max), ("m_median", m["m"], np.median), ("kappa_median", kap, np.median))]
    return out + _theta(v, nz)


def _dp(ls_h, ls_b) -> float:
    return 100.0 * float(ls_h.sum() - ls_b.sum()) / float(ls_b.sum())


def _frozen(inp: dict, v: str) -> list:
    rv, fr = inp["rv"], {k: inp["frames"][k]["F_fr"].to_numpy(float) for k in (v, "S-RCK")}
    ql = {k: S.Q.ql(rv, f) for k, f in fr.items()}
    tot = _dp(S.Q.ql(rv, inp["F"][v]), S.Q.ql(rv, inp["F"]["S-RCK"]))
    frozen = _dp(ql[v], ql["S-RCK"])
    return [_row(v, "decomp_vs_RCK", "total", "", tot), _row(v, "decomp_vs_RCK", "frozen_pi", "", frozen), _row(v, "decomp_vs_RCK", "layer_reaction", "", tot - frozen)]


def _lnratio(inp: dict, v: str) -> list:
    act = np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM))
    r = np.log(inp["frames"][v]["C"].to_numpy(float) / inp["frames"]["S-RCK"]["C"].to_numpy(float))[act]
    return [_row(v, "lnratio", "n_active_dates", "", int(act.sum()))] + [_row(v, "lnratio", "q", "q%02d" % round(100 * q), float(np.quantile(r, q))) for q in QS] + [_row(v, "lnratio", "share_abs_gt_1e-3", "", float((np.abs(r) > LN_EPS).mean()))]


def _feat(inp: dict) -> list:
    f = pd.read_parquet(C.FEAT_T)
    f = f[f.index.isin(inp["d"])]
    return [_row("feat", "zL", "n_dates_D_M", "", len(f)), _row("feat", "zL", "n_lag0_D_M", "", int(f["n_lag0"].sum())), _row("feat", "zL", "n_floor_D_M", "", int(f["n_floor"].sum()))]


def params(inp: dict) -> pd.DataFrame:
    out = [_row("all", "note", "W.G6(b)", NOTE, np.nan)]
    for v in FORM:
        out += _months_rows(v, inp["frames"][v]) + _frozen(inp, v) + _lnratio(inp, v)
    return pd.DataFrame(out + _feat(inp))


def sel(frames: dict) -> pd.DataFrame:
    out = []
    for v in FORM:
        t = _months(frames[v]).copy()
        t["kappa"], t["variant"] = t["c"] / t["m"], v
        t["p0"], t["p1"] = t[PNAMES[v][0]], t[PNAMES[v][1]]
        out.append(t.reindex(columns=SELCOLS))
    return pd.concat([x for x in out if len(x)], ignore_index=True)
