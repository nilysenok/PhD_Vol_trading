"""AB, Т-А1: обязательные мутанты CARD разд. 9 — группа «оценка» (и контроли в границах ядра): градиент мимо обрезки, пределы сняты, λ_L 0 / 0,5, ω от (â, b̂) / без нулей / по RV, включение по |P|,
«закрыто + 1», пара пула по текущему месяцу (№ 146), старты не Б10, FTOL по умолчанию (№ 201), ничья → больший r, отказ при KKT снят, c без пределов / c ≥ 0, AB-c на всех строках.
Копии `dab_core.py` в scratchpad `ta1/mut/`; сценарии — `test_s18_dab_core_fit.py`, `s18_dab_helpers.py`."""
from __future__ import annotations

import sys

import pytest
import s18_dab_helpers as H
from test_s18_dab_core_fit import (scen_bounds, scen_kkt, scen_nonstationary, scen_om_independent_of_y, scen_omega_zero, scen_opts, scen_refuse, scen_starts,
                                   scen_tie)

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

DC = 'dc = np.where(hR > hT.max(), w["gT"][hT.argmax()], np.where(hR < hT.min(), w["gT"][hT.argmin()], w["gR"]))'
SW = 'dc = np.where(hR > hT.max(), w["gT"][hT.argmin()], np.where(hR < hT.min(), w["gT"][hT.argmax()], w["gR"]))'
DM = 'der[d["okR"]] = np.clip(d["kR"], d["kT"].min(), d["kT"].max()) - _sm(hT) @ d["kT"]'
GR = 'np.mean((1.0 - np.exp(u))[:, None] * G, axis=0) + 2.0 * LAM_L * w ** 2 * x'
BJ = '"j": ((-1.0, 1.0), (-1.0, 1.0)), "a": ((-1.0, 1.0),), "b": ((-1.0, 1.0),)'
LAM = "LAM_L, MIN_POOL, SD_START = 0.25,"
CONST = "MAXITER, FTOL, GTOL, RESTARTS, TIE, TOL_KKT, DH = 500, 0.0, 1e-12, 4, 1e-12, 1e-8, 1e-9"
OM = "float(np.sqrt(np.mean(dF[:, 0] ** 2))), float(np.sqrt(np.mean(dF[:, 1] ** 2)))"
OMNZ = "float(np.sqrt(np.sum(dF[:, 0] ** 2) / max(1, int((dF[:, 0] != 0).sum())))), float(np.sqrt(np.sum(dF[:, 1] ** 2) / max(1, int((dF[:, 1] != 0).sum()))))"
OWN = "lw, dw = ln_w(mo, a)"
LATEST = 'lw, dw = ln_w(dict(mo, W=dict(mo["W"], th=Ms[int(np.unique(c["mon"][P[c["inf"][P]]]).max())]["W"]["th"])), a)'
REFUSE = '    if not ok:\n        raise SystemExit("AB fit'


def const(**kw):
    vals = dict(MAXITER=500, FTOL=0.0, GTOL=1e-12, RESTARTS=4, TIE=1e-12, TOL_KKT=1e-8, DH=1e-9)
    vals.update(kw)
    return [(CONST, "MAXITER, FTOL, GTOL, RESTARTS, TIE, TOL_KKT, DH = %r, %r, %r, %r, %r, %r, %r" % tuple(vals[k] for k in ("MAXITER", "FTOL", "GTOL", "RESTARTS", "TIE", "TOL_KKT", "DH")))]


MUT = {
    # градиент и цель
    "grad_ignores_clipping_w": ([(DC, "dc = w[\"gR\"]")], H.scen_grad),
    "grad_clip_branches_swapped_w": ([(DC, SW)], H.scen_grad),
    "grad_clip_ignored_hand": ([(DC, "dc = w[\"gR\"]")], H.scen_hand),
    "grad_m_without_softmax": ([(DM, 'der[d["okR"]] = np.clip(d["kR"], d["kT"].min(), d["kT"].max())')], H.scen_grad),
    "grad_m_softmax_of_unscaled": ([(DM, DM.replace("_sm(hT)", '_sm(d["XT"] @ d["th"])'))], H.scen_hand),
    "grad_w_softmax_of_unscaled": ([('der[w["okR"]] = dc - _sm(hT) @ w["gT"]', 'der[w["okR"]] = dc - _sm(w["QT"] @ w["th"]) @ w["gT"]')], H.scen_hand),
    "grad_penalty_missing": ([(GR, "np.mean((1.0 - np.exp(u))[:, None] * G, axis=0)")], H.scen_grad),
    "grad_sign_flipped": ([(GR, GR.replace("(1.0 - np.exp(u))", "(np.exp(u) - 1.0)"))], H.scen_grad),
    "lambda_zero": ([(LAM, "LAM_L, MIN_POOL, SD_START = 0.0,")], H.scen_known),
    "lambda_half": ([(LAM, "LAM_L, MIN_POOL, SD_START = 0.5,")], H.scen_known),
    "lambda_half_grad": ([(LAM, "LAM_L, MIN_POOL, SD_START = 0.5,")], H.scen_grad),
    "weights_b_takes_a": ([('"b": om[1:2]', '"b": om[:1]')], H.scen_known),
    "ab_c_on_all_rows": ([('inf=c["inf"][P].astype(float)', "inf=np.ones(len(P))")], H.scen_known),
    # ω
    "omega_at_estimate_not_zero": ([("dF = pair_terms(Ms, P, 0.0, 0.0, top)[1]", "dF = pair_terms(Ms, P, 0.2, 0.1, top)[1]")], H.scen_known),
    "omega_without_zero_pairs": ([(OM, OMNZ)], H.scen_known),
    "omega_by_rv": ([("om=omega(Ms, P, top))", "om=omega(Ms, P, np.asarray(top, bool) & (rv > np.median(rv[P]))))")], scen_om_independent_of_y),
    "omega_zero_not_pinned": ([("(0.0, 0.0) if wi == 0.0 else bd", "bd")], scen_omega_zero),
    # включение, пул, прогноз пары
    "inclusion_by_pool_size": ([(' and mo["n_inf"] >= MIN_POOL)', ")")], H.scen_known),
    "pool_closed_plus_one": ([('RL.pool_of("CK", None, Dw["x"], a)', 'RL.pool_of("CK", None, Dw["x"], a + 1)')], H.scen_known),
    "pair_by_coefficients_of_latest_month": ([(OWN, LATEST)], H.scen_known),
    # пределы
    "bounds_removed_jab": ([(BJ, BJ.replace("1.0", "9.0"))], scen_bounds),
    "c_without_bounds": ([('"c": ((-0.5, 0.5),)}', '"c": ((-5.0, 5.0),)}')], scen_bounds),
    "c_nonnegative": ([('"c": ((-0.5, 0.5),)}', '"c": ((0.0, 0.5),)}')], scen_bounds),
    # старты, допуски, ничья, отказ
    "starts_seed_shifted": ([("default_rng(1000 + r)", "default_rng(1001 + r)")], scen_starts),
    "starts_sd_one": ([(LAM, "LAM_L, MIN_POOL, SD_START = 0.25,")] and [("RW.MIN_POOL, 0.5", "RW.MIN_POOL, 1.0")], scen_starts),
    "start_r0_not_zero": ([("np.zeros(2) if r == 0", "np.full(2, 0.1) if r == 0")], scen_starts),
    "start_b_takes_first_coordinate": ([('"b": z[1:]', '"b": z[:1]')], scen_starts),
    "ftol_default": ([(CONST, CONST.replace("0.0, 1e-12, 4", "2.220446049250313e-09, 1e-12, 4"))], scen_opts),
    "gtol_loose": (const(GTOL=1e-8), scen_opts),
    "maxiter_100": (const(MAXITER=100), scen_opts),
    "restarts_one": (const(RESTARTS=1), scen_opts),
    "restart_from_start_not_reached_point": ([("done, x = bool(np.array_equal(x1, x)), x1", "done, x = bool(np.array_equal(x1, x)), x")], scen_opts),
    "tie_larger_r": ([('if q["f"] < best["f"] - TIE:', 'if q["f"] <= best["f"] + TIE:')], scen_tie),
    "tie_threshold_1e9": (const(TIE=1e-9), scen_tie),
    "refusal_removed": ([(REFUSE, '    if not ok:\n        ok = runs\n    if False:\n        raise SystemExit("AB fit')], scen_refuse),
    "ok_starts_not_filtered": ([('ok = [q for q in runs if q["kkt"][0]]', "ok = runs")], scen_refuse),
    # условие оптимальности
    "kkt_accepts_nonstationary": ([("        elif abs(g[i]) > TOL_KKT:", "        elif False:")], scen_nonstationary),
    "kkt_bound_sign_swapped": ([("(g[i] < -TOL_KKT) if x[i] <= lo + 1e-12 else (g[i] > TOL_KKT)", "(g[i] > TOL_KKT) if x[i] <= lo + 1e-12 else (g[i] < -TOL_KKT)")], scen_nonstationary),
    "kkt_kink_always_accepted": ([('if not (objective(kind, x - e, pr)[1][i] <= TOL_KKT and objective(kind, x + e, pr)[1][i] >= -TOL_KKT):', "if False:")], scen_nonstationary),
    "kkt_tolerance_loose": (const(TOL_KKT=1e-1), scen_nonstationary),
}


@pytest.mark.parametrize("tag", sorted(MUT))
def test_mutant_caught(tag):
    pairs, scen = MUT[tag]
    H.check_caught(scen, pairs, tag)


def test_honest_scenarios_pass_on_honest_module():
    for scen in (H.scen_known, H.scen_grad, H.scen_hand, scen_kkt, scen_refuse, scen_tie, scen_opts, scen_starts, scen_bounds, scen_nonstationary, scen_omega_zero, scen_om_independent_of_y):
        scen(C)


def test_isolation_no_residue():
    assert not [k for k in sys.modules if k.startswith("ta1_")]
    assert (C.LAM_L, C.FTOL, C.MIN_POOL, C.RESTARTS) == (0.25, 0.0, 630, 4) and callable(C.minimize) and C.minimize.__module__.startswith("scipy")
