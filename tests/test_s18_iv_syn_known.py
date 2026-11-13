"""IV-SYN, тестировщик: известный ответ синтетики разд. 6 на малом примере (Y.G4). Сильный эффект ⇒ доля выигрыша оракула > 0, S-IV лучше IV-C и IV-P;
нулевой ⇒ нет систематического выигрыша; истина u* и разрыв Йенсена — аналитически. Ничего не пишет (№ 145); реальная RV не читается."""
import numpy as np
import pandas as pd
import pytest

import test_s18_iv_walk_h as H
from models_v2.s18 import iv_syn as SY

N, REPS = 1500, 4


def small(seed=3):
    """d, Phi (4 признака, AR), F0 > 0, t_plus: малая замена реальным рядам (форма ровно как у `iv_syn.inputs()`)."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2016-01-04", periods=N + 1)
    Phi = np.zeros((N, 4))
    for j in range(4):
        e = rng.standard_normal(N)
        for t in range(1, N):
            e[t] += 0.95 * e[t - 1]
        Phi[:, j] = e
    F0 = np.exp(rng.normal(-8.5, 0.3, N))
    return d[:N], Phi, F0, np.asarray(d[1:], "datetime64[ns]")


D, PHI, F0, TP = small()
KINDS = ("IV", "IVC", "IVP")


def rep_rows(name, sd, reps=REPS):
    res = [SY.one_rep((name, sd, "cal", KINDS, r, PHI, D, F0, TP)) for r in range(reps)]
    return {k: x for k, x, _ in SY.rows_of(name, sd, "cal", KINDS, res)}, res


STRONG, STRONG_RES = rep_rows("strong", 0.20)
NULL, NULL_RES = rep_rows("null", 0.0)


def test_ustar_known_answer_scale_and_sign():
    for sd in (0.05, 0.10, 0.20):
        th = SY.theta_star(PHI, sd)
        s = np.clip(SY.phi_full(PHI), -4, 4) @ th
        assert abs(s.std(ddof=1) - sd) < 1e-12                           # с. о. θ*ᵀφ̃_full = sd
        assert np.allclose(th / th[0], SY.DIR / SY.DIR[0])               # направление (1; −0,5; 0,5; 0)
        assert np.allclose(SY.ustar(PHI, sd), 1.03 + s)
    assert (SY.theta_star(PHI, 0.0) == 0).all() and (SY.ustar(PHI, 0.0) == 1.03).all()


def test_jensen_gap_known_answer_half_variance():
    """Разрыв IV-C − оракул = ln E[v] − E[ln v] ≈ ½ Var(s) (разд. 6): для sd 0,10 около 0,0047."""
    us = SY.ustar(PHI, 0.10)
    gap = float(np.mean(np.log(us)) + np.log(np.mean(1.0 / us)))
    assert gap > 0 and abs(gap - 0.5 * 0.10 ** 2 / 1.03 ** 2) < 0.0012


def test_noise_is_calibrated_to_mean_one():
    z = SY.noise(np.random.default_rng(1), 400_000, "cal")
    assert abs(z.mean() - 1.0) < 0.01 and (z > 0).all()


def test_strong_effect_iv_beats_ivc_and_ivp_and_takes_oracle_share():
    assert STRONG["S.strong.IV.dq_pct"] < 0 and STRONG["S.strong.IVC.dq_pct"] == 0
    assert STRONG["S.strong.IV.share"] > 0.15
    assert STRONG["S.strong.IV.share"] > STRONG["S.strong.IVP.share"]
    assert STRONG["S.strong.IV.dq_pct"] < STRONG["S.strong.IVP.dq_pct"]
    assert STRONG["S.strong.oracle_dq_pct"] < STRONG["S.strong.IV.dq_pct"]       # оракул лучше любой оценки


def test_strong_effect_admission_a_is_derived_from_table():
    v = {"S.strong.IV.share": STRONG["S.strong.IV.share"], "S.strong.IV.dq_pct": STRONG["S.strong.IV.dq_pct"], "S.strong.IVP.dq_pct": STRONG["S.strong.IVP.dq_pct"],
         "S.null.IV.dq_pct": NULL["S.null.IV.dq_pct"], "S.null.IVP.dq_pct": NULL["S.null.IVP.dq_pct"]}
    assert SY.admission(v)["a"] is True


def test_null_effect_no_systematic_gain():
    assert NULL["S.null.IVC.dq_pct"] == 0
    assert NULL["S.null.IV.dq_pct"] >= -0.15 and NULL["S.null.IVP.dq_pct"] >= -0.15
    assert NULL["S.null.oracle_dq_pct"] > -1.0                         # оракул при θ* = 0 — это F0·const: выигрыша нет
    assert abs(NULL["S.null.oracle_dq_pct"]) < 1.0


def test_null_effect_adm_below_strong():
    assert NULL["S.null.IV.adm"] < STRONG["S.strong.IV.adm"]


def test_guard_is_zero_on_strong_synthetic_and_columns_printed():
    assert NULL["S.null.IV.guard"] == 0 and STRONG["S.strong.IV.guard"] == 0
    for k in ("S.strong.IV.param_relerr", "S.strong.IV.cover90", "S.strong.IV.n_param"):
        assert k in STRONG


def test_one_rep_is_reproducible_and_depends_on_replicate_seed():
    a = SY.one_rep(("strong", 0.20, "cal", KINDS, 0, PHI, D, F0, TP))
    b = SY.one_rep(("strong", 0.20, "cal", KINDS, 0, PHI, D, F0, TP))
    c = SY.one_rep(("strong", 0.20, "cal", KINDS, 1, PHI, D, F0, TP))
    assert a["Q"] == b["Q"] and a["Q"] != c["Q"]


def test_mutation_noise_ignores_replicate_changes_nothing_but_swapped_y_is_caught(monkeypatch):
    """Мутант «Y не зависит от φ» (оракул-шум без u*): доля выигрыша обязана рухнуть — тест на эффект ловит подмену истины."""
    monkeypatch.setattr(SY, "ustar", lambda Phi, sd: np.full(len(Phi), 1.03))
    res = [SY.one_rep(("strong", 0.20, "cal", KINDS, r, PHI, D, F0, TP)) for r in range(REPS)]
    rows = {k: x for k, x, _ in SY.rows_of("strong", 0.20, "cal", KINDS, res)}
    assert rows["S.strong.IV.share"] < 0.15 and rows["S.strong.IV.dq_pct"] > 0       # без истины, зависящей от φ, допуск (а) не выполнен
    assert STRONG["S.strong.IV.share"] >= 0.15 and STRONG["S.strong.IV.dq_pct"] < 0


def test_real_phi_umin_and_gap_on_the_real_inputs():
    """Реальные φ и F0 (RV не читается): min u* ≥ 0,3 для сильного и реального, разрыв ≈ ½ Var(s)."""
    d, Phi, F0r, tp = SY.inputs()
    assert len(d) == 2198 and np.isfinite(Phi).all() and (F0r > 0).all()
    for sd in (0.10, 0.05):
        us = SY.ustar(Phi, sd)
        assert us.min() >= SY.UMIN_STOP
    us = SY.ustar(Phi, 0.10)
    gap = float(np.mean(np.log(us)) + np.log(np.mean(1.0 / us)))
    assert 0.003 < gap < 0.0065
