"""T4-T: числовое ядро ступеней `c1_fit` и оператор S (MT4-04, 05, 08, 11, 12); мутанты — копии в scratchpad."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4_helpers import caught, mutant, real, synth_frame

F, S = real("c1_fit"), real("c1_stage")


# ---------- веса пула и доверие (MT4-04, MT4-05) ----------
def _simplex_known(F):
    # y ≡ 2; каналы ln 1 и ln 4: геометрическая смесь w = (½, ½) даёт ln F = ln 2 = ln y (в уровнях потребовалось бы w = ⅓)
    y, L = np.full(400, 2.0), np.tile([0.0, np.log(4.0)], (400, 1))
    w = F.fit_simplex(y, L)
    assert abs(w.sum() - 1.0) < 1e-13 and (w >= 0).all()
    assert np.allclose(w, [0.5, 0.5], atol=1e-5), w
    # оба канала выше истины: вне симплекса оптимум был бы с w_A > 1, w_B < 0; на симплексе — (1, 0)
    ly = np.log(np.exp(np.random.default_rng(0).normal(-2, 0.3, 500)))
    L2 = np.c_[ly + 0.2, ly + 0.5]
    w2 = F.fit_simplex(np.exp(ly), L2)
    assert np.allclose(w2, [1.0, 0.0], atol=1e-5), w2


def test_simplex_known_answers_and_simplex_property():
    _simplex_known(F)


def test_simplex_mutants_caught():
    m_b = mutant("c1_fit", ("bounds=[(0.0, 1.0)] * k", "bounds=[(-1.0, 2.0)] * k"), ("np.clip(r.x, 0.0, None)", "r.x"),
                 tag="simplex_bounds")
    assert caught(_simplex_known, m_b)
    # мутант «без нормировки w/Σw» эквивалентен: равенство Σw = 1 SLSQP держит до 1e-16 (в замечания TEST_C1)


def _pi_known(F):
    y = np.full(300, 2.0)
    ly = np.log(y)
    assert F.fit_pi(y, ly, ly + 1.0) < 1e-6          # π = доля второго канала: a точен → 0
    assert F.fit_pi(y, ly + 1.0, ly) > 1 - 1e-6      # b точен → 1
    assert abs(F.fit_pi(y, np.zeros(300), np.full(300, np.log(4.0))) - 0.5) < 1e-5


def test_fit_pi_known_and_swapped_mutant_caught():
    _pi_known(F)
    m = mutant("c1_fit", ("(1 - p) * a + p * b", "p * a + (1 - p) * b"), tag="pi_swapped")
    assert caught(_pi_known, m)


# ---------- множители L1 / L2 (MT4-08) ----------
def _level_known(F):
    y, lf = np.array([1.0, 3.0, 1.0, 3.0]), np.zeros(4)
    assert abs(F.level_l1(y, lf) - np.log(2.0)) < 1e-14                   # c* = mean(y/F), не среднее логарифмов
    assert abs(F.level_l1(3.0 * np.exp(lf), lf) - np.log(3.0)) < 1e-14
    e = np.array([-1.0, 1.0, -1.0, 1.0])                                  # ln(y/F): var ddof=1 = 4/3 → s²/2 = 2/3
    assert abs(F.level_l2(np.exp(e), np.zeros(4)) - 2.0 / 3.0) < 1e-14


def test_level_known_and_mutants_caught():
    _level_known(F)
    assert caught(_level_known, mutant("c1_fit", ("np.log(np.mean(y / np.exp(lf)))", "np.mean(np.log(y) - lf)"), tag="l1_geo"))
    assert caught(_level_known, mutant("c1_fit", ("ddof=1) / 2.0", "ddof=0) / 2.0"), tag="l2_ddof0"))


# ---------- стандартизация и точечная подгонка (MT4-12, MT4-11) ----------
def _std_known(F):
    mu, sd = F.std_fit(np.array([[1.0], [3.0]]))
    assert abs(sd[0] - np.sqrt(2.0)) < 1e-14 and mu[0] == 2.0            # ddof = 1
    z = F.std_apply(np.array([[100.0], [np.nan], [-100.0], [1.0]]), np.array([0.0]), np.array([1.0]))
    assert z.ravel().tolist() == [4.0, 0.0, -4.0, 1.0]                   # обрезка ±4, NaN → 0
    assert F.std_apply(np.array([[5.0]]), np.array([0.0]), np.array([0.0]))[0, 0] == 0.0   # sd = 0 → 0


def test_std_known_and_mutants_caught():
    _std_known(F)
    assert caught(_std_known, mutant("c1_fit", ("np.nanstd(Z, axis=0, ddof=1)", "np.nanstd(Z, axis=0, ddof=0)"), tag="std_ddof0"))
    assert caught(_std_known, mutant("c1_fit", ("ZCLIP, LAM = 4.0, 1e-3", "ZCLIP, LAM = 3.0, 1e-3"), tag="zclip3"))


def _point_known(F):
    rng = np.random.default_rng(3)
    x = rng.normal(size=20000)
    X, U = np.c_[np.ones(len(x)), x], np.exp(1.0 + 0.5 * x)
    g = F.fit_point(X, U, lam=1.0)
    # свободный член не штрафуется: стационарность по нему — g0 = ln mean(U·e^{−g1·x}) точно
    assert abs(g[0] - np.log(np.mean(U * np.exp(-g[1] * x)))) < 1e-4, g
    g0 = F.fit_point(X, U, lam=0.0)
    assert np.allclose(g0, [1.0, 0.5], atol=2e-3), g0   # без штрафа восстанавливает ln U точно


def test_fit_point_known_and_intercept_penalty_mutant_caught():
    _point_known(F)
    m = mutant("c1_fit", ("pen = np.r_[0.0, np.ones(X.shape[1] - 1)]", "pen = np.ones(X.shape[1])"), tag="pen_intercept")
    assert caught(_point_known, m)


# ---------- оператор S (MT4-11): mean_T A = 1 на ПРИМЕНЁННОМ множителе ----------
def _s_props(F):
    rng = np.random.default_rng(5)
    hT, hR = rng.normal(0.3, 0.5, 400), rng.normal(0.3, 2.0, 300)
    lnA_T, mean_a = F.apply_s(hT, hT)
    assert abs(np.mean(np.exp(lnA_T)) - 1.0) < 1e-12, "среднее поправки по обучению ≠ 1"
    assert abs(mean_a - np.mean(np.exp(lnA_T))) < 1e-12, "журнальное mean_a не равно независимому пересчёту"
    lnA_R, _ = F.apply_s(hT, hR)
    k = np.log(np.mean(np.exp(hT)))
    assert lnA_R.max() <= hT.max() - k + 1e-12 and lnA_R.min() >= hT.min() - k - 1e-12, "границы обрезки — по обучению T"
    assert np.allclose(lnA_R, np.clip(hR, hT.min(), hT.max()) - k, atol=1e-13)


def test_operator_s_properties():
    _s_props(F)


@pytest.mark.parametrize("tag,old,new", [
    ("k_jensen", "k = float(np.log(np.mean(np.exp(np.clip(hT, lo, hi)))))", "k = float(np.mean(hT))"),
    ("k_zero", "k = float(np.log(np.mean(np.exp(np.clip(hT, lo, hi)))))", "k = 0.0"),
    ("bounds_by_R", "lo, hi = float(np.min(hT)), float(np.max(hT))", "lo, hi = float(np.min(hR)), float(np.max(hR))"),
    ("no_clip_R", "return np.clip(hR, lo, hi) - k, float(", "return hR - k, float("),
])
def test_operator_s_mutants_caught(tag, old, new):
    assert caught(_s_props, mutant("c1_fit", (old, new), tag="S_" + tag)), tag


def _ridge_e2e(S):
    """Сквозная проверка без журнала: test = train, поправка на T — ln A = out − lf0; среднее A по T обязано быть 1."""
    fr = synth_frame(0)
    n = len(fr)
    idx = np.arange(n)
    X = np.c_[fr["xD"].to_numpy(float), fr["z2"].to_numpy(float)]
    lf0 = fr["lh"].to_numpy(float)
    st = [SimpleNamespace(start=pd.Timestamp("2021-12-01"), train=idx, test=idx)]
    out, log = S.ridge(fr, st, lf0, X)
    a = np.exp(out - lf0)
    assert abs(a.mean() - 1.0) < 1e-10, f"mean_T A = {a.mean()}"
    assert abs(log[0]["mean_a"] - a.mean()) < 1e-10, "журнал mean_a ≠ пересчёту по применённому множителю"


def test_ridge_applies_s_on_real_path():
    _ridge_e2e(S)


@pytest.mark.parametrize("tag,old,new", [
    ("s_not_applied_log_lies", "lnA, mean_a = F.apply_s(Xt @ g, Xr @ g)", "lnA, mean_a = Xr @ g, 1.0"),
    ("s_jensen_in_apply", None, None),
])
def test_ridge_mutants_caught_by_independent_check(tag, old, new):
    if old is None:
        fm = mutant("c1_fit", ("k = float(np.log(np.mean(np.exp(np.clip(hT, lo, hi)))))", "k = float(np.mean(hT))"), tag="ridge_S_jensen")
        m = mutant("c1_stage", tag="ridge_S_jensen_stage", bind={"F": fm})
    else:
        m = mutant("c1_stage", (old, new), tag="ridge_" + tag)
    assert caught(_ridge_e2e, m), tag
