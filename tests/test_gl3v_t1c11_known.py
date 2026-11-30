"""T1 цикл 11: известные ответы — QLIKE-IRLS на гамма-синтетике, двухскоростная панель P3, группы G3, уровень c_Y (D1), калибровка L1 (предел скорости, обрезка, закрытые пары). Мутанты ловятся. Синтетика."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1 import fit
from models_v2.gl3v.t1c11 import c11_est as E, c11_level as LV, c11_spec as S
from tests.gl3v_t1c11_helpers import mutant, ratio_frame

PSI2_MINUS_LN2 = (1.0 - 0.5772156649015329) - np.log(2.0)  # E ln ε для ε ~ Gamma(2, 1/2), E ε = 1


def _gamma_data(n=24000, seed=0):
    rng = np.random.default_rng(seed)
    tk = np.repeat(np.array(["A", "B", "C"]), n // 3)
    X = rng.standard_normal((n, 2))
    m = X @ np.array([0.5, -0.3]) + np.array([{"A": 0.0, "B": 1.0, "C": -1.0}[t] for t in tk])
    y = np.exp(m) * rng.gamma(2.0, 0.5, n)
    return X, m, y, tk


def test_qlike_irls_is_unbiased_where_ols_is_biased_by_known_amount():
    X, m, y, tk = _gamma_data()
    args = (X, np.log(y + 1e-10), y, tk, np.arange(len(y)), X, tk)
    q, _ = E.f_q1(*args)
    o, _ = E.f_q1(*args, maxit=0)
    assert abs(np.mean(q - m)) < 0.03  # обрезка отношений на Q₀,₉₉ даёт малое смещение
    assert abs(np.mean(o - m) - PSI2_MINUS_LN2) < 0.03  # МНК по ln y смещён на E ln ε = ψ(2) − ln 2


def test_qlike_irls_mutants_are_caught():
    X, m, y, tk = _gamma_data()
    args = (X, np.log(y + 1e-10), y, tk, np.arange(len(y)), X, tk)
    flip = mutant(E.f_q1, "- 1.0", "+ 1.0")  # знак z = m + r − 1
    assert abs(np.mean(flip(*args)[0] - m)) > 0.1
    ols = mutant(E.f_q1, "for _ in range(maxit):", "for _ in range(0):")  # МНК вместо IRLS
    assert abs(np.mean(ols(*args)[0] - m) - PSI2_MINUS_LN2) < 0.03 and abs(np.mean(E.f_q1(*args)[0] - m)) < 0.03


def test_p3_intercept_follows_last_pairs_and_equals_fe_when_window_is_whole_pool():
    n, rng = 3000, np.random.default_rng(1)
    tk = np.repeat(np.array(["A", "B"]), n)
    dts = np.tile(np.arange(n), 2)
    X = rng.standard_normal((2 * n, 1))
    alpha = np.where(np.tile(np.arange(n), 2) >= n - S.N_I, 1.0, 0.0)  # сдвиг свободного члена в последних N_I парах
    yl = 0.5 * X[:, 0] + alpha + 0.05 * rng.standard_normal(2 * n)
    Xte, tke = np.zeros((2, 1)), np.array(["A", "B"])
    p3, _ = E.f_p3(X, yl, np.exp(yl), tk, dts, Xte, tke)
    fe = fit.predict(fit.fit(X, yl, tk, "fe", None), Xte, tke)
    allp, _ = E.f_p3(X, yl, np.exp(yl), tk, dts, Xte, tke, n_i=None)
    assert np.allclose(p3, 1.0, atol=0.03) and (p3 - fe).min() > 0.5  # P3 видит новый уровень, МНК-FE усреднил его
    assert np.allclose(allp, fe, atol=1e-9)
    first = mutant(E.f_p3, "ix[-int(n_i):]", "ix[:int(n_i)]")  # первые пары вместо последних
    assert np.allclose(first(X, yl, np.exp(yl), tk, dts, Xte, tke)[0], 0.0, atol=0.03)


def test_g3_groups_are_terciles_of_training_means_and_prediction_uses_group_intercept():
    n, rng = 600, np.random.default_rng(2)
    ts = [f"T{i}" for i in range(6)]
    tk = np.repeat(np.array(ts), n)
    X = rng.standard_normal((6 * n, 1))
    yl = 0.4 * X[:, 0] + np.repeat(np.arange(6.0), n) + 0.05 * rng.standard_normal(6 * n)
    assert [E.groups_of(yl, tk, 3)[t] for t in ts] == [0, 0, 1, 1, 2, 2]
    out, _ = E.f_g3(X, yl, np.exp(yl), tk, np.arange(6 * n), np.zeros((6, 1)), np.array(ts))
    assert np.allclose(out, [0.5, 0.5, 2.5, 2.5, 4.5, 4.5], atol=0.03)  # средние внутри групп, не собственные средние бумаг
    with pytest.raises(ValueError):
        E.f_g3(X, yl, np.exp(yl), tk, np.arange(6 * n), np.zeros((1, 1)), np.array(["нет"]))  # бумага вне обучающего пула


def test_level_is_weighted_mean_of_clipped_ratios():
    tk = np.array(["A", "A", "B"])
    assert E.level(np.array([1.0, 3.0, 2.0]), np.zeros(3), tk, q=1.0) == pytest.approx(np.log(2.0))  # веса 1/n бумаги: (0,5 + 1,5 + 2)/2
    y = np.ones(100)
    y[-1] = 1000.0
    c = np.exp(E.level(y, np.zeros(100), np.array(["A"] * 100)))
    assert c == pytest.approx((99 + 1 + 0.01 * 999) / 100)  # Q₀,₉₉ с линейной интерполяцией между 99-й и 100-й порядковой статистикой
    assert E.clip_q(np.array([1.0, 1.0, 50.0]), 0.5).max() == 1.0


def test_l1_constant_ratio_has_no_multiplier_before_min_pairs_and_converges_with_bounded_step():
    df = ratio_frame()
    a = pd.Series(LV.rqc(df), index=df["date"]).groupby(level=0).first().sort_index().to_numpy()
    assert (a[:22] == 1.0).all()  # закрытых пар нет
    la = np.log(a)
    assert np.abs(np.diff(la)).max() <= S.RHO + 1e-12 and np.abs(np.diff(la)).max() >= S.RHO - 1e-9  # предел скорости действует
    assert la.max() <= np.log(2.0) + 1e-12 and a[-1] == pytest.approx(2.0, abs=1e-9)  # путь доходит до среднего отношения и не перелетает
    assert np.allclose(LV.rqc(df, rho=float("inf")).max(), 2.0, atol=1e-9) and (np.log(LV.rqc(df, rho=float("inf"))) > S.RHO).any()


def test_l1_winsorization_cuts_one_spike_where_kl6b_does_not():
    df = ratio_frame(ratio=1.0, spike_at=150)
    a, kl = LV.rqc(df), pit.factor(df, "KL6b")
    assert a.max() <= 1.0 + 1e-9 and kl.max() > 10.0  # одна пара с отношением 1e6 не сдвигает множитель L1 (Q₀,₉₉ по прошлому), КЛ6b сдвигает
    no_cap = LV.rqc(df, q=1.0)
    assert no_cap.max() > 1.05  # без обрезки скачок проходит (с пределом скорости)


def test_l1_step_limit_is_applied_per_session():
    assert LV.step_limit(1.0, 0.0, 0.02) == pytest.approx(0.02) and LV.step_limit(-1.0, 0.0, 0.02) == pytest.approx(-0.02) and LV.step_limit(0.01, 0.0, 0.02) == pytest.approx(0.01)
    nolimit = mutant(LV.step_limit, "np.clip(target - cur, -rho, rho)", "(target - cur)")
    assert nolimit(1.0, 0.0, 0.02) == 1.0 != LV.step_limit(1.0, 0.0, 0.02)
