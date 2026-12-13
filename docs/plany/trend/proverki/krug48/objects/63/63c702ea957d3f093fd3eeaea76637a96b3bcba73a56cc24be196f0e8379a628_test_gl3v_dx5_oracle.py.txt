"""Р5-DX: оракулы (а)–(д) — известный ответ на синтетике, порядок границ, честная половина, отказ при не 17 бумагах."""
import numpy as np
import pytest

from models_v2.gl3v.dx5 import oracle as O

N_T = 17


def world(n_per=40, seed=1):
    """17 бумаг × n_per строк; даты — номера, годы 2017/2018 пополам; режим чередуется; ln rv — случайный."""
    rng = np.random.default_rng(seed)
    tick = np.repeat([f"T{k:02d}" for k in range(N_T)], n_per)
    year = np.tile(np.repeat([2017, 2018], n_per // 2), N_T)
    reg = np.tile(np.arange(n_per) % 2, N_T)
    lnrv = rng.normal(-8, 0.5, N_T * n_per)
    return tick, year, reg, lnrv


def test_loss_known_values():
    assert O.loss(0.0, 0.0) == 0.0
    assert abs(float(O.loss(np.log(2.0), 0.0)) - (2 - np.log(2) - 1)) < 1e-12


def test_row_w_sums_to_one_and_refuses_16():
    tick, *_ = world()
    assert abs(O.row_w(tick).sum() - 1) < 1e-12
    with pytest.raises(ValueError):
        O.row_w(tick[tick != "T16"])


def run(X, lnrv, tick, year, reg):
    return O.oracles(lnrv, X, tick, year, reg, year == 2017)


def test_perfect_component_gives_zero_everywhere():
    tick, year, reg, lnrv = world()
    X = np.column_stack([lnrv, lnrv + 0.5])
    o = run(X, lnrv, tick, year, reg)
    assert o["comp"][0] < 1e-12 and o["comp"][1] > 0.01
    assert o["a"] < 1e-12 and o["b"] < 1e-8 and o["g"] < 1e-8 and o["c"] < 1e-8


def test_by_ticker_beats_constant_when_complementary():
    tick, year, reg, lnrv = world()
    first = np.isin(tick, [f"T{k:02d}" for k in range(9)])
    X = np.column_stack([np.where(first, lnrv, lnrv + 0.6), np.where(first, lnrv + 0.6, lnrv)])
    o = run(X, lnrv, tick, year, reg)
    assert o["c"] < 1e-8 and o["b"] > 0.01 and o["g"] > 0.01  # режим не помогает, бумага — помогает
    assert o["c"] <= o["b"] <= min(o["comp"]) + 1e-12


def test_by_regime_beats_constant_when_regime_complementary():
    tick, year, reg, lnrv = world()
    X = np.column_stack([np.where(reg == 0, lnrv, lnrv + 0.6), np.where(reg == 0, lnrv + 0.6, lnrv)])
    o = run(X, lnrv, tick, year, reg)
    assert o["g"] < 1e-8 and o["b"] > 0.01


def test_ideal_level_removes_year_bias_only_in_level_oracles():
    tick, year, reg, lnrv = world()
    k = np.where(year == 2017, 0.7, -0.4)  # ошибка уровня: F = rv·e^{−k}, разная по годам; две копии с шумом, чтобы веса не помогали
    X = np.column_stack([lnrv - k, lnrv - k + 0.01])
    o = run(X, lnrv, tick, year, reg)
    assert o["g"] > 0.05 and o["b"] > 0.05  # веса ошибку уровня не лечат
    assert o["d_year"] < 1e-3 and o["b_level_year"] < 1e-3 and o["d_tick_year"] <= o["d_year"] + 1e-12


def test_order_of_bounds_on_noisy_world():
    tick, year, reg, lnrv = world(seed=3)
    rng = np.random.default_rng(5)
    X = np.column_stack([lnrv + rng.normal(0, s, len(lnrv)) for s in (0.3, 0.5, 0.8)])
    o = run(X, lnrv, tick, year, reg)
    best = min(o["comp"])
    assert o["a"] <= o["c"] + 1e-12 and o["c"] <= o["b"] + 1e-9 and o["g"] <= o["b"] + 1e-9 <= best + 1e-9
    assert o["d_year"] <= o["g"] + 1e-12 and o["d_tick_year"] <= o["d_year"] + 1e-12


def test_honest_half_is_worse_than_oracle_when_best_weight_flips():
    tick, year, reg, lnrv = world()
    good_first = year == 2017
    X = np.column_stack([np.where(good_first, lnrv, lnrv + 0.8), np.where(good_first, lnrv + 0.8, lnrv)])
    o = run(X, lnrv, tick, year, reg)
    assert o["b_half"] > o["b"] + 0.05  # вес с другой половины — не оракул и существенно хуже


def test_weights_on_simplex():
    tick, year, reg, lnrv = world()
    X = np.column_stack([lnrv + 0.2, lnrv - 0.3, lnrv + 0.1])
    a = O.fit_w(lnrv, X, O.row_w(tick))
    assert abs(a.sum() - 1) < 1e-9 and (a >= -1e-12).all()


def test_mutation_best_row_oracle_replaced_by_worst_is_caught():
    """Мутант: «лучший на строку» берёт максимум потерь — нарушает порядок (а) ≤ (б)."""
    tick, year, reg, lnrv = world(seed=7)
    rng = np.random.default_rng(9)
    X = np.column_stack([lnrv + rng.normal(0, s, len(lnrv)) for s in (0.3, 0.6)])
    w = O.row_w(tick)
    Lc = np.column_stack([O.loss(lnrv, X[:, i]) for i in range(2)])
    o = run(X, lnrv, tick, year, reg)
    assert O.m17(Lc.max(axis=1), w) > o["b"]  # мутант нарушает порядок границ
    assert o["a"] <= o["b"]  # честная реализация — нет
