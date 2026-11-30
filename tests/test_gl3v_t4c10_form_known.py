"""Р7-K10, K10-1: формы поправки g (`form10`) — известный ответ на синтетике и мутации (в памяти через monkeypatch, восстановление автоматическое; боевых данных и реестра не касается)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c10 import form10 as F


def _data(n=600, nt=3, seed=1, beta=0.4):
    rng = np.random.default_rng(seed)
    tk = np.repeat(np.arange(nt), n // nt)
    x = rng.normal(size=(len(tk), 2)) * (1 + tk[:, None])            # масштаб по бумагам разный: стандартизация по бумаге обязана выровнять
    off = np.full(len(tk), -8.0) + 0.3 * tk
    z = F.std_apply(x, tk, F.std_fit(x, tk))
    y = np.exp(off + beta * z[:, 0])                                   # без шума: минимум QLIKE при θ = (β, 0)
    return x, z, tk, off, y


def check_known_theta():
    x, z, tk, off, y = _data()
    th = F.lin_fit(z, off, y, F.weights(tk), 1e-9)
    assert abs(th[0] - 0.4) < 2e-3 and abs(th[1]) < 2e-3, th


def check_shrinkage():
    x, z, tk, off, y = _data()
    w = F.weights(tk)
    big, small = F.lin_fit(z, off, y, w, 10.0), F.lin_fit(z, off, y, w, 1e-6)
    assert np.abs(big).sum() < 0.5 * np.abs(small).sum(), (big, small)


def check_nesting_and_clip():
    x, z, tk, off, y = _data()
    assert np.array_equal(F.lin_g(z, np.zeros(2)), np.zeros(len(z)))
    assert (np.abs(F.lin_g(z, np.array([50.0, 0.0]))) <= F.CLIP + 1e-15).all()
    assert F.lin_g(z, np.array([50.0, 0.0])).max() == F.CLIP


def test_theta_known_answer():
    check_known_theta()


def test_no_free_intercept_level_comes_from_support():
    x, z, tk, off, y = _data()
    y2 = y * np.exp(0.7)                                               # уровень цели сдвинут: g без свободного члена НЕ подстраивает его (урок (120))
    th = F.lin_fit(z, off, y2, F.weights(tk), 1e-9)
    g = F.lin_g(z, th)
    assert abs(np.mean(g)) < 0.2, "g обязан не поглощать сдвиг уровня"


def test_standardization_per_ticker_ddof1_clip_nan():
    x = np.array([[1.0], [3.0], [10.0], [30.0], [np.nan], [1000.0]])
    tk = np.array([0, 0, 1, 1, 1, 1])
    st = F.std_fit(x, tk)
    assert st[0][0][0] == 2.0 and abs(st[0][1][0] - np.sqrt(2.0)) < 1e-12                       # ddof = 1
    z = F.std_apply(x, tk, st)
    assert abs(z[0, 0] + z[1, 0]) < 1e-12 and z[4, 0] == 0.0                                  # NaN -> 0 (Д4)
    assert abs(z[5, 0]) <= F.ZCLIP + 1e-15                                                     # обрезка ±4


def test_weights_one_over_n_per_ticker():
    tk = np.array([0, 0, 0, 0, 1, 1])
    w = F.weights(tk)
    assert np.allclose(w[:4], 0.25) and np.allclose(w[4:], 0.5)
    assert abs(w.sum() - 2.0) < 1e-12


def test_gbm_zero_trees_is_support_bitwise_and_trees_help():
    rng = np.random.default_rng(2)
    n = 900
    x = rng.normal(size=(n, 2))
    off = np.full(n, -8.0)
    y = np.exp(off + 0.6 * np.sign(x[:, 0]))
    bst = F.gbm_fit(x, y, np.ones(n), off, 100)                        # веса 1: при весах 1/n_i боевого пути штраф lambda_l2 = 10 сжимает листья сильнее (как в просмотре ARH10)
    assert np.array_equal(F.gbm_g(bst, x, 0), np.zeros(n))
    g = F.gbm_g(bst, x, 100)
    assert (np.abs(g) <= F.CLIP).all() and np.corrcoef(g, np.sign(x[:, 0]))[0, 1] > 0.8
    assert F.GBM_P["num_threads"] == 2 and F.GBM_P["objective"] == "gamma" and F.GBM_P["deterministic"]


def test_gbm_init_score_is_the_support():
    rng = np.random.default_rng(3)
    n = 600
    x = rng.normal(size=(n, 1))
    off = np.linspace(-9, -7, n)
    y = np.exp(off)                                                    # цель = опора: поправка ≈ 0
    bst = F.gbm_fit(x, y, np.ones(n) / n, off, 50)
    assert np.abs(F.gbm_g(bst, x, 50)).max() < 0.05


# ---- мутации (в памяти) ----
def test_mutation_no_shrinkage_caught(monkeypatch):
    check_shrinkage()
    orig = F.lin_fit
    monkeypatch.setattr(F, "lin_fit", lambda Z, off, y, w, lam: orig(Z, off, y, w, 1e-9))    # «g без сжатия»
    with pytest.raises(AssertionError):
        check_shrinkage()


def test_mutation_clip_removed_caught(monkeypatch):
    check_nesting_and_clip()
    monkeypatch.setattr(F, "lin_g", lambda Z, th: np.asarray(Z, float) @ np.asarray(th, float))
    with pytest.raises(AssertionError):
        check_nesting_and_clip()


def test_mutation_free_intercept_caught(monkeypatch):
    orig = F.lin_g
    monkeypatch.setattr(F, "lin_g", lambda Z, th: orig(Z, th) + 0.7)                          # свободный член в g
    with pytest.raises(AssertionError):
        test_no_free_intercept_level_comes_from_support()


def test_mutation_standardization_pooled_caught(monkeypatch):
    x = np.array([[1.0], [3.0], [10.0], [30.0]])
    tk = np.array([0, 0, 1, 1])
    mu_pool = x.mean()
    assert abs(F.std_fit(x, tk)[0][0][0] - mu_pool) > 1                                        # по бумаге, не по всему пулу
    monkeypatch.setattr(F, "std_fit", lambda X, t: {k: (np.array([mu_pool]), np.array([1.0])) for k in np.unique(t)})
    with pytest.raises(AssertionError):
        assert abs(F.std_fit(x, tk)[0][0][0] - mu_pool) > 1
    with pytest.raises(AssertionError):
        test_standardization_per_ticker_ddof1_clip_nan()
