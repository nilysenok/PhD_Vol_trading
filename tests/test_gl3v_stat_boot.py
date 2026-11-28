"""Р4-STAT: совместный стационарный бутстрап по датам и не меньшая эффективность (42) — известные ответы."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import boot, core


def make_L(a_fn, b_fn, T=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=T)
    rows = [pd.DataFrame({"date": dates, "ticker": f"T{k:02d}", "a": a_fn(rng, T), "b": b_fn(rng, T), "rv": 1.0, "year": 2018}) for k in range(17)]
    return pd.concat(rows, ignore_index=True)


def test_mean_block_formula():
    assert [boot.mean_block(h) for h in (1, 5, 22)] == [22, 22, 44]


def test_stationary_indices_shape_range_and_mean_block():
    idx = boot.stationary_indices(500, 22, 400, np.random.default_rng(0))
    assert idx.shape == (400, 500) and idx.min() >= 0 and idx.max() < 500
    brk = np.mean(idx[:, 1:] != (idx[:, :-1] + 1) % 500)
    assert brk == pytest.approx(1 / 22 * (1 - 1 / 500), rel=0.12)  # новый блок с вероятностью 1/22; стартовая точка совпала с продолжением — редко


def test_same_seed_reproducible_other_seed_differs():
    L = make_L(lambda r, T: r.exponential(1, T), lambda r, T: r.exponential(1, T))
    a, b, c = boot.boot_m17(L, 1, 500, seed=7), boot.boot_m17(L, 1, 500, seed=7), boot.boot_m17(L, 1, 500, seed=8)
    assert a == b and a["lam_p90"] != c["lam_p90"]


def test_constant_effect_known_answer():
    L = make_L(lambda r, T: np.full(T, 0.9), lambda r, T: np.full(T, 1.0))
    bt = boot.boot_m17(L, 5, 999)
    assert bt["p_boot"] == pytest.approx(1 / 1000)
    assert bt["lam_p10"] == pytest.approx(-10.0) and bt["lam_p90"] == pytest.approx(-10.0) and bt["n_invalid"] == 0


def test_null_p_not_inflated():
    hits = sum(boot.boot_m17(make_L(lambda r, T: r.exponential(1, T), lambda r, T: r.exponential(1, T), T=150, seed=s), 1, 399)["p_boot"] < 0.05
               for s in range(80))
    assert hits / 80 <= 0.14


def test_ni_identical_series_accepted_and_known_values():
    L = make_L(lambda r, T: np.full(T, 1.0), lambda r, T: np.full(T, 1.0))
    r = boot.ni_upper([], [], 1, L=L, B=300)
    assert r["loss_pct"] == 0.0 and r["upper90_pct"] == 0.0 and r["accepted"]


def test_ni_point_loss_above_half_percent_rejected():
    L = make_L(lambda r, T: np.full(T, 1.02), lambda r, T: np.full(T, 1.0))
    r = boot.ni_upper([], [], 1, L=L, B=300)
    assert r["loss_pct"] == pytest.approx(2.0) and not r["cond_a"] and not r["accepted"]


def test_ni_noisy_small_point_loss_rejected_by_upper_bound():
    """Точечная потеря 0,2 % ≤ 0,5 %, но шум дат велик: верхняя граница > 1 % — не меньшая эффективность не доказана (незначимость ≠ эквивалентность)."""
    L = make_L(lambda r, T: 1.0 + 0.002 + 0.0 * r.normal(size=T), lambda r, T: np.ones(T))
    rng = np.random.default_rng(3)
    z = rng.normal(0, 0.15, 200)
    L["a"] = 1.0 + np.tile(z - z.mean() + 0.002, 17)
    r = boot.ni_upper([], [], 1, L=L, B=2000)
    assert r["loss_pct"] == pytest.approx(0.2, abs=1e-9) and r["cond_a"] and r["upper90_pct"] > 1.0 and not r["cond_b"] and not r["accepted"]


def test_ni_simple_better_accepted():
    L = make_L(lambda r, T: np.full(T, 0.99), lambda r, T: np.full(T, 1.0))
    r = boot.ni_upper([], [], 1, L=L, B=300)
    assert r["loss_pct"] == pytest.approx(-1.0) and r["accepted"]


def test_dm_uses_same_dates_as_bootstrap():
    L = make_L(lambda r, T: r.exponential(1, T), lambda r, T: r.exponential(1, T), T=120)
    A, Bm, P, D = boot.wide(L)
    assert A.shape == (120, 17) and P.all() and np.allclose(D, core.d_series(L).to_numpy())
    assert D.sum() == pytest.approx((Bm.mean(axis=0).mean() - A.mean(axis=0).mean()))
