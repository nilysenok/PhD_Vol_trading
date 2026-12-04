"""Лист В10-H22M5: мутанты. Каждый инвариант проходит на боевом коде и обязан падать (AssertionError / ValueError) на подмене функции мутантом.
Мутанты: год Y−1 в обучении; прореживание с утечкой (классы по всем строкам панели); bagging по строкам вместо дат; вес третьего члена при «нуле» не нулевой; ключ ряда без хэша кода.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22n_members as T
from models_v2.gl3v.lgbm_h22n import ens, store
from models_v2.gl3v.lgbm_h22n import members as M
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c3 import fit as f3

Y = T.Y
world, fast = T.world, T.fast


def inv_future_targets_ignored(pr, X, y) -> None:
    """Порча целей пар с t⁺ после 31.12.(Y−2) не меняет прогноз шага (в обучении их нет)."""
    late = (pr["tp"] > pd.Timestamp(Y - 2, 12, 31)).to_numpy()
    y2 = y.copy()
    y2[late] += 3.0
    a = M.fit_step("F3k", pr, X, y, Y, 42)["test"]["f"].to_numpy()
    assert np.array_equal(a, M.fit_step("F3k", pr, X, y2, Y, 42)["test"]["f"].to_numpy()), "в обучении есть пары с t⁺ позже окна"


def inv_thin_no_leak(pr) -> None:
    fit, _, _, _ = eng.make_split(pr, Y, f3.noes_spec())
    cl = M.thin_classes(pr, fit)
    assert np.array_equal(np.sort(np.concatenate(cl)), np.sort(fit)), "классы прореживания вышли за обучающий набор"
    assert all(pr.loc[c, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31) for c in cl), "в прореженном наборе пара с t⁺ после 31.12.(Y−2)"


def inv_bag_by_dates(pr, y) -> None:
    inv = np.unique(M.date_codes(pr), return_inverse=True)[1]
    _, h = M.date_bag_objective(inv, M.BAG_FRAC, 42)(y, np.zeros(len(y)))
    assert all(len(np.unique(h[inv == k])) == 1 for k in range(int(inv.max()) + 1)), "bagging не по датам"


def inv_weight_zero_is_ens() -> None:
    rng = np.random.default_rng(0)
    a, b, c = (np.exp(rng.normal(size=100)) for _ in range(3))
    assert np.array_equal(ens.ens3(a, b, c, 0.0), ens.ens3(a, b, c * 5, 0.0)) and np.array_equal(ens.ens3(a, b, c, 0.0), np.exp(0.5 * np.log(a) + 0.5 * np.log(b))), "вес 0 сдвигает ENS"


def inv_key_depends_on_code() -> None:
    assert store.key_of("H31", 42, 2019, "d", "c1") != store.key_of("H31", 42, 2019, "d", "c2"), "ключ ряда не зависит от кода"


def test_invariants_hold_on_real_code(world, fast):
    pr, X, y = world
    inv_future_targets_ignored(pr, X, y)
    inv_thin_no_leak(pr)
    inv_bag_by_dates(pr, y)
    inv_weight_zero_is_ens()
    inv_key_depends_on_code()


def test_mutant_year_y_minus_1_in_training_is_caught(world, fast, monkeypatch):
    pr, X, y = world
    real = eng.make_split

    def leaky(p, year, spec):
        fit, es, test, ref = real(p, year, spec)
        return p.index[p["tp"] <= pd.Timestamp(year - 1, 12, 31)].to_numpy(), es, test, ref
    monkeypatch.setattr(M.eng, "make_split", leaky)
    monkeypatch.setattr(M, "check_window", lambda *a, **k: None)  # и защита шага снята: ловит уже инвариант на данных
    with pytest.raises(AssertionError):
        inv_future_targets_ignored(pr, X, y)
    print("MUTANT-CAUGHT: год Y−1 в обучении")


def test_mutant_thinning_over_whole_panel_is_caught(world, monkeypatch):
    pr, _, _ = world
    monkeypatch.setattr(M, "thin_classes", lambda p, fit, step=M.THIN: [p.index[M.date_codes(p) % step == j].to_numpy() for j in range(step)])
    with pytest.raises(AssertionError):
        inv_thin_no_leak(pr)
    print("MUTANT-CAUGHT: прореживание с утечкой")


def test_mutant_bagging_by_rows_is_caught(world, monkeypatch):
    pr, _, y = world

    def by_rows(inv, frac, seed):
        def obj(y_true, y_pred):
            m = (np.random.default_rng(seed).random(len(inv)) < frac).astype(float)
            return (np.asarray(y_pred) - np.asarray(y_true)) * m, m
        return obj
    monkeypatch.setattr(M, "date_bag_objective", by_rows)
    with pytest.raises(AssertionError):
        inv_bag_by_dates(pr, y)
    print("MUTANT-CAUGHT: bagging по строкам")


def test_mutant_weight_zero_not_zero_is_caught(monkeypatch):
    real = ens.ens3
    monkeypatch.setattr(ens, "ens3", lambda f3_, mon, x, w: real(f3_, mon, x, 1 / 3 if w == 0.0 else w))
    with pytest.raises(AssertionError):
        inv_weight_zero_is_ens()
    print("MUTANT-CAUGHT: вес 0 ≠ 0")


def test_mutant_key_without_code_is_caught(monkeypatch):
    real = store.key_of
    monkeypatch.setattr(store, "key_of", lambda m, s, y, d, code=None: real(m, s, y, d, "fixed"))
    with pytest.raises(AssertionError):
        inv_key_depends_on_code()
    print("MUTANT-CAUGHT: ключ без хэша кода")
