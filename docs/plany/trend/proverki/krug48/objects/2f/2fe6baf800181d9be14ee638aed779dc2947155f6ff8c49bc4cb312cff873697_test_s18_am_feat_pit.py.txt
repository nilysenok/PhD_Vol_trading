"""AM-FEAT: PIT признаков (S_AM_SPEC разд. 8; гейт F.G3; AM-M1). Порча баров после d 18:40 и порча компонент C сессий > d не меняет ни одной
колонки строк r <= d побитно (виды AM и AMP); положительный контроль — порча самой сессии d меняет строку d. Боевой путь `am_feat.build`."""
import numpy as np
import pandas as pd
import pytest

import s18_am_feat_helpers as H
import test_s18_am_data_h as DH
from models_v2.s18 import cm_feat as CF

DATES = (700, 1500, 2300, 2900, 3050)  # индексы сессий (seed 0: фиксированный набор в D_M-диапазоне и вне)


@pytest.fixture(scope="module")
def bars():
    return DH.raw_bars()


@pytest.fixture(scope="module")
def tab():
    return CF.load_c()


@pytest.fixture(scope="module")
def base():
    return {k: H.mod().build(k) for k in ("AM", "AMP")}


def corrupt_tab(tab, d, include_d, seed):
    rng = np.random.default_rng(seed)
    t = tab.copy()
    sel = (t.index >= d) if include_d else (t.index > d)
    for c in ("rv_common", "rv_specific", "rv_uncovered", "rv"):
        t.loc[sel, c] = t.loc[sel, c].to_numpy(float) * rng.uniform(0.3, 8.0, int(sel.sum()))
    return t


def same_upto(a, b, d):
    x, y = a.loc[:d].to_numpy(float), b.loc[:d].to_numpy(float)
    return np.array_equal(x, y, equal_nan=True)


@pytest.mark.parametrize("i", DATES)
@pytest.mark.parametrize("kind", ("AM", "AMP"))
def test_corruption_after_d_does_not_change_rows_up_to_d_bitwise_am_m1(base, bars, tab, i, kind):
    d = base[kind].index[i]
    rng = np.random.default_rng(i)
    got = H.mod().build(kind, bars=DH.corrupt_after(bars, d, rng=rng), tab=corrupt_tab(tab, d, False, i))
    assert same_upto(got, base[kind], d), kind
    assert not same_upto(got, base[kind], base[kind].index[-1])  # порча действительно дошла до поздних строк


@pytest.mark.parametrize("i", (700, 2900))
def test_positive_control_corruption_of_session_d_changes_row_d(base, bars, tab, i):
    d = base["AM"].index[i]
    got = H.mod().build("AM", bars=DH.corrupt_after(bars, d, factor=6.0, include_d=True), tab=corrupt_tab(tab, d, True, i))
    assert not np.array_equal(got.loc[d].to_numpy(float), base["AM"].loc[d].to_numpy(float), equal_nan=True)
    assert same_upto(got, base["AM"], base["AM"].index[i - 1])  # а строки до d не тронуты


def test_bars_only_corruption_after_d_changes_hours_not_before_positive_control(base, bars, tab):
    """Порча только баров (без таблицы C) строки > d: часы a_r при r > d меняются, поэтому окна строк > d меняются — проверка, что тест не слепой."""
    d = base["AM"].index[2300]
    got = H.mod().build("AM", bars=DH.corrupt_after(bars, d, factor=5.0))
    assert same_upto(got, base["AM"], d)
    assert not np.allclose(got.loc[d:, "c_m"].to_numpy(float)[1:], base["AM"].loc[d:, "c_m"].to_numpy(float)[1:], equal_nan=True)
