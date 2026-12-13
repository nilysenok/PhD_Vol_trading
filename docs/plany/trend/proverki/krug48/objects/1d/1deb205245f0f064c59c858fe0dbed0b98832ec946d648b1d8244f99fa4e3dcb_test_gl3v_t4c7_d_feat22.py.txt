"""Р5-C7D, K7-6: медленные блоки C7 h22 — окно ровно 22 сессии, не меньше 15 значений, PIT, стандартизация трёх блоков, перестановки блоками по 66."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import cp_decomp as CD, feat_h22 as F22
from tests.test_gl3v_t4c7_d_feat5 import DATES, N, TK, corrupt, synth


def build(store, cp):
    fr = store[["ticker", "date"]].copy()
    return F22.blocks22(fr, store, CD.shares(cp.assign(u=0.0, rv=1.0)))


def test_window_is_exactly_22_sessions_ending_at_d():
    store, _, _, cp = synth(4)
    z = store.assign(xD=0.0)
    z.loc[100, "xD"] = 22.0  # AAA, строка 100
    B = build(z, cp)
    g = B[B["ticker"] == "AAA"].reset_index(drop=True)
    assert (g.loc[100:121, "er"] == 1.0).all() and g.loc[99, "er"] == 0.0 and g.loc[122, "er"] == 0.0  # d…d + 21 — и ни дня до, ни дня после
    assert (B[B["ticker"] == "BBB"]["er"].dropna() == 0.0).all()


def test_min_15_values_and_first_21_rows_are_nan():
    store, _, _, cp = synth(5)
    g = store[store["ticker"] == "AAA"].index
    first = build(store, cp).query("ticker == 'AAA'").reset_index(drop=True)
    assert first.loc[:20, "ws"].isna().all() and np.isfinite(first.loc[21, "ws"])
    for n_nan, expect_finite in ((7, True), (8, False)):  # окно строки 40: 19…40; 22 − 7 = 15 значений достаточно, 14 — нет
        s = store.copy()
        s.loc[g[19:19 + n_nan], "xWs"] = np.nan
        got = build(s, cp).query("ticker == 'AAA'").reset_index(drop=True).loc[40, "ws"]
        assert bool(np.isfinite(got)) is expect_finite


def test_blocks22_pit_corruption_after_d_does_not_change_blocks_of_d():
    store, _, _, cp = synth(6)
    cut = DATES[330]
    base = build(store, cp)
    bad = build(corrupt(store, cut, ("xD", "xWs")), corrupt(cp, cut, ("c", "p")))
    pd.testing.assert_frame_equal(base[base["date"] <= cut], bad[bad["date"] <= cut])
    assert not base[base["date"] > cut]["xs"].equals(bad[bad["date"] > cut]["xs"])


def test_xs_is_logit_of_share_over_22_rows_up_to_d_known_answer():
    store, _, _, cp = synth(7)
    c = cp[cp["ticker"] == "AAA"].reset_index(drop=True)
    B = build(store, cp)
    a = B[B["ticker"] == "AAA"].reset_index(drop=True)
    for i in (21, 150):
        sc, sp = c["c"].iloc[i - 21:i + 1].sum(), c["p"].iloc[i - 21:i + 1].sum()
        assert a.loc[i, "xs"] == pytest.approx(np.log((sc / (sc + sp)) / (1 - sc / (sc + sp))))
    assert np.isnan(a.loc[20, "xs"])  # окно из 21 строки неполное


def test_design22_standardizes_all_three_blocks_and_clips():
    store, _, _, cp = synth(8)
    B = build(store, cp)
    mask = (B["date"] <= DATES[300]).to_numpy()
    Z = F22.design22(B, mask)
    assert Z.shape == (len(B), 3) and np.isfinite(Z).all() and np.abs(Z).max() <= 4.0
    a = np.flatnonzero((B["ticker"] == "AAA").to_numpy() & mask & B["er"].notna().to_numpy())
    assert Z[a, 0].std(ddof=1) == pytest.approx(1.0, abs=0.05) and Z[a, 2].std(ddof=1) == pytest.approx(1.0, abs=0.05)  # r̃ нет: последний столбец тоже стандартизован


def test_perm66_blocks_of_66_and_shift252_without_wrap():
    n = 200
    tk = np.repeat([0, 1], n)
    X = np.arange(2 * n, dtype=float)[:, None]
    P = F22.perm66(X, tk, 3)
    for t in (0, 1):
        i = np.flatnonzero(tk == t)
        s = P[i, 0] - i[0]
        assert sorted(s) == list(range(n)) and int((np.diff(s) != 1).sum()) <= 3  # 4 блока: 66, 66, 66, 2
        assert (s[np.flatnonzero(np.diff(s) != 1) + 1] % 66 == 0).all()
    assert np.isnan(F22.shift252(np.arange(600.0)[:, None], np.repeat([0, 1], 300))[:252]).all()
