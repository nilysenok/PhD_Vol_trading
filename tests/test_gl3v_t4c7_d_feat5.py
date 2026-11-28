"""Р5-C7D, K7-6: блоки C7 h5 — известный ответ, окна ровно заданной длины, PIT (порча после d не меняет признаки дня d), сдвиг 252 и перестановки без переноса."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import cp_decomp as CD, feat_h5 as F5

N, TK = 420, ("AAA", "BBB")
DATES = pd.bdate_range("2018-01-01", periods=N)


def tab(seed=0, cols=("xD", "z2", "z3", "xWs")):
    rng = np.random.default_rng(seed)
    return pd.concat([pd.DataFrame({"ticker": t, "date": DATES, **{c: rng.normal(size=N) for c in cols}}) for t in TK], ignore_index=True)


def synth(seed=0):
    rng = np.random.default_rng(seed)
    store = tab(seed)
    rv = pd.concat([pd.DataFrame({"ticker": t, "date": DATES, "rv": rng.lognormal(size=N)}) for t in TK], ignore_index=True)
    px = pd.concat([pd.DataFrame({"ticker": t, "date": DATES, "px": 100 * np.exp(np.cumsum(0.01 * rng.normal(size=N)))}) for t in TK], ignore_index=True)
    cp = pd.concat([pd.DataFrame({"ticker": t, "date": DATES, "c": rng.lognormal(size=N), "p": rng.lognormal(size=N), "ok": True}) for t in TK], ignore_index=True)
    return store, rv, px, cp


def build(store, rv, px, cp):
    fr = store[["ticker", "date"]].copy()
    return F5.blocks5(fr, store, rv, CD.shares(cp.assign(u=0.0, rv=1.0)), px)


def corrupt(df, cut, cols):
    out, m = df.copy(), df["date"] > cut
    out.loc[m, list(cols)] = 1e6 * np.random.default_rng(7).random((int(m.sum()), len(cols)))
    return out


def test_roll_mean_known_answer_skips_nan_and_needs_min_values():
    d = pd.DataFrame({"ticker": "A", "date": DATES[:8], "v": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan, np.nan, 8.0]})
    got = F5.roll_mean(d, "v", 5, 3).to_numpy()
    assert np.isnan(got[:4]).all()  # окно d − 4…d неполное
    assert got[4] == pytest.approx((1 + 2 + 4 + 5) / 4)  # NaN пропущен
    assert got[5] == pytest.approx((2 + 4 + 5) / 3)  # ровно 3 значения
    assert np.isnan(got[6])  # 2 значения < 3
    assert got[7] == pytest.approx((4 + 5 + 8) / 3)


def test_roll_mean_window_is_exactly_five_ending_at_d_and_per_ticker():
    d = pd.concat([pd.DataFrame({"ticker": t, "date": DATES[:30], "v": 0.0}) for t in TK], ignore_index=True)
    d.loc[10, "v"] = 5.0  # всплеск в бумаге AAA, строка 10
    got = F5.roll_mean(d, "v", 5, 3).to_numpy()
    assert (got[10:15] == 1.0).all() and (got[:10] == 0.0)[4:10].all() and (got[15:30] == 0.0).all()  # затронуты ровно d…d + 4; без d − 1 и d + 5
    assert (got[30:] == 0.0)[4:].all()  # другая бумага не затронута


def test_cmp_block_known_answer_and_incomplete_rows_are_nan():
    cp = pd.DataFrame({"ticker": "A", "date": DATES[:3], "c": [2.0, 4.0, -1.0], "p": [1.0, 1.0, 1.0], "c_bar": [1.0, 2.0, 1.0], "p_bar": [2.0, 1.0, 1.0],
                       "s_c": [0.5, 0.8, 0.01], "ok": [True, False, True]})
    b = F5.cmp_block(cp)
    assert b.loc[0, "xc"] == pytest.approx(np.log(2.0)) and b.loc[0, "xp"] == pytest.approx(np.log(0.5)) and b.loc[0, "xs"] == pytest.approx(0.0)
    assert b.loc[1, ["xc", "xp"]].isna().all() and b.loc[1, "xs"] == pytest.approx(np.log(4.0))  # день не ok: x_c, x_p — NaN (мутант «ok игнорируется» ловится)
    assert np.isnan(b.loc[2, "xc"]) and b.loc[2, "xs"] == pytest.approx(np.log(0.01 / 0.99))  # c ≤ 0 — NaN


def test_leverage_known_answer_fifth_session_back_and_floor_at_zero():
    px = pd.concat([pd.DataFrame({"ticker": "A", "date": DATES[:8], "px": [100, 101, 102, 103, 104, 90, 110, 100.0]}),
                    pd.DataFrame({"ticker": "B", "date": DATES[:8], "px": np.arange(1, 9, dtype=float)})], ignore_index=True)
    lv = F5.leverage(px)["lev"].to_numpy()
    assert np.isnan(lv[:5]).all() and np.isnan(lv[8:13]).all()  # первые 5 сессий каждой бумаги
    assert lv[5] == pytest.approx(np.log(90 / 100)) and lv[6] == 0.0 and lv[7] == pytest.approx(np.log(100 / 102) * 0 + min(np.log(100 / 102), 0))
    assert (lv[13:] == 0.0).all()  # рост — ноль, не положительное значение


def brute_rt(rv, i):
    w = pd.Series(rv).rolling(5).mean().to_numpy()
    past = w[:i][np.isfinite(w[:i])]
    if not np.isfinite(w[i]) or len(past) < 250:
        return 0.0
    return ((past < w[i]).sum() + 0.5 * (past == w[i]).sum()) / len(past) - 0.5


def test_rw_pct_equals_bruteforce_excludes_day_d_and_is_pit():
    rng = np.random.default_rng(3)
    rv = rng.lognormal(size=N)
    df = pd.DataFrame({"ticker": "A", "date": DATES, "rv": rv})
    got = F5.rw_pct(df)["rt"].to_numpy()
    for i in (3, 100, 254, 255, 300, 419):
        assert got[i] == pytest.approx(brute_rt(rv, i), abs=1e-12)
    assert (got[:254] == 0.0).all() and got[300] != 0.0  # < 250 прошлых средних — 0,5 (r̃ = 0)
    w = rv.copy()
    w[330:] *= 1000.0
    assert (F5.rw_pct(df.assign(rv=w))["rt"].to_numpy()[:330] == got[:330]).all()  # будущее не меняет прошлое


def test_blocks5_pit_corruption_after_d_does_not_change_blocks_of_d():
    store, rv, px, cp = synth()
    cut = DATES[330]
    base = build(store, rv, px, cp)
    bad = build(corrupt(store, cut, ("xD", "z2", "z3", "xWs")), corrupt(rv, cut, ("rv",)), corrupt(px, cut, ("px",)), corrupt(cp, cut, ("c", "p")))
    pd.testing.assert_frame_equal(base[base["date"] <= cut], bad[bad["date"] <= cut])
    assert not base[base["date"] > cut][list(F5.COLS5[:-1])].equals(bad[bad["date"] > cut][list(F5.COLS5[:-1])])  # порча действительно меняет будущее


@pytest.mark.parametrize("col", ["xD", "z2", "z3", "xWs"])
def test_blocks5_each_agg_column_uses_only_five_sessions_up_to_d(col):
    store, rv, px, cp = synth(1)
    key = {"xD": "er", "z2": "z2", "z3": "z3", "xWs": "ws"}[col]
    B = build(store, rv, px, cp)
    g = store[store["ticker"] == "AAA"].reset_index(drop=True)
    for i in (4, 100, 300):
        assert B[(B["ticker"] == "AAA") & (B["date"] == DATES[i])][key].iloc[0] == pytest.approx(g[col].iloc[i - 4:i + 1].mean())


def test_shift252_has_no_wraparound_and_equals_lag():
    n = 300
    tk = np.repeat([0, 1], n)
    X = np.column_stack([np.arange(2 * n, dtype=float), -np.arange(2 * n, dtype=float)])
    S = F5.shift252(X, tk)
    for t in (0, 1):
        i = np.flatnonzero(tk == t)
        assert np.isnan(S[i[:252]]).all()  # np.roll вернул бы сюда конец ряда
        assert (S[i[252:]] == X[i[:-252]]).all()
    assert F5.shift252(X, tk)[0, 0] != X[-1, 0]  # 251 и перенос отличались бы


def test_perm22_keeps_blocks_inside_ticker_and_changes_with_seed():
    n = 100
    tk = np.repeat([0, 1], n)
    X = np.column_stack([np.arange(2 * n, dtype=float), np.arange(2 * n, dtype=float) * 2])
    P = F5.perm22(X, tk, 5)
    for t in (0, 1):
        i = np.flatnonzero(tk == t)
        assert sorted(P[i, 0]) == sorted(X[i, 0])  # значения бумаги не уходят в другую
        assert (P[i, 1] == 2 * P[i, 0]).all()  # столбцы переставлены вместе
        s = P[i, 0] - i[0]  # номер источника внутри бумаги
        assert int((np.diff(s) != 1).sum()) <= 4  # 5 блоков (4 по 22 и хвост 12): разрывов порядка не больше 4, внутри блока порядок сохранён
        assert (s[np.flatnonzero(np.diff(s) != 1) + 1] % 22 == 0).all()  # блок начинается с границы 22 исходного ряда
    assert not (P == F5.perm22(X, tk, 6)).all() and (P == F5.perm22(X, tk, 5)).all()


def test_design5_standardizes_by_ticker_pool_and_leaves_last_column():
    store, rv, px, cp = synth(2)
    B = build(store, rv, px, cp)
    mask = (B["date"] <= DATES[300]).to_numpy()
    Z = F5.design5(B, mask)
    assert Z.shape == (len(B), 9) and np.isfinite(Z).all() and np.abs(Z[:, :8]).max() <= 4.0
    a = np.flatnonzero((B["ticker"] == "AAA").to_numpy() & mask & np.isfinite(B["er"].to_numpy()))
    assert Z[a, 3].std(ddof=1) == pytest.approx(1.0, abs=0.05)
    assert (Z[:, 8] == B["rt"].to_numpy()).all()
