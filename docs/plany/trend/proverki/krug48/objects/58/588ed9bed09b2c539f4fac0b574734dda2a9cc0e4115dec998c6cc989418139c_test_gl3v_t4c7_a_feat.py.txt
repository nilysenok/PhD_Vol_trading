"""Р5-C7A, K7-3: блоки C7 h1 — известный ответ, PIT (порча после d не меняет признаки дня d), сдвиг 252 и перестановки блоками без `np.roll`."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import feat_h1 as FE

ts = pd.Timestamp


def test_pit_pct_known_answer_ties_and_short_history():
    got = FE.pit_pct(np.array([3.0, 1.0, 2.0, 2.0, 5.0, 4.0]), min_hist=2)
    assert list(got) == pytest.approx([0.5, 0.5, 0.5, 0.5, 1.0, 0.8])  # i=2: (1 + 0)/2; i=3: (1 + ½)/3; i=4: все прошлые меньше; i=5: 4/5


def test_pit_pct_excludes_current_day_and_nan():
    v = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    assert FE.pit_pct(v, min_hist=4)[4] == 1.0  # день сам в окно сравнения не входит (с ним было бы 0,9)
    w = np.array([1.0, np.nan, 2.0, 3.0])
    got = FE.pit_pct(w, min_hist=2)
    assert got[1] == 0.5 and got[3] == 1.0  # NaN не попал в историю: прошлых значений 2 (1 и 2), оба меньше 3


def test_pit_pct_default_needs_250_prior_sessions():
    rng = np.random.default_rng(1)
    v = rng.lognormal(size=300)
    got = FE.pit_pct(v)
    assert (got[:250] == 0.5).all() and got[250] != 0.5
    for i in (250, 299):
        p = v[:i]
        assert got[i] == pytest.approx(((p < v[i]).sum() + 0.5 * (p == v[i]).sum()) / i, abs=0)


def test_pit_pct_future_corruption_does_not_change_past():
    rng = np.random.default_rng(2)
    v = rng.lognormal(size=400)
    w = v.copy()
    w[330:] *= 1000.0
    assert (FE.pit_pct(v)[:330] == FE.pit_pct(w)[:330]).all()


def mk_frame(n=8, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=n + 2)
    fr = pd.DataFrame({"ticker": "A", "date": days[:n], "tp": days[1:n + 1], "y": np.exp(rng.normal(size=n)), "lk": rng.normal(size=n)})
    fr.attrs["h"] = 1
    store = pd.DataFrame({"ticker": "A", "date": days, "xD": rng.uniform(1, 3, n + 2), "z2": rng.normal(size=n + 2), "z3": rng.normal(size=n + 2), "xWs": rng.normal(size=n + 2)})
    rv = pd.DataFrame({"ticker": "A", "date": days, "rv": np.exp(rng.normal(size=n + 2))})
    return fr, store, rv, days


def test_surprise_known_answer_dated_by_tplus():
    fr, _, _, days = mk_frame(3)
    z = FE.surprise(fr)
    for k in range(3):
        assert z["date"].iloc[k] == fr["tp"].iloc[k] and z["z1"].iloc[k] == pytest.approx(np.log(fr["y"].iloc[k]) - fr["lk"].iloc[k])
    h5 = fr.copy()
    h5.attrs["h"] = 5
    with pytest.raises(ValueError):  # SUR определён только на h = 1
        FE.surprise(h5)


def test_blocks_take_store_row_of_the_same_day_and_z1_from_previous_row():
    fr, store, rv, days = mk_frame()
    B = FE.blocks(fr, store, rv)
    for k in range(len(fr)):
        s = store[store["date"] == fr["date"].iloc[k]].iloc[0]
        assert (B["er"].iloc[k], B["z2"].iloc[k], B["z3"].iloc[k], B["ws"].iloc[k]) == (s["xD"], s["z2"], s["z3"], s["xWs"])
    assert np.isnan(B["z1"].iloc[0])
    for k in range(1, len(fr)):  # строка k − 1 выпущена на закрытии d_{k−1} и целится в день d_k
        assert B["z1"].iloc[k] == pytest.approx(np.log(fr["y"].iloc[k - 1]) - fr["lk"].iloc[k - 1])
    assert (B["r"] == 0.5).all() and (B["rt"] == 0.0).all()  # меньше 250 прошлых сессий


def test_blocks_pit_corruption_after_cutoff_does_not_change_earlier_days():
    fr, store, rv, days = mk_frame(40, 3)
    c = days[25]
    B0 = FE.blocks(fr, store, rv)
    fr2 = fr.copy()
    late = fr2["tp"] > c  # строки ядра, закрывающиеся после c
    fr2.loc[late, "y"] *= 50.0
    fr2.loc[late, "lk"] += 3.0
    st2, rv2 = store.copy(), rv.copy()
    st2.loc[st2["date"] > c, ["xD", "z2", "z3", "xWs"]] += 100.0
    rv2.loc[rv2["date"] > c, "rv"] *= 1000.0
    fr2.attrs["h"] = 1
    B1 = FE.blocks(fr2, st2, rv2)
    m = (fr["date"] <= c).to_numpy()
    cols = ["er", "z2", "z3", "z1", "ws", "r", "rt"]
    assert np.allclose(B0.loc[m, cols].to_numpy(float), B1.loc[m, cols].to_numpy(float), equal_nan=True, rtol=0, atol=0)
    assert not np.allclose(B0.loc[~m, "er"], B1.loc[~m, "er"])  # порча действительно дошла до строк после c


def test_percentile_table_uses_history_before_d_only():
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2015-01-01", periods=300)
    rv = pd.DataFrame({"ticker": "A", "date": days, "rv": rng.lognormal(size=300)})
    t = FE.percentile_table(rv)
    x, p = rv["rv"].to_numpy(), t["r"].to_numpy()
    assert p[290] == pytest.approx(((x[:290] < x[290]).sum() + 0.5 * (x[:290] == x[290]).sum()) / 290)


def test_standardize_known_answer_per_ticker_ddof1_clip_nan_and_mask():
    a = np.array([1.0, 2.0, 3.0, 4.0, 1000.0, np.nan])
    b = 10.0 * a
    X = np.column_stack([np.r_[a, b], np.r_[a, b] * 0 + 7.0, np.r_[np.arange(6), np.arange(6)] * 1.0])  # столбцы: x, константа, r̃ (не стандартизуется)
    tk = np.repeat([0, 1], 6)
    mask = np.tile([True, True, True, True, False, False], 2)  # T: первые четыре строки каждой бумаги
    out = FE.standardize(X, tk, mask)
    mu, s = 2.5, np.std([1, 2, 3, 4], ddof=1)
    assert out[:4, 0] == pytest.approx((np.array([1, 2, 3, 4]) - mu) / s)
    assert out[4, 0] == 4.0 and out[5, 0] == 0.0  # выброс вне T обрезан до +4, NaN → 0
    assert out[6:10, 0] == pytest.approx(out[:4, 0])  # масштаб бумаги не переносится: у каждой своя стандартизация
    assert (out[:, 1] == 0.0).all()  # константа (s = 0) → 0
    assert (out[:, 2] == X[:, 2]).all()  # r̃ — без стандартизации


def test_standardize_uses_only_mask_rows_not_whole_sample():
    x = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [100.0, 0.0]])
    tk = np.zeros(4, int)
    full = FE.standardize(x, tk, np.ones(4, bool))
    part = FE.standardize(x, tk, np.array([True, True, True, False]))
    assert part[:3, 0] == pytest.approx([-1.0, 0.0, 1.0]) and not np.allclose(full[:3, 0], part[:3, 0])


def test_shift_block_known_answer_no_wraparound_and_not_roll():
    n, k = 10, 3
    x = np.arange(2 * n, dtype=float).reshape(-1, 1) + 1.0
    tk = np.tile([0, 1], n)  # строки бумаг чередуются
    out = FE.shift_block(x, tk, k)
    for t in (0, 1):
        i = np.flatnonzero(tk == t)
        assert np.isnan(out[i[:k], 0]).all() and (out[i[k:], 0] == x[i[:-k], 0]).all()
        assert not np.isin(out[i[:k], 0], x[i[-k:], 0]).any()  # значения конца ряда не попали в начало
    assert np.isnan(FE.shift_block(x, tk, 100)).all()  # ряд короче сдвига — всё NaN, без переноса
    assert FE.SHIFT == 252
    y, ty = np.arange(300, dtype=float).reshape(-1, 1), np.zeros(300, int)
    d = FE.shift_block(y, ty)  # по умолчанию — 252 сессии бумаги
    assert np.isnan(d[:252]).all() and d[252, 0] == 0.0 and d[299, 0] == 47.0


def test_perm_index_is_a_block_permutation_deterministic_and_seeded():
    idx = FE.perm_index(50, 7)
    assert sorted(idx) == list(range(50)) and (idx == FE.perm_index(50, 7)).all()
    runs = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)
    assert all(len(r) <= 22 and (np.diff(r) == 1).all() for r in runs)  # внутри блока порядок сохранён
    allp = [tuple(FE.perm_index(100, s)) for s in range(1, 20)]
    assert len(set(allp)) > 1 and all(sorted(p) == list(range(100)) for p in allp)
    assert FE.perm_index(0, 1).size == 0 and (FE.perm_index(22, 1) == np.arange(22)).all()


def test_perm_block_rows_stay_joint_and_tickers_do_not_mix():
    n = 60
    base = np.arange(n, dtype=float)
    X = np.column_stack([np.r_[base, 1000 + base], np.r_[10 * base, 10 * (1000 + base)]])
    tk = np.repeat([0, 1], n)
    out = FE.perm_block(X, tk, 3)
    assert (out[:, 1] == 10 * out[:, 0]).all()  # столбцы переставлены совместно
    assert sorted(out[:n, 0]) == list(base) and sorted(out[n:, 0]) == list(1000 + base)
    assert not np.array_equal(out, X)
    assert not np.array_equal(FE.perm_block(X, tk, 3), FE.perm_block(X, tk, 4))
    assert "ell" not in FE.COLS  # ℓ не входит в переставляемые блоки (контроль не трогает ядро и ℓ)
