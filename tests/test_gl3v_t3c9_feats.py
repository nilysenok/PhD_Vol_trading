"""T3, цикл 9 (h22): известные ответы, причинность (PIT) и мутанты механизмов AG / MK / LV и контролей к2 (`t3c9.feats`, синтетика, без сети и без записи)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3c9 import feats

N = 700  # длиннее окна 504 (минимум 252 наблюдения), чтобы уровень не был целиком NaN


def _panel(seed=0, tick=("A", "B", "C")):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", periods=N)
    rows = [pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(rng.normal(0, 0.5, N))}) for t in tick]
    return pd.concat(rows, ignore_index=True)


def _changed(fn, panel, j, cols):
    """Номера строк (внутри бумаги A), у которых значение функции изменилось после возмущения RV строки j бумаги A (индекс = позиция в панели)."""
    p2 = panel.copy()
    p2.loc[j, "rv"] *= 7.0
    a, b = fn(panel), fn(p2)
    ch = ~np.isclose(a[list(cols)].to_numpy(float), b[list(cols)].to_numpy(float), equal_nan=True).all(axis=1)
    return set(np.flatnonzero(ch & (panel["ticker"] == "A").to_numpy()))


def test_block_targets_known_answer_ramp_and_identity():
    p = pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=40), "ticker": "A", "rv": np.arange(1.0, 41.0)})
    B = feats.block_targets(p)
    t = 3  # RV = t+1 в позиции t: ближний = RV[t+1..t+5] = 5..9 → 7; дальний = RV[t+6..t+22] = 10..26 → 18
    assert B["yn"].iloc[t] == 7.0 and B["yf"].iloc[t] == 18.0
    assert B["yn"].iloc[-5:].isna().all() and B["yf"].iloc[-22:].isna().all()  # хвост — NaN, не подстановка
    ok = B["yf"].notna()
    yc = p["rv"].rolling(22).mean().shift(-22)  # среднее RV за [t+1, t+22] — то же, что yc22 панели (data._add_targets)
    assert np.allclose((feats.W_NEAR * B["yn"] + feats.W_FAR * B["yf"])[ok], yc[ok], rtol=1e-12, atol=0)
    assert feats.W_NEAR + feats.W_FAR == pytest.approx(1.0)


def test_block_targets_pit_last_session_is_t_plus_22_and_mutation_is_caught():
    p = _panel()
    j = 60
    ch = _changed(feats.block_targets, p, j, ("yn", "yf"))
    assert ch == set(range(j - 22, j)), "цель строки i зависит только от RV сессий i+1…i+22"
    mut = lambda q: q[["date", "ticker"]].assign(yf=q.groupby("ticker", sort=False)["rv"].transform(lambda s: s.rolling(17).mean().shift(-23)))  # noqa: E731  мутация: RV после t⁺
    mut_ch = _changed(mut, p, j, ("yf",))
    assert (j - 23) in mut_ch, "мутант с RV после t⁺ обязан отличаться от честного множества строк"


@pytest.mark.parametrize("fn,cols", [(feats.market_features, feats.MK_COLS), (feats.level_features, feats.LV_COLS)])
def test_features_pit_row_t_does_not_see_t_plus_one(fn, cols):
    p = _panel(1)
    p = pd.concat([p, p.assign(ticker="D", rv=p["rv"] * 3.0)], ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    j = int(np.flatnonzero((p["ticker"] == "A").to_numpy())[N // 2])
    ch = _changed(fn, p, j, cols)
    pos = [int(np.flatnonzero((p["ticker"] == "A").to_numpy()).tolist().index(i)) for i in ch]
    assert pos and min(pos) >= N // 2, "значение строки t зависит только от RV сессий ≤ t"
    if fn is feats.level_features:  # мутация «уровень с днём d+1»: окно сдвинуто на сессию вперёд — отличается на строке до возмущения
        sh = lambda q: fn(q.assign(rv=q.groupby("ticker", sort=False)["rv"].shift(-1).fillna(1.0)))  # noqa: E731
        ch2 = _changed(sh, p, j, cols)
        assert min(int(np.flatnonzero((p["ticker"] == "A").to_numpy()).tolist().index(i)) for i in ch2) < N // 2


def test_market_feature_with_own_ticker_of_next_day_is_caught():
    p = _panel(2)
    mut = lambda q: feats.market_features(q.assign(rv=q.groupby("ticker", sort=False)["rv"].shift(-1).fillna(1.0)))  # noqa: E731  мутация: бумага дня d+1
    j = 40
    ch = _changed(mut, p, j, feats.MK_COLS)
    assert min(ch) < j


def test_market_known_answer_two_tickers():
    d = pd.bdate_range("2017-01-02", periods=30)
    p = pd.concat([pd.DataFrame({"date": d, "ticker": "A", "rv": np.e ** 1.0}), pd.DataFrame({"date": d, "ticker": "B", "rv": np.e ** 3.0})], ignore_index=True)
    F = feats.market_features(p)
    a = F[F["ticker"] == "A"].reset_index(drop=True)
    assert np.allclose(a.loc[25, ["mk_d", "mk_w", "mk_m"]].to_numpy(float), 2.0, atol=1e-8)  # (1 + 3) / 2
    assert np.isclose(a.loc[25, "dv_w"], 1.0 - 2.0, atol=1e-8) and np.isclose(a.loc[25, "dv_m"], -1.0, atol=1e-8)
    assert a["mk_m"].iloc[:21].isna().all() and a["mk_m"].iloc[21:].notna().all()  # окно 22 даты — раньше NaN, не нуль


def test_level_known_answer_min_periods_and_gap():
    n = 600
    p = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=n), "ticker": "A", "rv": np.exp(np.r_[np.zeros(n - 22), np.full(22, 2.0)])})
    F = feats.level_features(p)
    assert F["lv252"].iloc[:125].isna().all() and F["lv252"].iloc[125:].notna().all() and F["lv504"].iloc[:251].isna().all() and F["lv504"].iloc[251:].notna().all()
    assert np.isclose(F["lv252"].iloc[-1], 2.0 * 22 / 252, atol=1e-8) and np.isclose(F["gp252"].iloc[-1], 2.0 - 2.0 * 22 / 252, atol=1e-8)
    assert np.isclose(F["lv504"].iloc[-1], 2.0 * 22 / 504, atol=1e-8)


def test_controls_lag_zero_is_identity_shift_changes_and_never_crosses_tickers():
    p = _panel(3)
    for fn, cols in ((feats.market_features, feats.MK_COLS), (feats.level_features, feats.LV_COLS)):
        base, same, sh = fn(p), fn(p, 0), fn(p, 63)
        assert np.array_equal(base[list(cols)].to_numpy(), same[list(cols)].to_numpy(), equal_nan=True)
        assert not np.allclose(base[list(cols)].to_numpy(), sh[list(cols)].to_numpy(), equal_nan=True)
    x = np.arange(12.0)
    g = np.array(list("AAAAABBBBBBB"))
    r = feats.roll_within(x, g, 2)
    assert set(r[:5]) == set(x[:5]) and set(r[5:]) == set(x[5:]) and not np.array_equal(r, x)  # внутри групп, не между ними
    lv = feats.level_features(p, 40)  # уровень бумаги сдвигается внутри бумаги: мультимножество значений бумаги то же
    for t in "ABC":
        a, b = feats.level_features(p)[lambda z: z["ticker"] == t], lv[lambda z: z["ticker"] == t]
        assert np.allclose(np.sort(a["lv252"].dropna().to_numpy()), np.sort(b["lv252"].dropna().to_numpy()))


def test_lags_declared_rule_and_permutation_p_known_answer():
    lg = feats.lags(1500)
    assert lg[0] == 252 and len(lg) == 20 and len(set(lg)) == 20 and all(252 <= v <= 1500 - 252 for v in lg) and lg == feats.lags(1500)
    assert feats.p_perm(0.5, [0.6] * 20) == (0, 1 / 21)
    assert feats.p_perm(0.5, [0.5, 0.4] + [0.9] * 18) == (2, 3 / 21)  # равенство засчитано как «не хуже»; p с «+1»


def test_attach_keeps_row_order_and_refuses_duplicates():
    p = _panel(4)
    pr = p.iloc[::-1].reset_index(drop=True)
    F = feats.market_features(p)
    v = feats.attach(pr, F, ("mk_d",))
    exp = F.set_index(["date", "ticker"]).loc[list(zip(pr["date"], pr["ticker"])), "mk_d"].to_numpy()
    assert np.allclose(v[:, 0], exp, equal_nan=True)
    with pytest.raises(Exception):
        feats.attach(pr, pd.concat([F, F]), ("mk_d",))
