"""Р4-STAT: ряд D_t, лаг, Ньюи–Уэст, HLN — известные ответы (толкование (45)); тесты в сеть не ходят."""
import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.stat import core, series as S


def frames(n_dates=120, seed=0, shift_a=0.0):
    """Две модели на одних ключах: 17 бумаг, у бумаг разное число строк (n_i различны)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n_dates)
    ra, rb = [], []
    for k in range(17):
        ds = dates if k % 3 else dates[: n_dates - 2 * k]
        rv = rng.uniform(0.5, 2.0, len(ds))
        for out, sh in ((ra, shift_a), (rb, 0.0)):
            out.append(pd.DataFrame({"date": ds, "ticker": f"T{k:02d}", "rv": rv, "f": rv * np.exp(rng.normal(sh, 0.3, len(ds)))}))
    return pd.concat(ra, ignore_index=True), pd.concat(rb, ignore_index=True)


def test_sum_dt_equals_m17_difference_synthetic():
    fa, fb = frames()
    L = core.pair_losses([fa], [fb], 1, "full")
    assert abs(core.sum_check(L)) < 1e-12


def test_dt_matches_independent_loops():
    fa, fb = frames(seed=3)
    L = core.pair_losses([fa], [fb], 5, "full")
    D = core.d_series(L)
    n = L.groupby("ticker").size()
    man = {}
    for r in L.itertuples():
        man[r.date] = man.get(r.date, 0.0) + (r.b - r.a) / (17 * n[r.ticker])
    assert len(D) == len(man) and all(abs(D[d] - man[d]) < 1e-15 for d in man)
    assert abs(D.sum() - (m17.m17(m17.per_ticker(L, ["b"], [2018]))["b"] - m17.m17(m17.per_ticker(L, ["a"], [2018]))["a"])) < 1e-12


def test_sign_positive_when_new_model_better():
    fa, fb = frames(shift_a=0.0)
    fa = fa.assign(f=fa["rv"])  # идеальный прогноз: потеря 0
    L = core.pair_losses([fa], [fb], 1, "full")
    assert (core.d_series(L) > 0).all() and core.dm_m17([fa], [fb], 1, "full", L=L)["p1"] < 1e-6


def test_real_pair_sum_dt_equals_m17_difference():
    a, b = S.current("hyb", 22), S.current("har", 22)
    assert abs(core.sum_check(core.pair_losses(a, b, 22, "full"))) < 1e-12


def test_sixteen_tickers_refused():
    fa, fb = frames()
    L = core.pair_losses([fa], [fb], 1, "full")
    with pytest.raises(m17.M17Refusal):
        core.d_series(L[L["ticker"] != "T05"])


def test_lag_formula_known_values():
    assert core.lag_of(2325, 22) == 21 + math.ceil(4 * 23.25 ** (2 / 9)) == 30
    assert core.lag_of(2325, 1) == 9 and core.lag_of(1000, 5) == 4 + 7


def test_nw_lrv_known_answer():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert core.nw_lrv(x, 0) == pytest.approx(1.25)
    assert core.nw_lrv(x, 1) == pytest.approx(1.25 + 2 * 0.5 * 0.3125)


def test_hln_factor_known_answer():
    assert core.hln_factor(100, 5) == pytest.approx(math.sqrt((100 + 1 - 10 + 20 / 100) / 100))
    assert core.hln_factor(10_000, 1) == pytest.approx(1.0, abs=1e-4)


def test_dm_from_d_matches_independent_formula():
    rng = np.random.default_rng(1)
    D = rng.normal(0.05, 1.0, 400) + np.convolve(rng.normal(size=420), np.ones(21) / 5, "valid")[:400]
    r = core.dm_from_d(D, 22)
    T, lag, xc = len(D), core.lag_of(len(D), 22), D - D.mean()
    g = [sum(xc[t] * xc[t - k] for t in range(k, T)) / T for k in range(lag + 1)]
    lrv = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    dm = D.mean() / math.sqrt(lrv / T) * math.sqrt((T + 1 - 44 + 22 * 21 / T) / T)
    assert r["dm_hln"] == pytest.approx(dm, rel=1e-12) and r["lag"] == lag
    from scipy import stats
    assert r["p1"] == pytest.approx(stats.t.sf(dm, T - 1), rel=1e-12)


def test_identical_series_degenerate():
    fa, _ = frames()
    r = core.dm_m17([fa], [fa], 5, "full")
    assert r["degenerate"] and r["p1"] == 1.0 and r["mean_d"] == 0.0


def test_unequal_keys_refused_not_intersected_silently():
    fa, fb = frames()
    with pytest.raises(evalq.KeyMismatch):
        core.pair_losses([fa], [fb.assign(date=fb["date"] + pd.Timedelta(days=1))], 1, "full")
