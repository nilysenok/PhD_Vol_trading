"""T1c3b: контроль «сдвиг всего блока ln C внутри бумаги» — известные ответы на синтетике (реальные ряды не считаются)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1c3 import c3_feat
from models_v2.gl3v.t1c3b import cb_feat, cb_spec, cb_tables


def synth(n: int = 700, tickers=("A", "B")) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    parts = []
    for k, t in enumerate(tickers):
        rv = np.exp(rng.normal(-8 + k, 0.4, n))
        parts.append(pd.DataFrame({"ticker": t, "date": pd.bdate_range("2014-01-06", periods=n), "rv": rv, "jump": rv * 0.2 * rng.random(n)}))
    return pd.concat(parts, ignore_index=True)


def test_lags_in_range_distinct_and_deterministic():
    n = {"A": 1000, "B": 800, "C": 1900}
    a, b = cb_spec.draw_lags(n), cb_spec.draw_lags(n)
    for t, v in a.items():
        assert len(v) == cb_spec.K_DRAWS == len(set(v.tolist()))
        assert v.min() >= 252 and v.max() <= n[t] - 252
        assert np.array_equal(v, b[t])
    assert not np.array_equal(a["A"], cb_spec.draw_lags(n, seed=1)["A"])


def test_lags_refuse_short_ticker():
    with pytest.raises(ValueError):
        cb_spec.draw_lags({"A": 520})


def test_shift_known_answer_within_ticker_and_nonok_untouched():
    X = np.arange(24, dtype=float).reshape(8, 3)
    X[:, 1] += 100
    tk = np.array(list("AAAAABBB"))
    ok = np.array([0, 1, 1, 1, 1, 1, 1, 1], bool)  # у A первая строка непригодна
    out = cb_feat.shift_block(X, ok, tk, {"A": 1, "B": 2})
    assert np.array_equal(out[0], X[0])
    assert np.array_equal(out[[1, 2, 3, 4]], X[[4, 1, 2, 3]])  # A: пригодные строки 1..4 сдвинуты на 1
    assert np.array_equal(out[[5, 6, 7]], X[[6, 7, 5]])  # B: сдвиг на 2 из 3 == сдвиг на −1
    assert cb_feat.check_shift(X, out, ok, tk) == []


def test_build_harc_equals_block_and_draw_is_full_block_shift():
    p = synth()
    C, ok, _ = c3_feat.harc_block(p)
    X0, ok0 = cb_feat.build(p)
    assert np.array_equal(X0, C) and np.array_equal(ok0, ok)
    lags = cb_spec.draw_lags(cb_feat.valid_counts(p, ok))
    for j in (0, 7, 19):
        X1, ok1 = cb_feat.build(p, j, lags)
        assert np.array_equal(ok1, ok)
        assert cb_feat.check_shift(X0, X1, ok, p["ticker"].to_numpy()) == []
        assert X1.shape[1] == 3 and not np.array_equal(X0[ok], X1[ok])


def test_valid_counts_exclude_incomplete_windows():
    p = synth(n=700, tickers=("A",))
    _, ok, _ = c3_feat.harc_block(p)
    assert cb_feat.valid_counts(p, ok) == {"A": 700 - 21}


def test_perm_p_and_ctrl_stat_known_answer():
    d = [0.1] * 19 + [2.0]
    assert cb_tables.perm_p(d, 1.0) == (1 + 1) / 21
    assert cb_tables.perm_p([0.0] * 20, 1.0) == 1 / 21
    assert cb_tables.perm_p([5.0] * 20, 1.0) == 1.0
    assert cb_tables.ctrl_stat([0.0, 1.0, 2.0]) == 1.0


def test_condition6_uses_whole_distribution_threshold_half():
    m = {"delta": 1.0, "better_years": 5, "worst_pct": 0.0, "ticker_better": 17, "p1": 0.01}
    assert cb_tables.decide(m, 0.49)["c6_control"] and not cb_tables.decide(m, 0.5)["c6_control"]
    assert cb_tables.decide(m, 0.49)["accepted"] and cb_tables.decide(m, 0.49)["failed"] == []
    assert cb_tables.decide(m, 0.9)["failed"] == ["c6_control"]
