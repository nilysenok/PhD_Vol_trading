"""Р3-TST3: kal.pit — известный ответ, PIT «закрыто + 1», КЛ6 (EWMA отношения), отказы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_r3t_helpers import mutant
from models_v2.gl3v.kal import pit

REL = "models_v2/gl3v/kal/pit.py"


def frame(n=200, e=0.3, lag=1, ticker="A"):
    """Дни d_i = 2020-01-01 + i; цель закрывается через lag дней; факт = прогноз·e^e (ошибка постоянна)."""
    d = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(n), "D")
    f = np.full(n, 2.0)
    return pd.DataFrame({"date": d, "ticker": ticker, "rv": f * np.exp(e), "f": f, "tp": d + pd.to_timedelta(lag, "D")})


def test_kl3_known_answer_constant_ratio():
    c = pit.factor(frame(200, e=0.3), "KL3")
    assert np.allclose(c[100:], np.exp(0.3))
    assert np.all(c[:50] == 1.0)  # меньше MIN_PAIRS закрытых пар — c = 1


def test_pit_boundary_tplus_equal_d_is_closed_and_tplus_d_plus_1_is_not():
    df = frame(200, e=0.3)
    base = pit.factor(df, "KL3")
    k = 120
    bad = df.copy()
    bad.loc[k - 1, "rv"] = 1000.0  # пара i = k − 1 закрывается в t⁺ = d_k
    c = pit.factor(bad, "KL3")
    assert c[k] != base[k]  # в день d_k пара уже учтена (t⁺ ≤ d)
    assert c[k - 1] == base[k - 1]
    bad2 = df.copy()
    bad2.loc[k, "rv"] = 1000.0  # t⁺ = d_{k+1}: «закрыто + 1»
    assert pit.factor(bad2, "KL3")[k] == base[k]


@pytest.mark.parametrize("variant", pit.VARIANTS)
def test_future_pairs_never_change_past_factor(variant):
    df = frame(260, e=0.2)
    df["rv"] = df["f"] * np.exp(np.random.default_rng(1).normal(0, .4, len(df)))
    fut = df.copy()
    fut.loc[150:, "rv"] *= 50.0
    assert np.array_equal(pit.factor(df, variant)[:151], pit.factor(fut, variant)[:151]), variant


def test_mutant_closed_plus_one_caught_kl3():
    m = mutant(REL, "le_to_lt", 'side="right"', 'side="left"')
    df = frame(200, e=0.3)
    bad = df.copy()
    bad.loc[119, "rv"] = 1000.0
    assert pit.factor(bad, "KL3")[120] != pit.factor(df, "KL3")[120]
    assert m.factor(bad, "KL3")[120] == m.factor(df, "KL3")[120], "мутант t⁺ < d должен отличаться на границе"


def test_kl6_ewma_of_ratio_known_answer_two_levels():
    """e = 0 у первых 100 пар, ln 2 — у следующих; вес 0,5^(возраст/126); c = exp(Σw·e / Σw)."""
    df = frame(260, e=0.0)
    df.loc[100:199, "rv"] = df.loc[100:199, "f"] * 2.0
    k = 220
    ages = k - (np.arange(k) + 1)
    w = 0.5 ** (ages / pit.HALF_LIFE)
    i = np.arange(k)
    e = np.where((i >= 100) & (i < 200), np.log(2.0), 0.0)
    assert np.isclose(pit.factor(df, "KL6")[k], np.exp((w * e).sum() / w.sum()), rtol=1e-9)


def test_kl6_mutant_ewma_of_ratio_not_log_caught():
    m = mutant(REL, "kl6_ratio", "e = e if ratio else np.log(e)", "e = e")
    df = frame(260, e=0.0)
    df.loc[100:, "rv"] = df.loc[100:, "f"] * 3.0
    assert not np.allclose(m.factor(df, "KL6")[220], pit.factor(df, "KL6")[220])


def _weights(k, hl=pit.HALF_LIFE):
    return 0.5 ** ((k - (np.arange(k) + 1)) / hl)


def test_kl6b_known_answer_ewma_of_ratio_not_of_log():
    """КЛ6b (Р3-KAL2, толкование (31)): c = Σw·(y/F)/Σw; у КЛ6 — exp(Σw·ln(y/F)/Σw); при смеси уровней они различны (Йенсен)."""
    df = frame(260, e=0.0)
    df.loc[100:199, "rv"] = df.loc[100:199, "f"] * 3.0
    k = 220
    w, i = _weights(k), np.arange(k)
    r = np.where((i >= 100) & (i < 200), 3.0, 1.0)
    assert np.isclose(pit.factor(df, "KL6b")[k], (w * r).sum() / w.sum(), rtol=1e-9)
    assert pit.factor(df, "KL6b")[k] > pit.factor(df, "KL6")[k]  # среднее отношения ≥ геометрическое среднее


def test_kl6b_mutant_ewma_of_log_caught():
    m = mutant(REL, "kl6b_log", "e = e if ratio else np.log(e)", "e = np.log(e)")
    df = frame(260, e=0.0)
    df.loc[100:199, "rv"] = df.loc[100:199, "f"] * 3.0
    assert not np.isclose(m.factor(df, "KL6b")[220], pit.factor(df, "KL6b")[220])
    m2 = mutant(REL, "kl6b_exp", "(s / w if ratio else np.exp(s / w))", "np.exp(s / w)")
    assert not np.isclose(m2.factor(df, "KL6b")[220], pit.factor(df, "KL6b")[220])


def test_kl6b_constant_ratio_and_min_pairs_and_pit():
    assert np.isclose(pit.factor(frame(260, e=0.25), "KL6b")[200], np.exp(0.25))
    assert pit.factor(frame(260, e=0.25), "KL6b")[30] == 1.0
    df = frame(260, e=0.2)
    fut = df.copy()
    fut.loc[150:, "rv"] *= 50.0
    assert np.array_equal(pit.factor(df, "KL6b")[:151], pit.factor(fut, "KL6b")[:151])


def test_kl6_constant_error_equals_exp_e_and_halflife_126():
    assert np.isclose(pit.factor(frame(260, e=0.25), "KL6")[200], np.exp(0.25)) and pit.HALF_LIFE == 126


def test_unknown_variant_refused_and_bad_rows_skipped():
    with pytest.raises(ValueError):
        pit.factor(frame(), "KL7")
    df = frame(200, e=0.3)
    df.loc[10, "rv"] = 0.0  # y = 0 не должна давать −inf
    df.loc[11, "f"] = np.nan
    for v in pit.VARIANTS:
        assert np.isfinite(pit.factor(df, v)).all(), v


def test_kl4_per_ticker_not_pooled():
    a, b = frame(200, e=0.3, ticker="A"), frame(200, e=-0.4, ticker="B")
    c = pit.factor(pd.concat([a, b], ignore_index=True), "KL4")
    assert np.isclose(c[150], np.exp(0.3)) and np.isclose(c[350], np.exp(-0.4))


def test_kl5_uses_given_pool():
    assert np.isclose(pit.factor(frame(200, e=0.3), "KL5", [frame(200, e=-0.5)])[150], np.exp(-0.5))
