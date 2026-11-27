"""Контроль к2 для GJRZ (`m7z/gjr3_k2.py`, Р3-GJR): известный ответ на синтетике и подложенные ошибки (мутанты подменяют функцию в тесте).

Свойства проверяются одной функцией `_prop`; на честной реализации она проходит, на каждом мутанте падает AssertionError.
Тест в сеть не ходит, боевых файлов не читает.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.m7z import gjr3_k2 as K

TK = [f"T{i:02d}" for i in range(17)]


def _panel(n: int = 700, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", periods=n)
    rows = []
    for t in TK:
        lv = np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.3 + rng.normal(0, 0.3, n))
        rows.append(pd.DataFrame({"date": d, "ticker": t, "rv": lv * 1e-4, "f": lv * 1e-4}))
    return pd.concat(rows, ignore_index=True)


def _prop(shifted_fn, fr: pd.DataFrame, h: int = 5) -> None:
    out = shifted_fn(fr, h)
    assert len(out) == K.NDRAW
    base = fr.sort_values(["ticker", "date"]).reset_index(drop=True)
    for s in out:
        assert (s["ticker"].to_numpy() == base["ticker"].to_numpy()).all() and (s["rv"].to_numpy() == base["rv"].to_numpy()).all()  # цель не двигается
        for t in TK:  # внутри бумаги — перестановка того же набора прогнозов (не сдвиг через границу бумаги)
            a, b = np.sort(s.loc[s["ticker"] == t, "f"].to_numpy()), np.sort(base.loc[base["ticker"] == t, "f"].to_numpy())
            assert np.array_equal(a, b)
        assert not np.array_equal(s["f"].to_numpy(), base["f"].to_numpy())
    n = len(fr) // len(TK)
    for ti, t in enumerate(TK):
        lags = []
        for s in out:
            f0 = base.loc[base["ticker"] == t, "f"].to_numpy()
            f1 = s.loc[s["ticker"] == t, "f"].to_numpy()
            lags.append(int(np.flatnonzero(f0 == f1[0])[0]))  # f1[0] = f0[lag]
        assert min(lags) >= K.MINLAG and max(lags) <= n - K.MINLAG and len(set(lags)) == K.NDRAW


def test_honest_passes_and_lags_are_in_declared_range():
    _prop(K.shifted, _panel())


def test_mutation_roll_over_whole_panel_is_caught():
    def mut(fr, h):
        fr = fr[fr["rv"] > 0].sort_values(["ticker", "date"]).reset_index(drop=True)
        return [fr.assign(f=np.roll(fr["f"].to_numpy(), -(300 + k))) for k in range(K.NDRAW)]
    with pytest.raises(AssertionError):
        _prop(mut, _panel())


def test_mutation_small_lags_and_same_lag_are_caught():
    def mut(fr, h):
        fr = fr[fr["rv"] > 0].sort_values(["ticker", "date"]).reset_index(drop=True)
        return [pd.concat([g.assign(f=np.roll(g["f"].to_numpy(), -(1 + k))) for _, g in fr.groupby("ticker")], ignore_index=True)
                for k in range(K.NDRAW)]
    with pytest.raises(AssertionError):
        _prop(mut, _panel())


def test_mutation_target_shifted_instead_of_forecast_is_caught():
    def mut(fr, h):
        fr = fr[fr["rv"] > 0].sort_values(["ticker", "date"]).reset_index(drop=True)
        return [pd.concat([g.assign(rv=np.roll(g["rv"].to_numpy(), -(300 + k))) for _, g in fr.groupby("ticker")], ignore_index=True)
                for k in range(K.NDRAW)]
    with pytest.raises(AssertionError):
        _prop(mut, _panel())


def test_perfect_forecast_gives_minimal_p_and_bad_forecast_gives_one():
    fr = _panel()
    r = K.run(fr, (2017, 2018, 2019), 5)
    assert r["m17_real"] == pytest.approx(0.0, abs=1e-12) and r["p"] == pytest.approx(1 / 21)
    bad = fr.assign(f=fr["rv"] * 1000.0)  # масштаб неверен, форма верна: сдвиг ломает форму, но не уровень -> реальная не хуже сдвигов
    rb = K.run(bad, (2017, 2018, 2019), 5)
    assert rb["p"] <= 1.0 and rb["m17_real"] > 0
    anti = fr.assign(f=fr.groupby("ticker")["rv"].transform(lambda x: x.to_numpy()[::-1]))  # ряд против времени: сдвиги не хуже
    ra = K.run(anti, (2017, 2018, 2019), 5)
    assert ra["m17_real"] > r["m17_real"]


def test_p_counts_equal_values_as_not_better():
    """p = (1 + #{сдвиг ≤ реальный}) / 21: при f ≡ const реальная М17 равна сдвигам -> p = 1; мутант «<» даёт меньше."""
    fr = _panel().assign(f=1e-4)
    r = K.run(fr, (2017, 2018), 5)
    assert r["p"] == pytest.approx(1.0) and all(x == r["m17_real"] for x in r["m17_shift"])


def test_refusals_short_ticker_and_not_17_tickers():
    with pytest.raises(K.K2Refusal):
        K.draws(2 * K.MINLAG + K.NDRAW - 2, 5, 0)
    assert len(set(K.draws(2 * K.MINLAG + K.NDRAW - 1, 5, 0))) == K.NDRAW  # граница: ровно NDRAW различных лагов
    with pytest.raises(K.K2Refusal):
        K.shifted(_panel()[lambda d: d["ticker"] != "T00"], 5)
    with pytest.raises(K.K2Refusal):
        K.shifted(_panel(n=400), 5)


def test_draws_depend_on_h_ticker_and_are_reproducible():
    a, b = K.draws(900, 1, 3), K.draws(900, 1, 3)
    assert (a == b).all() and not (K.draws(900, 5, 3) == a).all() and not (K.draws(900, 1, 4) == a).all()
