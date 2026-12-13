"""T1S6 (G2): уровень бумаги m_{i,t} строго PIT. Порча RV после даты t не меняет m_{i,t} и прогноз строки t; известный ответ на малом примере; независимый расчёт на синтетике;
строки < 125 дней непригодны. Мутанты (тест обязан упасть): уровень по всей выборке, уровень с днём t + 1, уровень в уровнях (ln среднего RV), константа вместо отброшенных строк. Реестр не трогается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1s6 import calc as C, spec as S


def synth(n: int = 2200, seed: int = 1, mus=(-6.0, -5.0, -7.0), bump_from: int | None = None) -> pd.DataFrame:
    """Панель: ln RV = μ_i + AR(1); bump_from — с этой строки бумаги RV ×50 (порча после даты t)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, mu in enumerate(mus):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        rv = np.exp(mu + x)
        j = np.where(rng.random(n) < 0.4, 0.2 * rv * rng.random(n), 0.0)
        if bump_from is not None:
            rv = np.where(np.arange(n) >= bump_from, rv * 50, rv)
        d = pd.DataFrame({"date": dates, "ticker": f"T{k}", "rv": rv, "jump": j})
        d["jump_annualized"] = d["jump"] * 252
        for lag in (1, 5, 22):
            d[f"jump_lag{lag}"] = d["jump"].shift(lag)
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


CUT = 1000
ORIG = C.level_m  # честная функция: мутанты, которые её вызывают, не должны зациклиться на подмене


def head_rows(p: pd.DataFrame) -> np.ndarray:
    return (p.groupby("ticker", sort=False).cumcount() <= CUT).to_numpy()


def pit_ok(fn) -> bool:
    """Уровень в строках ≤ CUT не зависит от RV после CUT (побитно)."""
    a, b = synth(), synth(bump_from=CUT + 1)
    ra = head_rows(a)
    return bool(np.array_equal(fn(a)[ra], fn(b)[ra], equal_nan=True))


def lead(p, *a, **k):  # мутант: день t + 1
    m = pd.Series(ORIG(p)).groupby(p["ticker"].to_numpy()).shift(-1)
    return m.to_numpy()


def whole(p, *a, **k):  # мутант: среднее ln RV по всей выборке бумаги
    ln = pd.Series(np.log(p["rv"].to_numpy() + S.EPS))
    return ln.groupby(p["ticker"].to_numpy()).transform("mean").to_numpy()


def in_levels(p, *a, **k):  # мутант: ln от среднего RV в уровнях (как L листа S2)
    m = pd.Series(p["rv"].to_numpy() + S.EPS).groupby(p["ticker"].to_numpy()).expanding().mean().to_numpy()
    n = p.groupby("ticker", sort=False).cumcount().to_numpy() + 1
    return np.where(n >= S.LMIN, np.log(m), np.nan)


def filled(p, *a, **k):  # мутант: строки < LMIN дней заполнены константой
    return np.nan_to_num(ORIG(p), nan=-6.0)


def test_level_known_answer_small():
    p = pd.DataFrame({"ticker": ["A"] * 4 + ["B"] * 3, "rv": np.exp([0, 1, 2, 3, 4, 4, 7.0])})
    m = C.level_m(p, eps=0.0, lmin=1)
    assert np.allclose(m, [0, 0.5, 1, 1.5, 4, 4, 5], atol=1e-12)
    m2 = C.level_m(p, eps=0.0, lmin=3)
    assert np.isnan(m2[[0, 1, 4, 5]]).all() and np.allclose(m2[[2, 3, 6]], [1, 1.5, 5])


def test_level_equals_independent_expanding_mean():
    p = synth(n=600)
    ref = pd.Series(np.log(p["rv"].to_numpy() + S.EPS)).groupby(p["ticker"].to_numpy()).expanding().mean().to_numpy()
    n = p.groupby("ticker", sort=False).cumcount().to_numpy() + 1
    ref = np.where(n >= S.LMIN, ref, np.nan)
    assert np.allclose(C.level_m(p), ref, rtol=1e-12, equal_nan=True)
    assert not np.allclose(in_levels(p), ref, rtol=1e-6, equal_nan=True)  # мутант «в уровнях» отличим от независимого расчёта


def test_level_is_pit_and_mutants_are_caught():
    assert pit_ok(C.level_m)
    assert not pit_ok(lead) and not pit_ok(whole)


def test_short_history_rows_are_unusable_and_constant_fill_is_caught(monkeypatch):
    p = synth(n=400)
    m = C.level_m(p)
    first = p.groupby("ticker", sort=False).cumcount().to_numpy() < S.LMIN - 1
    assert np.isnan(m[first]).all() and np.isfinite(m[~first]).all()
    _, ok = C.x_of(p, "m")
    assert not ok[first].any()
    monkeypatch.setattr(C, "level_m", filled)
    _, ok_mut = C.x_of(p, "m")
    assert ok_mut[first].any()  # мутант оставил короткие строки пригодными — этот контроль его ловит


def early_equal(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    ka, kb = (x[x["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy() for x in (a, b))
    return len(ka) == len(kb) > 0 and bool(np.array_equal(ka, kb))


def forecast_pit_holds() -> bool:
    """Порча RV с 2019 года не меняет прогнозов до 2018 включительно и меняет поздние (положительный контроль)."""
    k = int((pd.bdate_range("2014-01-01", periods=2200) < "2019-01-01").sum())
    a, b = (C.base_forecast(x, "m", 5, "dev") for x in (synth(), synth(bump_from=k)))
    return early_equal(a, b, 2018) and not early_equal(a, b, 2020)


def test_forecast_before_perturbation_year_is_unchanged():
    assert forecast_pit_holds()


@pytest.mark.parametrize("mut", [lead, whole])
def test_forecast_pit_catches_lead_and_whole_sample_levels(monkeypatch, mut):
    monkeypatch.setattr(C, "level_m", mut)
    try:
        ok = forecast_pit_holds()
    except AssertionError:  # lead даёт NaN в последней строке — тест строки t + 1 тоже «ловит» мутанта
        ok = False
    assert not ok
