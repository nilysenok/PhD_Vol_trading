"""T1 цикл 8: PIT — параметры шага Y только по парам года < Y − 1 (в т. ч. с добавленными столбцами 66/126/режим и окном обучения). Мутант ловится."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1c8 import c8_calc as C


def synth(n: int = 2200, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(("A", "B", "C")):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        d = pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(x - 6 + 0.2 * k)})
        for c in ("jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"):
            d[c] = np.exp(rng.normal(-9, 1, n))
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


def _perturbed(p: pd.DataFrame, from_year: int) -> pd.DataFrame:
    q = p.copy()
    q.loc[q["date"].dt.year >= from_year, "rv"] *= 3.0
    return data._add_targets(q.drop(columns=[c for c in q.columns if c.startswith(("y", "yc", "tp", "rv_"))]).assign(rv=q["rv"]))


def _equal_until(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    k = lambda d: d[d["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy()  # noqa: E731
    return len(k(a)) == len(k(b)) > 0 and bool(np.array_equal(k(a), k(b)))


CASES = [((), None), (("q66",), None), (("q66", "s126"), None), (("rmax126",), None), (("q66", "s126"), 4)]


@pytest.mark.parametrize("names,window", CASES)
def test_forecasts_do_not_see_data_from_next_years(names, window):
    p = synth()
    a, b = (C.base_forecast(x, "dev", names, None, window) for x in (p, _perturbed(p, 2019)))
    assert _equal_until(a, b, 2018)  # шаги до 2018 включительно не видят изменения данных с 2019 года
    assert not _equal_until(a, b, 2020)  # положительный контроль: возмущение действует на более поздние шаги


@pytest.mark.parametrize("names", [("q66", "s126"), ("rmax126",)])
def test_mutant_training_with_test_year_is_caught(monkeypatch, names):
    real = wf.split

    def bad(pr, year, skip, mode, freq, window, sub):
        st = real(pr, year, skip, mode, freq, window, sub)
        return st._replace(train=pr.index[pr["date"].dt.year <= year].to_numpy())

    monkeypatch.setattr(wf, "split", bad)
    p = synth()
    a, b = (C.base_forecast(x, "dev", names) for x in (p, _perturbed(p, 2019)))
    assert not _equal_until(a, b, 2018)


def test_mutant_features_with_window_ending_next_day_is_caught(monkeypatch):
    """Окно регрессора, кончающееся днём d + 1, пропускает будущее в прогноз: возмущение с 2019 меняет шаг 2018."""
    real = C._roll
    monkeypatch.setattr(C, "_roll", lambda p, s, k, fn: real(p, s, k, fn).groupby(p["ticker"], sort=False).shift(-1))
    p = synth()
    a, b = (C.base_forecast(x, "dev", ("q66", "s126")) for x in (p, _perturbed(p, 2019)))
    assert not _equal_until(a, b, 2018)


def test_test_rows_all_have_complete_windows():
    p = synth()
    X, ok = C.design(p, ("q66", "s126", "rmax126"))
    te = (p["date"].dt.year >= 2017).to_numpy()
    assert ok[te].all() and not ok.all() and X.shape[1] == C.B0_COLS + 3  # непригодны только первые строки 2014–2015
