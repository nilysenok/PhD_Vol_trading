"""T1S: PIT — параметры шага Y только по парам с датой года < Y − 1; множитель КЛ дня d только по парам t⁺ ≤ d. Мутанты ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1s import s_calc as C


def synth(n: int = 2200, seed: int = 1, tickers=("A", "B", "C")) -> pd.DataFrame:
    """Синтетическая панель: ln RV — AR(1) со своим уровнем бумаги (копия генератора test_gl3v_t1s_calc: импорт через пакет tests запрещён, № 70)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(x - 6 + 0.2 * k)}))
    p = pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True)
    return data._add_targets(p)


def _perturbed(p: pd.DataFrame, from_year: int) -> pd.DataFrame:
    q = p[["date", "ticker", "rv"]].copy()
    q.loc[q["date"].dt.year >= from_year, "rv"] *= 3.0
    return data._add_targets(q)


def _early_equal(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    ka = a[a["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy()
    kb = b[b["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy()
    return len(ka) == len(kb) > 0 and bool(np.array_equal(ka, kb))


@pytest.mark.parametrize("kind,het", [("har3", "pool"), ("dm", "pool"), ("m", "pool"), ("har3", "fe")])
def test_forecasts_of_year_do_not_see_data_from_next_years(kind, het):
    p = synth()
    q = _perturbed(p, 2019)
    a, b = (C.base_forecast(x, kind, het, 22, "dev") for x in (p, q))
    assert _early_equal(a, b, 2018)  # шаги до 2018 включительно не видят изменения данных с 2019 года
    assert not _early_equal(a, b, 2020)  # положительный контроль: возмущение действует на более поздние шаги


def test_mutant_training_with_test_year_is_caught(monkeypatch):
    """Мутант «обучение включает год теста» (data с t⁺ в будущем): прогнозы 2018 меняются от возмущения 2019 — тест обязан это поймать."""
    real = wf.split

    def bad(pr, year, skip, mode, freq, window, sub):
        st = real(pr, year, skip, mode, freq, window, sub)
        return st._replace(train=pr.index[pr["date"].dt.year <= year].to_numpy())

    monkeypatch.setattr(wf, "split", bad)
    p = synth()
    a, b = (C.base_forecast(x, "har3", "pool", 22, "dev") for x in (p, _perturbed(p, 2019)))
    assert not _early_equal(a, b, 2018)


def _pairs(n: int = 400, h: int = 22) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    d = pd.bdate_range("2017-01-02", periods=n)
    rv = np.exp(rng.standard_normal(n) * 0.5 - 6)
    return pd.DataFrame({"date": d, "ticker": "A", "rv": rv, "f": rv * np.exp(rng.standard_normal(n) * 0.4), "tp": d.shift(h)})


@pytest.mark.parametrize("kl", ["KL1", "KL3", "KL4", "KL6b"])
def test_calibration_multiplier_ignores_pairs_not_closed_at_d(kl):
    df = _pairs()
    d0 = df["date"].iloc[300]
    q = df.copy()
    q.loc[q["tp"] > d0, "rv"] *= 5.0  # пары, не закрытые к d0
    c1 = C.calibrate(df, 22, kl)
    c2 = C.calibrate(q, 22, kl)
    i = df.index[df["date"] == d0][0]
    assert c1["c"].iloc[i] == c2["c"].iloc[i] and (c1["c"] != 1.0).any()


def test_mutant_closed_plus_one_is_caught():
    """Мутант «закрыто + 1»: t⁺ на день раньше — множитель дня d видит возмущение пар, закрывающихся на следующий день."""
    df = _pairs()
    d0 = df["date"].iloc[300]
    mut = df.assign(tp=df["tp"] - pd.Timedelta(days=1))
    q = mut.copy()
    q.loc[df["tp"] > d0, "rv"] *= 5.0  # честная граница t⁺ ≤ d0 → пары с t⁺ = d0 + 1 день возмущены
    i = df.index[df["date"] == d0][0]
    assert C.calibrate(mut, 22, "KL3")["c"].iloc[i] != C.calibrate(q, 22, "KL3")["c"].iloc[i]
