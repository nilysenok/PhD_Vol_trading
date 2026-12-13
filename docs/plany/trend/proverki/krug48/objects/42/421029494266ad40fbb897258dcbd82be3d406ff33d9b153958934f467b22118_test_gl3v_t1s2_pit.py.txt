"""T1S2: PIT — переобучение реже (модель шага a только по парам года < a − 1), уровень L строки t без будущего, калибровка выбирается на своём ряде (37). Мутанты ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, m17_extra
from models_v2.gl3v.t1s2 import s2_calc as C, s2_spec as S


def synth(n: int = 2200, seed: int = 1, tickers=("A", "B", "C")) -> pd.DataFrame:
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


def perturbed(p: pd.DataFrame, from_year: int) -> pd.DataFrame:
    q = p[["date", "ticker", "rv"]].copy()
    q.loc[q["date"].dt.year >= from_year, "rv"] *= 3.0
    return data._add_targets(q)


def early_equal(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    ka, kb = (x[x["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy() for x in (a, b))
    return len(ka) == len(kb) > 0 and bool(np.array_equal(ka, kb))


SPECS = [S.Spec(), S.Spec(het="fe", k=2), S.Spec(k=4), S.Spec(regs=("d", "w", "m", "L")), S.Spec(regs=("d", "w"), het="fe", k=2)]


@pytest.mark.parametrize("sp", SPECS)
def test_forecasts_before_perturbation_year_are_unchanged(sp):
    p = synth()
    a, b = (C.base_forecast(x, sp, 22, "dev") for x in (p, perturbed(p, 2019)))
    assert early_equal(a, b, 2018) and not early_equal(a, b, 2020)  # положительный контроль: возмущение действует на поздние шаги


def test_mutant_anchor_from_the_future_is_caught(monkeypatch):
    """Мутант «модель шага a ≥ года теста + 2» (k = 4: 2018 прогнозируется моделью шага 2021, обученной по годам < 2020, то есть с годом теста)."""
    p = synth()
    ceil = lambda y, k: y if y < S.ANCHOR0 else S.ANCHOR0 + k * (-(-(y - S.ANCHOR0) // k))  # noqa: E731
    sp = S.Spec(k=4)
    monkeypatch.setattr(C, "anchor", ceil)
    a, b = (C.base_forecast(x, sp, 22, "dev") for x in (p, perturbed(p, 2019)))
    assert not early_equal(a, b, 2018)  # тест, написанный выше, на этом мутанте упал бы


def test_long_run_at_t_does_not_see_later_days():
    p = synth(500, tickers=("A", "B"))
    q = p.copy()
    cut = p["date"].unique()[300]
    q.loc[q["date"] > cut, "rv"] *= 5.0
    a, b = C.long_run(p), C.long_run(q)
    early = (p["date"] <= cut).to_numpy()
    assert np.array_equal(a[early], b[early], equal_nan=True) and not np.allclose(a[~early], b[~early])


def test_mutant_long_run_whole_sample_is_caught(monkeypatch):
    """Мутант «L = среднее по всей выборке бумаги»: ранние строки меняются от возмущения поздних — проверка выше его ловит."""
    p = synth(500, tickers=("A", "B"))
    q = p.copy()
    cut = p["date"].unique()[300]
    q.loc[q["date"] > cut, "rv"] *= 5.0

    def whole(x):
        return x["rv"].groupby(x["ticker"], sort=False).transform("mean").to_numpy()

    monkeypatch.setattr(C, "long_run", whole)
    a, b = C.long_run(p), C.long_run(q)
    early = (p["date"] <= cut).to_numpy()
    assert not np.array_equal(a[early], b[early], equal_nan=True)


def test_l_regressor_forecasts_do_not_depend_on_future_rows():
    """Кандидат P1 (с L): прогнозы шагов до года возмущения не меняются — и на уровне L, и на обучении."""
    p = synth()
    sp = S.build(5, ("P1",))
    a, b = (C.base_forecast(x, sp, 5, "dev") for x in (p, perturbed(p, 2020)))
    assert early_equal(a, b, 2019)


def frames(bias: float, seed: int = 3) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f, tp) на ключах строгого dev: прогноз = rv·шум·bias (bias ≠ 1 — калибровка помогает)."""
    k =m17_extra.strict_keys(1).to_frame(index=False)
    k.columns = ["date", "ticker"]
    rng = np.random.default_rng(seed)
    rv = np.exp(rng.standard_normal(len(k)) * 0.3 - 6)
    k["rv"], k["tp"] = rv, k["date"] + pd.Timedelta(days=1)
    k["f"] = rv * np.exp(0.2 * rng.standard_normal(len(k)) + 0.02) * bias  # +0.02 = σ²/2: E[rv/f] = 1 при bias = 1, множитель КЛ ≈ 1
    return k


def test_calibration_is_chosen_on_own_series_not_inherited_37(monkeypatch):
    """(37): КЛ кандидата выбирается правилом (24) на его собственном ряде. Смещённый ряд — калибровка принята; несмещённый — КЛ0."""
    biased, fair = frames(2.0), frames(1.0)
    pick_b, rows_b, _ = C.select(biased, 1, S.COMMON)
    pick_f, _, sel_f = C.select(fair, 1, S.COMMON)
    assert pick_b != "KL0" and any(r["accepted"] for r in rows_b) and pick_f == "KL0" and sel_f is fair
    assert C.select(fair, 1, ("KL0",)) == ("KL0", [], fair)  # «без калибровки» — ряд не меняется


def test_mutant_calibration_from_other_series_is_caught(monkeypatch):
    """Мутант «КЛ перенесена с точной (чужого ряда)»: select оценивает правило на чужом ряде — результат для справедливого ряда расходится с честным."""
    biased, fair = frames(2.0), frames(1.0)
    real = C.C1.dev_rows
    monkeypatch.setattr(C.C1, "dev_rows", lambda base, alts, h: real(biased, {v: C.calibrate(biased, h, v) for v in alts}, h))
    pick, _, _ = C.select(fair, 1, S.COMMON)
    assert pick != "KL0"  # честный выбор на fair — KL0: различие и есть то, что ловит тест выше
