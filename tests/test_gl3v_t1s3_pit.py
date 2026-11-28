"""T1S3 (G3): PIT — прогнозы до года возмущения не меняются от данных (RV и скачков) этого года и позже; модель шага из будущего и столбец скачка «вперёд» — мутанты, которых тест ловит."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1s3 import s3_calc as C, s3_spec as S


def synth(bump_year: int | None = None, n: int = 2200, seed: int = 1, tickers=("A", "B", "C")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        rv = np.exp(x - 6 + 0.2 * k)
        j = np.where(rng.random(n) < 0.4, 0.2 * rv * rng.random(n), 0.0)
        if bump_year is not None:
            late = dates.year >= bump_year
            rv, j = np.where(late, rv * 3, rv), np.where(late, j * 7 + 1e-4, j)
        d = pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "jump": j})
        d["jump_annualized"] = d["jump"] * 252
        for lag in (1, 5, 22):
            d[f"jump_lag{lag}"] = d["jump"].shift(lag)
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


def early_equal(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    ka, kb = (x[x["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy() for x in (a, b))
    return len(ka) == len(kb) > 0 and bool(np.array_equal(ka, kb))


NAMES = [("Aj0",), ("Am",), ("Bp",), ("Cj",), ("Aj1", "Aj2", "Bp")]


@pytest.mark.parametrize("comps", NAMES)
def test_forecasts_before_perturbation_year_are_unchanged(comps):
    sp = S.build(comps)
    a, b = (C.base_forecast(x, sp, 5, "dev") for x in (synth(), synth(2019)))
    assert early_equal(a, b, 2018) and not early_equal(a, b, 2020)  # положительный контроль: возмущение действует на поздние шаги


def test_mutant_anchor_from_the_future_is_caught(monkeypatch):
    """Мутант «модель шага a ≥ года теста»: 2018 прогнозируется моделью шага 2021 (обученной по годам < 2020) — тест выше упал бы."""
    ceil = lambda y, k: y if y < 2017 else 2017 + k * (-(-(y - 2017) // k))  # noqa: E731
    monkeypatch.setattr(C.C2, "anchor", ceil)
    sp = S.Spec(k=4)
    a, b = (C.base_forecast(x, sp, 5, "dev") for x in (synth(), synth(2019)))
    assert not early_equal(a, b, 2018)


def test_mutant_jump_column_leads_one_row_is_caught(monkeypatch):
    """Мутант «ln J_t берётся со строки t + 1 (будущее)»: меняется строка прогноза дня t от данных после t — проверка «значение признака в t не зависит от строк после t» его ловит."""
    p = synth()
    cut = 1000
    q = p.copy()
    idx = q.groupby("ticker", sort=False).cumcount() > cut
    q.loc[idx, ["jump", "jump_annualized"]] *= 10
    X0, _ = C.x_of(p, ("J0", "J1"))
    X1, _ = C.x_of(q, ("J0", "J1"))
    rows = (p.groupby("ticker", sort=False).cumcount() <= cut).to_numpy()
    assert np.array_equal(X0[rows], X1[rows])  # честный путь: признак в строке t зависит от данных ≤ t

    real = feat.lg
    def lead(a):
        a = np.asarray(a, dtype=float)
        return real(np.vstack([a[1:], a[-1:]])) if a.shape[1] == 5 else real(a)

    monkeypatch.setattr(C.feat, "lg", lead)
    Y0, _ = C.x_of(p, ("J0",))
    Y1, _ = C.x_of(q, ("J0",))
    assert not np.array_equal(Y0[rows], Y1[rows])  # на мутанте эта же проверка падает


def test_calibration_is_chosen_on_own_series_not_on_exact(monkeypatch):
    """КЛ выбирается по рядам кандидата (37): подмена ряда на другой меняет `base`, который видит правило, — функция выбора получает именно базу кандидата."""
    seen = []
    monkeypatch.setattr(C.C2.C1, "dev_rows", lambda base, alts, h: (seen.append(base) or ([], "KL0")))
    base = pd.DataFrame({"date": pd.to_datetime(["2018-01-02"]), "ticker": ["A"], "rv": [1.0], "f": [1.0], "tp": pd.to_datetime(["2018-01-03"])})
    monkeypatch.setattr(C.C2, "calibrate", lambda b, h, v: b)
    pick, _, sel = C.select(base, 1, S.COMMON)
    assert seen[0] is base and pick == "KL0" and sel is base
