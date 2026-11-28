"""T1S4 (G2, G3 PIT): вложение — ряд Cj, посчитанный модулем S4, равен ряду S3 побитно (реальные данные dev); прогнозы до года возмущения не меняются от данных этого года и позже;
модель шага из будущего и столбец скачка со строки t + 1 — мутанты, которых тест ловит. Реестр не трогается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1s3 import s3_calc as C
from models_v2.gl3v.t1s4 import s4_spec as S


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


CASES = [(1, ()), (5, ()), (5, ("P1",)), (1, ("F1",)), (5, ("R1",)), (1, ("C1", "R2", "F1"))]


@pytest.mark.parametrize("h,comps", CASES)
def test_forecasts_before_perturbation_year_are_unchanged(h, comps):
    sp = S.build(h, comps)
    a, b = (C.base_forecast(x, sp, h, "dev") for x in (synth(), synth(2019)))
    assert early_equal(a, b, 2018) and not early_equal(a, b, 2020)  # положительный контроль: возмущение действует на поздние шаги


def test_mutant_anchor_from_the_future_is_caught(monkeypatch):
    """Мутант «модель шага a ≥ года теста»: 2018 прогнозируется моделью шага 2021 — тест выше упал бы."""
    ceil = lambda y, k: y if y < 2017 else 2017 + k * (-(-(y - 2017) // k))  # noqa: E731
    monkeypatch.setattr(C.C2, "anchor", ceil)
    a, b = (C.base_forecast(x, S.build(5, ("R2",)), 5, "dev") for x in (synth(), synth(2019)))
    assert not early_equal(a, b, 2018)


def test_mutant_jump_column_leads_one_row_is_caught():
    """ln J_t в строке t не зависит от строк после t (честно); мутант «со строки t + 1» зависит — проверка его ловит."""
    p = synth()
    cut = 1000
    q = p.copy()
    q.loc[q.groupby("ticker", sort=False).cumcount() > cut, ["jump", "jump_annualized"]] *= 10
    rows = (p.groupby("ticker", sort=False).cumcount() <= cut).to_numpy()
    X0, X1 = (C.x_of(x, S.BASE_REGS)[0] for x in (p, q))
    assert np.array_equal(X0[rows], X1[rows])
    lead = lambda X: np.vstack([X[1:], X[-1:]])  # noqa: E731 — мутант: столбец скачка со строки t + 1
    assert not np.array_equal(lead(X0[:, 3:])[rows], lead(X1[:, 3:])[rows])


def test_jump_term_changes_forecast_and_carries_signal():
    """База со скачком отличается от HAR-RV (d, w, m) на тех же данных; при скачке-шуме JB отличие не нулевое — признак действительно подан в модель."""
    p = synth()
    a = C.base_forecast(p, S.BASE[1], 1, "dev")
    b = C.base_forecast(p, S.Spec(("d", "w", "m"), "pool"), 1, "dev")
    assert not np.array_equal(a["lnf"].to_numpy(), b["lnf"].to_numpy())


def test_real_cj_series_equals_s3_series_bitwise():
    """Вложение: Cj на реальных dev-данных, посчитанная модулем S4 (спецификация S4.BASE[1]), равна ряду S3 побитно (КЛ0 и КЛ1)."""
    f0, f1 = S.s3_cj_path("KL0", "dev"), S.s3_cj_path("KL1", "dev")
    if not (f0.exists() and f1.exists()):
        pytest.skip("ряды S3 отсутствуют")
    base = C.series_of(S.BASE[1], 1, "dev")
    pd.testing.assert_frame_equal(base, pd.read_parquet(f0), check_exact=True)
    pick, _, sel = C.select(base, 1, S.BASE[1].kls)
    assert pick == "KL1"
    pd.testing.assert_frame_equal(sel, pd.read_parquet(f1), check_exact=True)


def test_c1_is_the_kl0_series_of_its_base():
    """C1 (без калибровки) — ряд базы без КЛ побитно: select при kls = (KL0,) возвращает базу."""
    p = synth(n=1500)
    fr = C.frame(C.base_forecast(p, S.BASE[5], 5, "dev"))
    pick, rows, sel = C.select(fr, 5, S.build(5, ("C1",)).kls)
    assert pick == "KL0" and rows == [] and sel is fr
