"""Дневной GJR (Р2-M7, `m7z/gjrd_fit.py`): известный ответ дневного ряда и рекурсии, PIT шага, мутации. Тест в сеть не ходит; тесты реальных данных — только чтение.

Автор тестов — автор листа Р2-M7 (независимой проверкой служит Р2-V); мутации — копии исходника модуля с одной подложенной ошибкой.
"""
from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.m7 import gjr
from models_v2.gl3v.m7z import gjrd_fit as DF

SRC = Path(DF.__file__).read_text(encoding="utf-8")


def _bars(rows):
    return pd.DataFrame({"date": pd.to_datetime([r[0] for r in rows]), "r": [float(r[1]) for r in rows]})


def test_daily_returns_known_answer_sum_gap_and_warmup():
    bars = _bars([("2020-01-01", 7), ("2020-01-02", 1), ("2020-01-02", 2), ("2020-01-03", 4), ("2020-01-04", 8), ("2020-01-06", 16), ("2020-01-07", 32)])
    days = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])      # 01-04 вне панели -> к 01-06; 01-01 до первой даты — отброшена; 01-07 после последней
    r = DF.daily_returns(bars, days)
    assert list(r.index) == list(days) and list(r.to_numpy()) == [3.0, 4.0, 24.0]


def test_daily_returns_refuses_day_without_bars():
    bars = _bars([("2020-01-02", 1), ("2020-01-06", 2)])
    with pytest.raises(ValueError, match="без баров"):
        DF.daily_returns(bars, pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))


def test_forecast_days_known_answer_and_h1_is_next_variance():
    p = pd.Series({"omega": 0.02, "alpha[1]": 0.05, "gamma[1]": 0.10, "beta[1]": 0.85})    # π = 0,95 + 0,05 = 0,95; V = 0,4
    pi = gjr.persistence(p)
    assert abs(pi - 0.95) < 1e-12
    nxt = np.array([1.0, 0.4])
    for h in (1, 2, 5, 22):
        f = DF.forecast_days(p, nxt, h)
        assert abs(f[0] - (0.4 + 0.95 ** (h - 1) * 0.6)) < 1e-12 and abs(f[1] - 0.4) < 1e-12
    assert list(DF.forecast_days(p, nxt, 1)) == list(nxt)


def _series(n_years=6, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2014-06-09", periods=250 * n_years)
    z, x, s2 = rng.standard_normal(len(idx)), np.empty(len(idx)), 150.0 ** 2 * 0.2
    for i in range(len(idx)):
        x[i] = np.sqrt(s2) * z[i]
        s2 = 40.0 + (0.05 + 0.08 * (x[i] < 0)) * x[i] ** 2 + 0.88 * s2
    return pd.Series(x, index=idx)


def _pit_report(mod, r: pd.Series, Y: int = 2018, t0: str = "2018-06-15"):
    """(параметры шага не меняются от данных года Y и позже; прогноз даты <= t0 не меняется от данных после t0)."""
    base, flag, _ = mod.step_rows(r, "T", Y)
    r2 = r.copy()
    r2[r2.index > t0] *= 3.0
    alt, flag2, _ = mod.step_rows(r2, "T", Y)
    r3 = r.copy()
    r3[r3.index.year >= Y] = r3[r3.index.year >= Y].to_numpy()[::-1]       # данные года шага переставлены: параметры обязаны не измениться
    _, flag3, _ = mod.step_rows(r3, "T", Y)
    keep = base["date"] <= pd.Timestamp(t0)
    same_f = all(np.array_equal(base.loc[keep, f"f{h}"], alt.loc[alt["date"] <= pd.Timestamp(t0), f"f{h}"]) for h in (1, 5, 22))
    same_p = all(flag[k] == flag3[k] for k in ("pi", "omega", "alpha[1]", "gamma[1]", "beta[1]")) and flag["status"] == "ok"
    return same_f, same_p, flag


def test_step_pit_forecast_and_parameters_use_only_the_past():
    same_f, same_p, flag = _pit_report(DF, _series())
    assert flag["status"] == "ok" and flag["n_fit"] == int((_series().index <= "2017-12-31").sum())
    assert same_f, "прогноз даты <= t0 изменился от данных после t0"
    assert same_p, "параметры шага зависят от данных года шага"


def _mutant(old: str, new: str) -> types.ModuleType:
    assert SRC.count(old) == 1, old
    m = types.ModuleType("gjrd_fit_mutant")
    m.__package__ = DF.__package__
    m.__file__ = DF.__file__
    exec(compile(SRC.replace(old, new), DF.__file__, "exec"), m.__dict__)
    return m


@pytest.mark.parametrize("old,new,which", [
    ("r.index <= pd.Timestamp(Y - 1, 12, 31)]", "r.index <= pd.Timestamp(Y, 12, 31)]", "params"),      # подгонка видит год шага
    ("gjr.sigma2_next(p, x, gjr.filtered_s2(x, p))", "gjr.sigma2_next(p, np.roll(x, -1), gjr.filtered_s2(x, p))", "forecast"),   # прогноз даты t по доходности t + 1
])
def test_mutants_of_pit_are_caught(old, new, which):
    same_f, same_p, _ = _pit_report(_mutant(old, new), _series())
    assert not (same_p if which == "params" else same_f), f"мутант {which} не пойман"


def test_mutant_h_shift_is_caught_by_known_answer():
    m = _mutant("pi ** (h - 1)", "pi ** h")
    p = pd.Series({"omega": 0.02, "alpha[1]": 0.05, "gamma[1]": 0.10, "beta[1]": 0.85})
    assert abs(m.forecast_days(p, np.array([1.0]), 1)[0] - 1.0) > 0.01      # h = 1 больше не равно σ²_{N+1}: известный ответ падает


def test_refusal_gives_fallback_then_none_without_forecast_of_unknown_params(monkeypatch):
    r = _series()

    def refuse(_):
        raise DF.F.FitRefusal("0: не сошлась")
    monkeypatch.setattr(DF.F, "fit_checked", refuse)
    out, flag, last = DF.step_rows(r, "T", 2018, None)
    assert out is None and flag["status"] == "none" and last is None
    p = pd.Series({"omega": 5.0, "alpha[1]": 0.05, "gamma[1]": 0.05, "beta[1]": 0.85})
    out, flag, last = DF.step_rows(r, "T", 2018, p)
    assert flag["status"] == "fallback" and len(out) == int((r.index.year == 2018).sum()) and last is p


def test_real_sber_daily_return_equals_close_to_close():
    from models_v2.gl3v.common import data as D
    panel = D.load("dev")
    days = panel.loc[panel["ticker"] == "SBER", "date"].to_numpy()
    b = gjr.load_bars("SBER", "dev")
    r = DF.daily_returns(b, days)
    close = pd.read_parquet(gjr.spec.BARS / "SBER.parquet", columns=["begin", "close"]).sort_values("begin")
    last = close.groupby(close["begin"].dt.normalize())["close"].last()
    ref = np.log(last).diff() * gjr.SCALE
    d = pd.Timestamp("2019-03-12")
    prev = pd.DatetimeIndex(days)[pd.DatetimeIndex(days).get_loc(d) - 1]
    assert prev == last.index[last.index.get_loc(d) - 1], "для проверки нужен день, у которого прежняя дата панели = прежняя дата баров"
    assert abs(r[d] - ref[d]) < 1e-8 and len(r) == len(days) and np.isfinite(r.to_numpy()).all()
