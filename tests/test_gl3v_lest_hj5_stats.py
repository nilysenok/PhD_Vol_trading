"""LEST HJ5: устойчивость и метрика на известном ответе. Ряд ступени = ряд базы (потеря 0 везде) и его искажения: одна бумага, один год, кризисное окно; знак потери (худший ряд — положительная).
Метрика: М17 готовых опорных рядов (база E2P6 + КЛ1, S1) совпадает с записанным до 1e-6 (гейт 1). Ключи — реальные dev-ключи базы; новых ступеней тесты не считают."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.lest_hj5 import calc, crit, spec as S, tab
from models_v2.gl3v.upr11 import spec as S11


@pytest.fixture(scope="module")
def base():
    return calc.Engine().final(S.BY_NAME["E2P6"], "dev")


@pytest.fixture(scope="module")
def exact():
    return calc.Engine().final(S.BY_NAME["E1"], "dev")


def worse(fr, mask, k=1.3):
    out = fr.copy()
    out.loc[mask(out), "f"] = out.loc[mask(out), "f"] * k
    return out


def test_identical_series_has_zero_loss_everywhere(base, exact):
    st = crit.dev_stats(base, base, exact)
    assert st["loss_pct"] == 0.0 and set(st["tickers"].values()) == {0.0} and set(st["years"].values()) == {0.0} and st["crisis_pct"] == 0.0
    assert crit.count_le(st["tickers"], S.LIM_PCT) == 17 and crit.count_le(st["years"], S.LIM_PCT) == 5
    ln = crit.b2_lines({**st, "m17_full": 0.6})
    assert ln == {"gate": True, "tickers": True, "years": True, "crisis": True}


def test_one_ticker_worse_changes_only_that_ticker_and_has_positive_sign(base, exact):
    t0 = sorted(base["ticker"].unique())[0]
    st = crit.dev_stats(worse(base, lambda d: d["ticker"] == t0), base, exact)
    assert st["tickers"][t0] > S.LIM_PCT and sum(v != 0.0 for v in st["tickers"].values()) == 1
    assert crit.count_le(st["tickers"], S.LIM_PCT) == 16 and st["loss_pct"] > 0
    assert crit.b2_lines({**st, "m17_full": 0.6})["tickers"]  # 16 ≥ 14


def test_five_tickers_worse_fails_ticker_line(base, exact):
    bad = sorted(base["ticker"].unique())[:4]
    st = crit.dev_stats(worse(base, lambda d: d["ticker"].isin(bad)), base, exact)
    assert crit.count_le(st["tickers"], S.LIM_PCT) == 13 and not crit.b2_lines({**st, "m17_full": 0.6})["tickers"]


def test_two_years_worse_fails_year_line_but_one_year_passes(base, exact):
    st1 = crit.dev_stats(worse(base, lambda d: d["date"].dt.year == 2018), base, exact)
    assert crit.count_le(st1["years"], S.LIM_PCT) == 4 and crit.b2_lines({**st1, "m17_full": 0.6})["years"]
    st2 = crit.dev_stats(worse(base, lambda d: d["date"].dt.year.isin([2018, 2019])), base, exact)
    assert crit.count_le(st2["years"], S.LIM_PCT) == 3 and not crit.b2_lines({**st2, "m17_full": 0.6})["years"]


def test_crisis_window_loss_is_seen_and_fails_only_crisis_line(base, exact):
    lo, hi = S.S8.CRISIS[S.GATE_WINDOW]
    st = crit.dev_stats(worse(base, lambda d: (d["date"] >= lo) & (d["date"] <= hi), 100.0), base, exact)  # ×100: заведомо дальше от rv, чем база
    assert st["crisis_pct"] > S.LIM_PCT and crit.count_le(st["years"], S.LIM_PCT) >= 4
    ln = crit.b2_lines({**st, "m17_full": 0.6})
    assert not ln["crisis"]


def test_perfect_series_gets_negative_loss_sign_not_swapped(base, exact):
    perfect = base.assign(f=base["rv"])  # QLIKE = 0 — лучше любого ряда: потеря против базы отрицательная (знак не перепутан)
    st = crit.dev_stats(perfect, base, exact)
    assert st["loss_pct"] < 0 and all(v < 0 for v in st["tickers"].values()) and all(v < 0 for v in st["years"].values()) and st["crisis_pct"] < 0


def test_metric_reproduces_recorded_numbers_for_reference_series(base):
    d = json.loads((S11.DOCS / "decisions_HJ5.json").read_text())
    assert tab.m17_win(base, "dev") == pytest.approx(d["base"]["m17"]["dev"], abs=1e-6)
    eng = calc.Engine()
    assert tab.m17_win(eng.final(S.BY_NAME["E2P6"], "full"), "full") == pytest.approx(d["base"]["m17"]["full"], abs=1e-6)
    s1 = calc.read_series(S11.series_path(S.CELL, "S1", "full"))
    assert tab.m17_win(s1, "full") == pytest.approx(0.6323739307243138, abs=1e-6)


def test_series_reproduce_recorded_series_with_the_engine():
    eng = calc.Engine()
    mine = eng.raw("S1", "dev")
    assert calc.same_frames(mine, calc.read_series(S11.series_path(S.CELL, "S1", "dev"))) <= 1e-9
    raw_e2 = eng.raw("E2P6", "full")
    assert tab.m17_win(raw_e2, "full") == pytest.approx(0.773552059056503, abs=1e-6)  # E2P6k0 full по FIX_h5.json


def test_dropped_keys_are_not_equal_series(base):
    assert calc.same_frames(base, base.iloc[1:]) != calc.same_frames(base, base.iloc[1:])  # NaN при разных ключах: не равны
