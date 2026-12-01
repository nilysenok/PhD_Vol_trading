"""Р11-K1P: потолок идеального знания гэпа — известный ответ на синтетике и мутант «g со сдвигом дня ±1». Сеть и боевые файлы не читаются."""
import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4k1p import calc as K

TICK = ("A", "B")
DAYS = pd.to_datetime(["2020-03-02", "2020-03-03", "2020-03-04", "2020-03-05", "2020-03-06", "2020-03-09"])
CAL = DAYS.to_numpy("datetime64[ns]")
D, P, F0 = 10.0, 100.0, 1.0
GAP = DAYS[3]                      # день гэпа; цена накануне — закрытие DAYS[2]


def _frame():
    """Две бумаги, строки (date, ticker, tp): tp = следующий день; цель y = F0 везде, кроме строки t⁺ = GAP бумаги A."""
    rows = [(DAYS[i], t, DAYS[i + 1]) for t in TICK for i in range(5)]
    fr = pd.DataFrame(rows, columns=["date", "ticker", "tp"])
    g2 = math.log(1 - D / P) ** 2
    y = np.where((fr["ticker"] == "A") & (fr["tp"] == GAP), F0 + g2, F0)
    return fr.assign(y=y), g2


def _ev(announce="2030-01-01"):
    """Одно событие бумаги A: известно «позже всех» (оракул дату рекомендации не смотрит); цена накануне гэпа — 100."""
    ev = pd.DataFrame(dict(ticker=["A"], record_date=[GAP], dps=[D], announce_pit=[pd.Timestamp(announce)], gap=[GAP]))
    return ev.assign(p=P)


def _m17(fr, lf, years=(2020,)):
    return K.m17_q(fr["ticker"], pd.to_datetime(fr["date"]).dt.year, K.qlike_row(fr["y"], lf), years)


def test_known_answer_one_event_drops_m17_by_computed_amount():
    fr, g2 = _frame()
    lb0 = np.full(len(fr), math.log(F0))
    g = K.oracle_g2(fr, _ev())
    assert (g > 0).sum() == 1 and abs(g.max() - g2) < 1e-15
    r = (F0 + g2) / F0
    q0_row = r - math.log(r) - 1.0
    expect = q0_row / 5 / 2                       # у бумаги A 5 строк, 2 бумаги; потеря строки с оракулом равна нулю
    m0, m1 = _m17(fr, lb0), _m17(fr, K.layered(lb0, g))
    assert abs((m0 - m1) - expect) < 1e-12 and abs(m1) < 1e-15
    assert abs(K.contributions(fr["ticker"], K.qlike_row(fr["y"], lb0), K.qlike_row(fr["y"], K.layered(lb0, g)), np.ones(len(fr), bool)).sum() - expect) < 1e-12
    assert abs(K.delta_pct(m0, m1) - 100.0) < 1e-9


def test_oracle_ignores_announce_date_known_after_d():
    fr, g2 = _frame()
    for ann in ("1900-01-01", "2030-01-01"):
        assert abs(K.oracle_g2(fr, _ev(ann)).max() - g2) < 1e-15


@pytest.mark.parametrize("k", [-1, 1])
def test_mutation_g_shifted_by_a_day_is_caught(k):
    fr, g2 = _frame()
    lb0 = np.full(len(fr), math.log(F0))
    good = _m17(fr, K.layered(lb0, K.oracle_g2(fr, _ev())))
    bad_g = K.oracle_g2(fr, _ev(), shift=k, cal=CAL)
    bad = _m17(fr, K.layered(lb0, bad_g))
    assert good < 1e-15                           # оракул без сдвига убирает потерю целиком
    assert bad > _m17(fr, lb0)                    # сдвиг: g² лёг на чужую строку — хуже, чем без слоя вообще
    assert bad_g[(fr["ticker"] == "A") & (fr["tp"] == GAP)].max() == 0.0 and (bad_g > 0).sum() == 1


def test_sum_of_two_payments_on_one_gap_day_and_price_guard():
    fr, _ = _frame()
    ev = pd.concat([_ev(), _ev().assign(dps=5.0)], ignore_index=True)
    assert abs(K.oracle_g2(fr, ev).max() - math.log(1 - 15.0 / P) ** 2) < 1e-15
    assert K.oracle_g2(fr, _ev().assign(dps=P + 1.0)).max() == 0.0          # D >= P: слой не включается
    assert K.oracle_g2(fr, _ev().assign(p=np.nan)).max() == 0.0


def test_prev_close_is_previous_session_of_own_ticker_not_day_d():
    close = pd.DataFrame(dict(ticker=["A"] * 4, date=DAYS[:4], close=[10.0, 20.0, 100.0, 5.0]))
    cal_t = {"A": CAL}
    ev = pd.DataFrame(dict(ticker=["A"], record_date=[GAP], dps=[D], announce_pit=[K.EPOCH], gap=[GAP]))
    assert K.prev_close(ev, cal_t, close)["p"].iloc[0] == 100.0           # закрытие DAYS[2], не DAYS[3] и не DAYS[0]
