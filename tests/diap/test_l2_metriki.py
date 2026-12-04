"""L2: метрики S5/S6 — синтетика с известным ответом и подложенные ошибки (proverka.md п. 1, 5).

Мутанты живут только здесь (в памяти): каждый — функция, подменяющая одну формулу;
проверка-инвариант обязана падать на мутанте и проходить на рабочем коде.
"""
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l2_sdelki as K  # noqa: E402
import l2_ustojchivost as U  # noqa: E402
import l2_yadro as Y  # noqa: E402

C = 0.001


def mk(pos, gross, tk="AAA", start="2024-01-01"):
    dt = pd.bdate_range(start, periods=len(pos))
    return pd.DataFrame({"date": dt, "ticker": tk, "position": np.asarray(pos, float),
                         "daily_gross_return": np.asarray(gross, float)})


RF0 = pd.Series(0.0, index=pd.bdate_range("2023-01-01", "2025-12-31"))
REV = mk([1, 1, -1, -1, 0], [0.01, 0.02, 0.03, -0.01, 0])


# ---- рабочий код и мутанты формул ----
def net_ok(d, c=C):
    return Y.ticker_net(d, c)["net"].values


def net_one_side(d, c=C):  # мутант: комиссия только на вход (|Δ| считается лишь при росте |позиции|)
    t = Y.ticker_net(d, c)
    up = np.maximum(np.diff(d["position"].abs().values, prepend=0.0), 0)
    return (t["daily_gross_return"] - up * c).values


def sharpe_ddof1(x):
    return float(np.mean(x) * sqrt(252) / np.std(x, ddof=1))


def sharpe_ddof0(x):  # мутант: ddof=0
    return float(np.mean(x) * sqrt(252) / np.std(x, ddof=0))


def n_trades_ok(d):
    return len(K.journal(d)[0])


def n_trades_reversal_as_one(d):  # мутант: разворот считается одной сделкой
    return len(K.journal(d)[0]) - int(K.counts(d, K.journal(d)[0])["razvorotov"])


def gross_ok(pos, close):
    d = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=len(pos)), "ticker": "AAA", "position": pos})
    o = pd.DataFrame({"date": d["date"], "ticker": "AAA", "close": close})
    return Y.gross_from_prices(d.assign(date=d["date"]), o.assign(date=o["date"]))


def gross_shifted(pos, close):  # мутант: позиция сдвинута на день (бар сигнала = бар исполнения)
    return gross_ok(np.r_[0.0, np.asarray(pos)[:-1]], close)


# ---- инварианты ----
def inv_commission():
    d = mk([0, 1, 1, 0, -1, -1, 0], [0, .01, .02, 0, .03, -.01, 0])
    exp = [0, .01 - C, .02, -C, .03 - C, -.01, -C]
    return np.allclose(net_ok(d), exp, atol=1e-12) and np.allclose(net_one_side(d), exp, atol=1e-12)


def inv_ddof():
    x = np.array([0.02, 0.0, 0.02, 0.0])
    return abs(sharpe_ddof1(x) - 0.01 * sqrt(252) / sqrt(4e-4 / 3)) < 1e-9 and abs(sharpe_ddof0(x) - sharpe_ddof1(x)) < 1e-9


def inv_reversal():
    return n_trades_ok(REV) == 2 and n_trades_reversal_as_one(REV) == 2


def inv_shift():
    pos = [0, 1, 1, 0, -1]
    close = [100, 110, 99, 99, 90]
    exp = np.array([0, 1, 1, 0, -1]) * np.r_[np.diff(np.log(close)), 0.0]
    return np.allclose(gross_ok(pos, close), exp) and np.allclose(gross_shifted(pos, close), exp)


@pytest.mark.parametrize("inv", [inv_commission, inv_ddof, inv_reversal, inv_shift])
def test_invariant_detects_mutant(inv):
    """inv() = «рабочий код И мутант дают известный ответ»; ложь означает, что мутант пойман."""
    assert inv() is False


def test_mutacii():
    d = mk([0, 1, 1, 0, -1, -1, 0], [0, .01, .02, 0, .03, -.01, 0])
    exp = [0, .01 - C, .02, -C, .03 - C, -.01, -C]
    assert np.allclose(net_ok(d), exp, atol=1e-12)  # рабочий код = известный ответ
    assert not np.allclose(net_one_side(d), exp)  # комиссия на одну сторону поймана
    x = np.array([0.02, 0.0, 0.02, 0.0])
    assert abs(sharpe_ddof1(x) - 0.01 * sqrt(252) / sqrt(4e-4 / 3)) < 1e-9 and abs(sharpe_ddof0(x) - sharpe_ddof1(x)) > 1
    assert n_trades_ok(REV) == 2 and n_trades_reversal_as_one(REV) == 1  # разворот как одна сделка поймана
    pos, close = [0, 1, 1, 0, -1], [100, 110, 99, 99, 90]
    exp_g = np.array(pos) * np.r_[np.diff(np.log(close)), 0.0]
    assert np.allclose(gross_ok(pos, close), exp_g) and not np.allclose(gross_shifted(pos, close), exp_g)  # сдвиг на день


# ---- известные ответы метрик ----
def test_sharpe_trading_uses_ddof1():
    d = mk([1, 1, 1, 1], [0.02, 0.0, 0.02, 0.0])
    p = Y.portfolio_ew(d, RF0, comm=0.0)
    got = Y.metrics(p)["sharpe_trading"]
    assert got == pytest.approx(0.01 * sqrt(252) / np.std([0.02, 0, 0.02, 0], ddof=1))


def test_empty_flat_tape_gives_zero_not_nan():
    d = mk([0] * 40, [0.0] * 40)
    m = Y.metrics(Y.portfolio_ew(d, RF0))
    assert m["sharpe_trading"] == 0.0 and m["exposure"] == 0.0 and m["max_dd_trading"] == 0.0
    assert K.journal(d)[0].empty


def test_hole_in_tape_averages_over_present_rows():
    a = mk([1, 1, 1], [0.03, 0.03, 0.03], "AAA")
    b = mk([1, 1], [0.01, 0.01], "BBB").iloc[[0, 1]]
    d = pd.concat([a, b]).sort_values(["ticker", "date"])
    p = Y.portfolio_ew(d, RF0, comm=0.0)
    assert p["portfolio_return"].round(10).tolist() == [0.02, 0.02, 0.03]


def test_per_ticker_stats_known():
    pos = [0, 1, 1, 0, -1, 0] + [0] * 30
    gross = [0, .02, -.01, 0, .01, 0] + [0] * 30
    r = Y.per_ticker_stats(mk(pos, gross), comm=0.0)
    assert r["entries"] == 2 and r["win_rate"] == pytest.approx(200 / 3)  # дни с позицией: +,-,+
    assert r["max_dd_pct"] == pytest.approx(1.0)  # просадка суммы: пик 0,02 → 0,01


def test_sum_of_trade_results_equals_daily_net():
    rng = np.random.default_rng(7)
    pos = rng.choice([-1.0, 0.0, 1.0], size=300)
    d = mk(pos, rng.normal(0, 0.01, 300) * pos)
    tr, parts = K.journal(d, C)
    assert tr["rezultat"].sum() == pytest.approx(net_ok(d).sum(), abs=1e-12)
    assert parts["amount"].sum() == pytest.approx(net_ok(d).sum(), abs=1e-12)


def test_zero_result_trade_and_open_trade_flag():
    tr, _ = K.journal(mk([0, 1, 1], [0, 0.0, 0.0]), C)
    assert len(tr) == 1 and bool(tr.loc[0, "otkryta"]) and tr.loc[0, "rezultat"] == pytest.approx(-C)


def test_drop_trade_removes_exactly_its_contribution():
    d = REV
    tr, _ = K.journal(d, C)
    d2 = U.drop_trades(d, tr, [int(tr.trade_id.iloc[0])])
    assert net_ok(d2).sum() == pytest.approx(net_ok(d).sum() - tr["rezultat"].iloc[0], abs=1e-12)


def test_real_data_reproduces_stored_sharpe_s5_s6_a():
    rf = Y.load_rf_stored()
    for st, want in (("S5", 1.217), ("S6", 2.059)):
        assert Y.metrics(Y.portfolio_ew(Y.load_pos("A", st), rf))["sharpe"] == pytest.approx(want, abs=0.0015)
