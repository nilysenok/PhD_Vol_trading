"""Р4-DMF: H1.8 (`final_h18`) — критерии У0–У3 на синтетике с известным ответом; режим не видит будущего; выигрыш в каждом году не требуется."""
import numpy as np
import pandas as pd

from models_v2.gl3v.stat import final_h18 as H


def synth(years_win, tick_win, n_per_year=60, seed=1, regime_gain=(0.1, 0.1)):
    """9 лет × n сессий, 17 бумаг. Гибрид a лучше эталона b в годах из `years_win` и по бумагам из `tick_win`; иначе хуже."""
    rng = np.random.default_rng(seed)
    rows = []
    for yi, y in enumerate(range(2017, 2026)):
        dates = pd.bdate_range(f"{y}-01-02", periods=n_per_year)
        # цикл «спокойно / бурно» по датам: режим виден из закрытых rv
        rv = np.where((np.arange(n_per_year) // 20) % 2 == 0, 0.5, 2.0) * (1 + 0.01 * yi)
        for k in range(17):
            sign = 1.0 if (yi in years_win and k in tick_win) else -0.2  # проигрыш мельче выигрыша: общая разность остаётся в пользу гибрида
            g = np.where(rv > 1.0, regime_gain[0], regime_gain[1]) * sign
            rows.append(pd.DataFrame({"date": dates, "ticker": f"T{k:02d}", "rv": rv, "year": y, "b": 1.0 + rng.normal(0, 0.001, n_per_year), "a": 1.0 - g}))
    return pd.concat(rows, ignore_index=True)


def test_verdict_rules_known_answers():
    assert H.verdict(True, True, True, True) == "подтверждена по принятому критерию"
    assert H.verdict(True, True, False, True) == "подтверждена частично"  # не выполнено ровно одно из У1–У3
    assert H.verdict(True, False, False, True) == "не подтверждена"
    assert H.verdict(False, True, True, True) == "не подтверждена"  # У0 не выполнено: общая разность не в пользу гибрида


def test_win_not_required_in_every_year_and_ticker():
    L = synth(set(range(9)) - {1, 5, 7}, set(range(17)) - {0, 3, 9, 12, 14})  # проигрыш в 3 годах и у 5 бумаг: 6/9 и 12/17 — порог выполнен
    r = H.h18(L, 1)
    assert (r["years_win"], r["tickers_win"]) == (6, 12) and r["u0"] and r["u1"] and r["u2"]  # проигрыши в 3 годах и у 5 бумаг критерий не ломают


def test_criteria_counts_exact_on_synthetic():
    L = synth(set(range(9)), set(range(17)))
    r = H.h18(L, 1)
    assert (r["years_win"], r["tickers_win"], r["u0"], r["u1"], r["u2"], r["u3"]) == (9, 17, True, True, True, True) and r["verdict"].startswith("подтверждена по")
    bad = H.h18(synth(set(range(4)), set(range(17))), 1)  # выигрыш только в 4 годах из 9 — У1 не выполнено
    assert bad["years_win"] == 4 and not bad["u1"] and bad["verdict"] != "подтверждена по принятому критерию"
    few = H.h18(synth(set(range(9)), set(range(11))), 1)  # выигрыш у 11 бумаг из 17 — У2 не выполнено
    assert few["tickers_win"] == 11 and not few["u2"]


def test_regime_state_uses_only_closed_targets_and_pit_threshold():
    rng = np.random.default_rng(0)
    r = rng.lognormal(size=800)
    st = H.state_series(r, 5)
    lab = H.regime_labels(st)
    r2 = r.copy()
    r2[600:] = 1e6  # будущее после сессии 600 меняется радикально
    st2, lab2 = H.state_series(r2, 5), H.regime_labels(H.state_series(r2, 5))
    assert np.array_equal(st[:605], st2[:605], equal_nan=True) and np.array_equal(lab[:605], lab2[:605])  # состояние i использует r[… i − h]: до i = 604 ничего не изменилось
    assert (lab[:H.BURN_IN] == -1).all()  # прогрев: режим не определён
    def whole(s):  # мутант: порог по всей выборке
        return np.where(np.isfinite(s), (s > np.nanmedian(s)).astype(int), -1)
    assert not np.array_equal(whole(st)[:605], whole(st2)[:605])  # метки мутанта меняются от будущего, PIT-метки — нет (проверено выше)


def test_mutation_window_with_day_d_plus_1_is_caught():
    r = np.arange(1.0, 400.0)
    st = H.state_series(r, 1)
    i = 100
    assert st[i] == np.mean(r[i - 1 - 21: i])  # окно [i − h − 21 … i − h]: последнее значение r[i − h]
    mutant = np.mean(r[i - 21: i + 2])  # мутант: окно с r[i + 1] (цель ещё не закрыта)
    assert st[i] != mutant


def test_regime_undefined_makes_u3_false():
    L = synth(set(range(9)), set(range(17)), n_per_year=20)  # 180 сессий < прогрева 252: режимы не определены
    r = H.h18(L, 1)
    assert not r["u3"] and r["regime_none_dates"] == 180 and r["u0"] and r["u1"] and r["u2"] and r["verdict"] == "подтверждена частично"
