"""Т-005, Л30: круг 9 — починка `--check` (итог Т-004 привязан к открытиям 1–17), дивиденды (последний день с дивидендом, зачисление после налога, прямая корректировка ряда), отсечка как событие
(`exd`, `runA`, `runB`), внутридневные правила без ночной позиции (S3i, S4i), сетка круга 9, `--vorota` для точек круга 9 (на синтетике).
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): дивиденд зачислен в день отсечки вошедшему в этот день; корректировка меняет цены до отсечки;
строка реестра позже 30.12.2021 видна на разработке; у внутридневной точки позиция переносится через ночь; диапазон открытия включает текущий бар; дивиденд без налога.
Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402


def caught(check, *a, **k):
    """True, если проверка упала (мутант пойман)."""
    try:
        check(*a, **k)
    except AssertionError:
        return True
    return False


# ───────────── пункт 0: итог Т-004 и открытия 18+ ─────────────
def _with_extra_openings(tmp_path, n_extra):
    """Копия `vorota.csv` и `vorota_dop.csv` с n_extra дописанными строками открытий (копия последней строки с новым номером): итог Т-004 не должен их видеть."""
    for name in ("vorota.csv", "vorota_dop.csv"):
        rows = list(csv.reader(open(R.CEL / name, newline="", encoding="utf-8")))
        head, body = rows[0], rows[1:]
        for k in range(n_extra):
            x = list(body[-1])
            x[0] = str(len(body) + 1)
            body.append(x)
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + body)
    return tmp_path / "vorota.csv"


def test_itog_ignores_openings_after_17_and_equals_itog_of_first_17(tmp_path, monkeypatch):
    real_n = len(V.read_rows(V.VOROTA))
    assert real_n >= ITOG.N_OPEN_ITOG == 17                                       # в репозитории уже открытия 18–24
    p17 = tmp_path / "a"
    p30 = tmp_path / "b"
    p17.mkdir()
    p30.mkdir()
    monkeypatch.setattr(V, "VOROTA", _with_extra_openings(p17, 17 - real_n) if real_n < 17 else V.VOROTA)
    rows17 = ITOG.inputs()[:4]
    monkeypatch.setattr(V, "VOROTA", _with_extra_openings(p30, 6))
    rows30 = ITOG.inputs()[:4]
    assert len(rows30[0]) == 17 and len(rows30[1]) == 17                          # открытия 18+ в итог Т-004 не входят
    assert rows30 == rows17 and rows30[2] == 13                                    # лучший — открытие 13, как в итоге Т-004


def test_check_itog_is_green_with_extra_openings_and_document_is_byte_identical(tmp_path, monkeypatch):
    before = ITOG.DOC_PATH.read_bytes()
    monkeypatch.setattr(V, "VOROTA", _with_extra_openings(tmp_path, 3))
    monkeypatch.setattr(D, "gate", lambda: (_ for _ in ()).throw(AssertionError("итог бары ворот не читает")))
    assert ITOG.check_itog() == []
    assert ITOG.DOC_PATH.read_bytes() == before


# ───────────── дивиденды: последний день с дивидендом (T+2, T+1) ─────────────
def d64(*xs):
    return np.array(xs, dtype="datetime64[D]")


CAL_2019 = d64("2019-06-07", "2019-06-10", "2019-06-11", "2019-06-13", "2019-06-14", "2019-06-17")      # 12.06.2019 — праздник: торгов нет
CAL_2018 = d64("2018-07-10", "2018-07-11", "2018-07-12", "2018-07-13", "2018-07-16", "2018-07-17")
CAL_2021 = d64("2021-06-29", "2021-06-30", "2021-07-01", "2021-07-02", "2021-07-05", "2021-07-06")


def test_last_cum_t2_hand_checked_on_three_real_payouts():
    """Три выплаты свода, проверенные вручную по календарю баров: SBER реестр чт 13.06.2019 → 10.06; ALRS реестр сб 14.07.2018 (последний торговый день пт 13.07) → 11.07;
    ALRS реестр вс 04.07.2021 (последний торговый день пт 02.07) → 30.06; день отсечки — следующий торговый (по ценам: падение закрытия 249 → 235,89 у SBER, 106 → 100,25 у ALRS)."""
    for cal, rec, cum, gap in ((CAL_2019, "2019-06-13", "2019-06-10", "2019-06-11"), (CAL_2018, "2018-07-14", "2018-07-11", "2018-07-12"), (CAL_2021, "2021-07-04", "2021-06-30", "2021-07-01")):
        got = DIV.last_cum(d64(rec), cal)
        assert got[0] == np.datetime64(cum)
        g, ok = DIV.gap_index(cal, got)
        assert ok[0] and cal[g[0]] == np.datetime64(gap)


def test_last_cum_t1_from_31_07_2023_and_mutation_is_caught(monkeypatch):
    cal = np.array(pd.bdate_range("2023-07-17", periods=30), dtype="datetime64[D]")

    def check():
        assert DIV.last_cum(d64("2023-07-28"), cal)[0] == np.datetime64("2023-07-26")           # реестр до границы: T+2
        assert DIV.last_cum(d64("2023-07-31"), cal)[0] == np.datetime64("2023-07-28")           # реестр с 31.07.2023: T+1
        assert DIV.last_cum(d64("2023-08-05"), cal)[0] == np.datetime64("2023-08-03")           # суббота: последний торговый день пт 04.08, T+1 → чт 03.08
    check()
    monkeypatch.setattr(DIV, "T1_FROM", np.datetime64("2030-01-01"))                              # мутация: T+1 не вводится
    assert caught(check)


def test_last_cum_outside_calendar_is_nat_not_a_wrong_day():
    cal = d64("2020-01-06", "2020-01-07", "2020-01-08")
    out = DIV.last_cum(d64("2020-01-07", "2020-02-01", "2019-12-01"), cal)
    assert np.isnat(out).tolist() == [True, True, True]                                          # раньше начала (нужны два дня до реестра), позже конца, раньше начала


# ───────────── дивиденд в доходности ─────────────
from test_trend_cel3 import mk3_from  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_strat as S  # noqa: E402

TAX = 0.87


def one_ticker(prices, rec_idx=7, dps=10.0, announce_idx=2, godna=1, n=None):
    """Рынок из одной бумаги AFLT (9 часовых баров в день, все равны закрытию дня), свод из одной выплаты: реестр в дне rec_idx → последний день с дивидендом rec_idx − 2, день отсечки rec_idx − 1."""
    mk, days = mk3_from({"AFLT": np.asarray(prices, float)}, np.asarray(prices, float))
    cal = mk.cal["D"]
    df = pd.DataFrame([("AFLT", pd.Timestamp(cal[rec_idx]), dps, pd.Timestamp(cal[announce_idx]), godna, 1)], columns=DIV.COLS)
    return mk, DIV.events_by_ticker(df, cal), days


PR = [100.0] * 6 + [90.0] * 6                                       # дни 0–5 по 100; день 6 (отсечка, дивиденд 10) — 90; последний день с дивидендом — 5
G = 6
LASTBAR_CUM = 5 * 9 + 8


def state_through(first_bar, last_bar=None, n=12 * 9):
    s = np.zeros(n)
    s[first_bar:(n if last_bar is None else last_bar + 1)] = 1.0
    return s


def day_gain(mk, s, kind="close"):
    b = mk.bars["H1"]["AFLT"]
    return M.bar_series(b, s)["g_" + kind]


def test_dividend_goes_only_to_holder_at_close_of_last_cum_day_after_tax():
    mk, ev, _ = one_ticker(PR)
    mkd = DIV.with_dividends(mk, ev, False)
    holder, entrant = state_through(0, LASTBAR_CUM), state_through(LASTBAR_CUM + 1)
    want = np.log((90 + 10 * TAX) / 100)                                                          # держал через гэп: цена 100 → 90 плюс 8,7 после налога
    assert day_gain(mkd, holder)[G] == pytest.approx(want, abs=1e-12)
    assert day_gain(mkd, entrant)[G] == 0.0                                                        # вошёл на закрытии первого бара дня отсечки или позже: дивиденда нет и падения тоже
    assert day_gain(mkd, state_through(LASTBAR_CUM + 1))[G + 1:].sum() == 0.0
    raw = day_gain(mk, holder)
    assert raw[G] == pytest.approx(np.log(0.9)) and day_gain(mkd, holder)[:G].tolist() == raw[:G].tolist()   # без дивидендов — падение 10 %; до отсечки строка не меняется


def test_dividend_next_execution_goes_to_who_holds_the_gap_and_entrant_gets_nothing():
    mk, ev, _ = one_ticker(PR)
    mkd = DIV.with_dividends(mk, ev, False)
    holder = state_through(0, LASTBAR_CUM - 1)                                                   # держит через гэп при `next`: состояние на предпоследнем баре дня = 1
    assert day_gain(mkd, holder, "next")[G] == pytest.approx(np.log((90 + 10 * TAX) / 100), abs=1e-12)
    assert day_gain(mkd, state_through(LASTBAR_CUM), "next")[G] == 0.0                            # решение на закрытии последнего бара исполняется на открытии отсечки: гэп держал не он


def check_credit(mk, ev):
    mkd = DIV.with_dividends(mk, ev, False)
    assert day_gain(mkd, state_through(LASTBAR_CUM + 1))[G] == 0.0                                 # вошедший в день отсечки — без дивиденда
    assert day_gain(mkd, state_through(0, LASTBAR_CUM))[G] == pytest.approx(np.log((90 + 10 * TAX) / 100), abs=1e-12)


def test_credit_mutations_are_caught(monkeypatch):
    mk, ev, _ = one_ticker(PR)
    check_credit(mk, ev)
    monkeypatch.setattr(M, "div_extra", lambda div, rc, ro, p, pp, s: (s * np.log1p(div / rc), pp * np.log1p(div / ro)))        # мутация: зачислено по состоянию дня отсечки (вошедшему)
    assert caught(check_credit, mk, ev)
    monkeypatch.undo()
    monkeypatch.setattr(DIV, "DIV_NALOG", 1.0)                                                                                   # мутация: дивиденд без налога
    assert caught(check_credit, mk, ev)


def test_dividend_zero_on_other_days_and_without_events_series_is_bytewise_the_old_one():
    mk, ev, _ = one_ticker(PR)
    b = mk.bars["H1"]["AFLT"]
    s = state_through(0)
    a, c = M.bar_series(b, s), M.bar_series(DIV.with_dividends(mk, {}, False).bars["H1"]["AFLT"], s)
    assert all(np.array_equal(a[k], c[k]) for k in a)
    assert b.div is None and DIV.with_dividends(mk, ev, False).bars["H1"]["AFLT"].div.sum() == pytest.approx(10 * TAX)


# ───────────── прямо скорректированный ряд ─────────────
def test_adjusted_series_has_no_false_breakdown_and_does_not_touch_the_past():
    prices = [100, 101, 102, 103, 104, 105, 95, 96, 97, 98, 99, 100]                                # день 6: отсечка, дивиденд 10 при закрытии накануне 105
    mk, ev, _ = one_ticker(prices)
    raw, adj = mk.bars["D"]["AFLT"], DIV.with_dividends(mk, ev, True).bars["D"]["AFLT"]

    def check(adj_bars):
        st_raw = S.donchian_state(raw.h, raw.l, raw.c, 3, 3, False)
        st_adj = S.donchian_state(adj_bars.h, adj_bars.l, adj_bars.c, 3, 3, False)
        assert st_raw[5] == 1 and st_raw[G] == 0                                                    # сырой ряд: ложный пробой вниз в день отсечки
        assert st_adj[5] == 1 and st_adj[G] == 1                                                    # скорректированный: позиция остаётся
        assert adj_bars.c[:G].tolist() == raw.c[:G].tolist() and adj_bars.h[:G].tolist() == raw.h[:G].tolist()   # прошлое не меняется
        assert adj_bars.c[G] == pytest.approx(95 / (1 - 10 / 105)) and adj_bars.rc[G] == 95.0       # цены с дня отсечки делятся на (1 − D/закрытие накануне); реальные — в rc
    check(adj)


def test_adjust_factor_mutation_touching_the_past_is_caught(monkeypatch):
    def check():
        f = DIV.adjust_factor(8, [5], [10.0], [100.0])
        assert f[:5].tolist() == [1.0] * 5 and f[5:] == pytest.approx([1 / 0.9] * 3)                  # до дня отсечки множитель 1: прошлое не меняется
        mk, ev, _ = one_ticker([100, 101, 102, 103, 104, 105, 95, 96, 97, 98, 99, 100])
        assert DIV.with_dividends(mk, ev, True).bars["H1"]["AFLT"].c[:6 * 9].tolist() == mk.bars["H1"]["AFLT"].c[:6 * 9].tolist()
    check()

    def mutant(n, gaps, dps, cprev):
        out = np.ones(n)
        for g, d, c in zip(gaps, dps, cprev):
            out[:g] *= 1.0 - d / c                                                                    # мутация: цены ДО отсечки умножаются на (1 − D/c) (обратная корректировка)
        return out
    monkeypatch.setattr(DIV, "adjust_factor", mutant)
    assert caught(check)


def test_adjust_factor_refuses_dividend_not_below_price():
    with pytest.raises(ValueError):
        DIV.adjust_factor(5, [2], [100.0], [100.0])


# ───────────── отсечка как событие: exd, runA, runB ─────────────
def pos_by_day(mk, kind="close", s=None):
    b = mk.bars["H1"]["AFLT"]
    s = np.ones(len(b.c)) if s is None else s
    return M.bar_series(b, s)["pos"]


def exd_market(mk, ev):
    return DIV.event_masks(DIV.with_dividends(mk, ev, True), ev, "exd")


def check_exd(make):
    mk, ev, _ = one_ticker(PR)
    m = make(mk, ev)
    pos = pos_by_day(m)
    assert pos[1:G].tolist() == [1.0] * (G - 1) and pos[G] == 0.0 and pos[G + 1] == 1.0       # до отсечки в рынке; в день отсечки — нет; со следующего дня — вновь (сигнал на закрытии дня отсечки)
    for kind in ("close", "next"):
        assert day_gain(m, np.ones(12 * 9), kind)[G] == 0.0                                       # ни падения, ни дивиденда: выход по закрытию последнего дня с дивидендом в обоих исполнениях


def test_exd_exits_before_the_cutoff_in_both_executions_and_mutations_are_caught():
    check_exd(exd_market)
    assert caught(check_exd, lambda mk, ev: DIV.with_dividends(mk, ev, True))                       # мутация: правила exd нет — позиция идёт через отсечку


def test_exd_without_close_exit_flag_leaks_through_the_next_execution_gap():
    def no_xc(mk, ev):
        m = exd_market(mk, ev)
        from dataclasses import replace
        return replace(m, bars={tf: {t: replace(b, xc=np.zeros(len(b.c))) for t, b in per.items()} for tf, per in m.bars.items()})
    assert caught(check_exd, no_xc)                                                                  # мутация: выход по закрытию не фиксируется — при `next` позиция держит гэп


def test_run_a_trades_only_between_announcement_and_last_cum_day_and_run_b_up_to_20_sessions_after():
    prices = [100.0] * 6 + [90.0] * 24
    mk, ev, _ = one_ticker(prices)
    ma = DIV.event_masks(DIV.with_dividends(mk, ev, True), ev, "runA")
    pa = pos_by_day(ma)
    assert pa[:3].tolist() == [0.0] * 3 and pa[3] == pytest.approx(8 / 9) and pa[4] == 1.0 and pa[5] == 1.0 and pa[G:].tolist() == [0.0] * (len(pa) - G)    # окно: сессии 3…5 (после объявления в дне 2)
    assert day_gain(ma, np.ones(len(prices) * 9))[G] == 0.0                                              # дивиденд не получен и падения нет
    mb = DIV.event_masks(DIV.with_dividends(mk, ev, True), ev, "runB")
    pb = pos_by_day(mb)
    end = G + DIV.RUN_B_AFTER
    assert pb[:3].tolist() == [0.0] * 3 and pb[4:end + 1].tolist() == [1.0] * (end - 3) and pb[end + 1:].tolist() == [0.0] * (len(pb) - end - 1)
    assert day_gain(mb, np.ones(len(prices) * 9))[G] == pytest.approx(np.log((90 + 10 * TAX) / 100), abs=1e-12)   # дивиденд зачислен


def test_run_a_b_need_confirmed_announcement_date():
    mk, ev, _ = one_ticker([100.0] * 6 + [90.0] * 24, godna=0)
    for kind in ("runA", "runB"):
        m = DIV.event_masks(DIV.with_dividends(mk, ev, True), ev, kind)
        assert pos_by_day(m).sum() == 0.0                                                            # `godna` = 0 — окна нет, бумага не торгует


# ───────────── свод: обрезка по дате реестра при чтении ─────────────
def svod_file(tmp_path):
    p = tmp_path / "svod.csv"
    p.write_text("ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\nSBER,2021-12-30,10.0,2021-05-01,1,,1\nSBER,2022-01-10,99.0,2021-12-01,1,,1\n"
                 "SBER,2026-02-03,5.0,2025-12-01,1,,1\nSBER,2026-03-02,7.0,2026-01-01,1,,1\n", encoding="utf-8")
    return p


def test_svod_is_cut_by_record_date_at_read_and_gate_mode_only_inside_gate(tmp_path):
    p = svod_file(tmp_path)

    def check(read):
        got = read("razrabotka", p)
        assert got["record"].max() == pd.Timestamp("2021-12-30") and got["dps"].tolist() == [10.0]            # строка 2022-01-10 в память не попала
    check(DIV.read_svod)
    with pytest.raises(PermissionError):
        DIV.read_svod("vorota", p)                                                                              # ворота — только внутри gate()
    with D.gate():
        v = DIV.read_svod("vorota", p)
    assert v["record"].max() == pd.Timestamp("2026-02-03") and len(v) == 3                                     # 2026-03-02 — позже границы ворот


def test_svod_mutation_row_after_30_12_2021_visible_on_development_is_caught(monkeypatch, tmp_path):
    p = svod_file(tmp_path)

    def check():
        assert DIV.read_svod("razrabotka", p)["record"].max() <= pd.Timestamp("2021-12-30")
    check()
    monkeypatch.setattr(DIV, "cut_date", lambda mode: pd.Timestamp("2030-01-01"))                              # мутация: граница не применяется
    assert caught(check)


def test_events_take_only_godna_korr_one_and_17_tickers():
    df = pd.DataFrame([("SBER", pd.Timestamp("2020-01-10"), 5.0, pd.NaT, 1, 1), ("SBER", pd.Timestamp("2020-01-13"), 5.0, pd.NaT, 1, 0), ("XXXX", pd.Timestamp("2020-01-10"), 5.0, pd.NaT, 1, 1),
                       ("SBER", pd.Timestamp("2020-01-14"), 0.0, pd.NaT, 1, 1)], columns=DIV.COLS)
    cal = np.array(pd.bdate_range("2020-01-01", periods=20), dtype="datetime64[D]")
    ev = DIV.events_by_ticker(df, cal)
    assert list(ev) == ["SBER"] and len(ev["SBER"]) == 1 and ev["SBER"]["dps"].tolist() == [5.0]


# ───────────── внутридневные правила ─────────────
import cel_intra as INT  # noqa: E402


def intraday_bars(h, c, per=9):
    h, c = np.asarray(h, float), np.asarray(c, float)
    n = len(c)
    day = np.repeat(np.datetime64("2020-01-06") + np.arange(n // per), per)
    days, didx = np.unique(day, return_inverse=True)
    z = np.zeros(n, np.int8)
    return D.Bars(o=c.copy(), h=h, l=c * 0.99, c=c, day=day, didx=didx.astype(np.int64), days=days, cal=np.arange(len(days)), fown=z, fmkt=z)


DAY1_H = [10, 9, 9, 9, 12, 12, 12, 12, 12]


def s3i_case():
    h = DAY1_H + [10] * 9 + [10, 9, 9, 9, 9, 9, 9, 9, 20]
    c = [9.5, 9.0, 9.0, 11, 10, 10, 10, 10, 10] + [9] * 9 + [9, 9, 9, 9, 9, 9, 9, 9, 15]
    return intraday_bars(h, c, 9)


def test_s3i_one_entry_per_day_flat_at_day_end_and_opening_range_uses_completed_bars_only():
    b = s3i_case()
    s = INT.state_s3i(b, 1, 0)
    assert s[:9].tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 0]                                           # вход на баре 3 (11 > 10, максимума первого бара), последний бар дня — 0
    assert s[9:18].sum() == 0
    assert s[18:].tolist() == [0] * 9                                                              # вход на последнем баре дня не даёт позиции: ночью 0


def test_s3i_previous_days_condition_and_incomplete_range_gives_no_entry():
    b = s3i_case()
    assert INT.state_s3i(b, 1, 1)[:9].sum() == 0                                                   # D = 1: нет предыдущего дня — входа нет
    two = intraday_bars([10, 9, 9, 9, 9, 9, 9, 12, 9] + [10, 9, 9, 9, 9, 9, 9, 9, 9], [9, 9, 9, 9, 9, 9, 9, 9, 9] + [9.5, 11, 11, 11, 11, 11, 11, 11, 11])
    assert INT.state_s3i(two, 1, 0)[9:].tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 0]                    # D = 0: достаточно первого бара (10 < 11)
    assert INT.state_s3i(two, 1, 1)[9:].sum() == 0                                                  # D = 1: нужно выше максимума вчерашнего дня (12) — 11 не выше
    h = [10, 12] + [12] * 7
    c = [9.5, 11, 11, 11, 11, 11, 11, 11, 11]
    b2 = intraday_bars(h, c)
    assert INT.state_s3i(b2, 2, 0).sum() == 0                                                      # k = 2: бар 1 закрылся выше первого бара, но диапазон ещё не завершён; выше максимума двух баров (12) — нет
    c3 = [9.5, 11, 13, 13, 13, 13, 13, 13, 13]
    b3 = intraday_bars([10, 12, 14] + [14] * 6, c3)
    assert INT.state_s3i(b3, 2, 0)[:9].tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 0]                     # завершён после двух баров: вход на баре 2


def test_s3i_condition_of_previous_day_state():
    two = intraday_bars([10] * 18, [9] * 9 + [9.5, 11, 11, 11, 11, 11, 11, 11, 11])
    yes, no = np.ones(18), np.zeros(18)
    assert INT.state_s3i(two, 1, 0, yes)[9:].tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 0]               # основа в длинном состоянии на закрытии прошлого дня — вход разрешён
    assert INT.state_s3i(two, 1, 0, no).sum() == 0                                                  # не в длинном — входа нет
    brk = intraday_bars([10, 9, 9, 9, 9, 9, 9, 9, 9] + [10] * 9, [9.5, 11, 11, 11, 11, 11, 11, 11, 11] + [9] * 9)
    assert INT.state_s3i(brk, 1, 0, yes)[:9].sum() == 0 and INT.state_s3i(brk, 1, 0)[:9].sum() > 0  # у первого дня прошлого дня нет: с условием входа нет, без условия — есть


def check_intraday_flat(b):
    for mod in (lambda x: INT.state_s3i(x, 1, 0), lambda x: INT.state_s4i(x, 20, 2, "re", d=np.ones(len(x.c), np.int8))):
        s = mod(b)
        last = np.flatnonzero(np.r_[b.day[1:] != b.day[:-1], True])
        assert s[:last[0] + 1].sum() > 0                                                               # в течение дня позиция бывает
        assert s[last].sum() == 0                                                                      # ночью позиция 0: состояние последнего бара каждого дня — 0
        assert np.r_[0, s[:-1]][last[:-1] + 1].sum() == 0                                              # позиция первого бара следующего дня — 0


def test_intraday_position_never_crosses_the_night_and_mutation_is_caught(monkeypatch):
    b = intraday_bars([10] * 9 + [12] * 9, [9.5, 11, 11, 11, 11, 11, 11, 11, 11] + [13] * 9)
    check_intraday_flat(b)
    monkeypatch.setattr(INT, "close_day", lambda s, last: None)                                           # мутация: последний бар дня не закрывается
    assert caught(check_intraday_flat, b)


def test_intraday_next_execution_exits_at_close_of_last_bar_so_the_night_gap_is_not_held():
    c = [10.0] * 9 + [12.0] * 9                                                                       # гэп 10 → 12 между днями
    b = intraday_bars(np.array(c) * 1.001, c)
    fake = D.Market(mode="razrabotka", last=pd.Timestamp("2021-12-30"), bars={"H1": {"AFLT": b}}, cal={})
    s = np.zeros(18)
    s[1:8] = 1.0                                                                                      # вход на закрытии бара 1, последний бар дня — 0

    def check(make):
        for kind in ("close", "next"):
            assert M.bar_series(make(fake).bars["H1"]["AFLT"], s)["g_" + kind][1] == 0.0               # ночной гэп позицией не держится ни при `close`, ни при `next`
    check(INT.intraday_market)
    assert caught(check, lambda mk: mk)                                                               # мутация: выход на последнем баре при `next` — по открытию следующего бара (через гэп)


def test_s3i_opening_range_mutations_are_caught(monkeypatch):
    h = [10, 12] + [12] * 7
    c = [9.5, 11, 11, 11, 11, 11, 11, 11, 11]

    def check():
        assert INT.state_s3i(intraday_bars(h, c), 2, 0).sum() == 0                                        # диапазон из двух баров не завершён к бару 1, максимум после завершения — 12 > 11
    check()
    monkeypatch.setattr(INT, "opening_high", lambda hh, start, k, j: float(hh[start:min(start + k, j)].max()) if j > start else float("nan"))   # мутация: незавершённый диапазон (только прошлые бары)
    assert caught(check)
    monkeypatch.undo()

    def check_breakout():
        assert INT.state_s3i(intraday_bars([10, 12, 9, 9, 12, 12, 12, 12, 12], [9.5, 9, 9, 11, 10, 10, 10, 10, 10]), 1, 0)[3] == 1      # диапазон — первый бар (10), а не все бары до текущего (12)
    check_breakout()
    monkeypatch.setattr(INT, "opening_high", lambda hh, start, k, j: float(hh[start:j + 1].max()))        # мутация: в диапазон входит текущий бар — пробой невозможен
    assert caught(check_breakout)


def test_s4i_ev_enters_only_on_flip_up_inside_day_re_also_on_second_bar_and_exits_on_flip_down():
    d = np.array([-1, -1, 1, 1, 1, -1, -1, 1, 1] + [1] * 9 + [-1] * 9, np.int8)
    b = intraday_bars([10] * 27, [10] * 27)
    ev = INT.state_s4i(b, 20, 2, "ev", d)
    assert ev[:9].tolist() == [0, 0, 1, 1, 1, 0, 0, 1, 0]                                          # переворот вверх на баре 2, выход при перевороте вниз на баре 5, снова вход на баре 7, последний бар — 0
    assert ev[9:18].sum() == 0                                                                      # день с направлением вверх с первого бара: переворота внутри дня нет
    re_ = INT.state_s4i(b, 20, 2, "re", d)
    assert re_[:9].tolist() == [0, 0, 1, 1, 1, 0, 0, 1, 0]                                         # второй бар дня — направление вниз: входа по второму бару нет
    assert re_[9:18].tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 0]                                       # второй бар, направление вверх — вход
    assert re_[18:].sum() == 0


def test_s4i_states_cd_runs_supertrend_on_hourly_and_selection_state_is_per_ticker():
    b = intraday_bars(np.linspace(10, 30, 36), np.linspace(10, 30, 36) - 0.1)
    s = INT.state_s4i(b, 5, 2, "re")
    assert set(np.unique(s)) <= {0, 1} and s[8] == 0 and s[17] == 0 and s[26] == 0 and s[35] == 0


# ───────────── сетка круга 9 ─────────────
import cel_grid9 as G9  # noqa: E402


def test_grid9_has_104_unique_points_families_and_neighbour_rules():
    pts = G9.krug9()
    assert len(pts) == 104 and len({p.name for p in pts}) == 104
    assert {f: len(G9.family_nodes(f)) for f in G9.FAMILY_RU9} == {"CA": 24, "CB": 24, "CC": 16, "CD": 40}
    names = [p.name for p in pts]
    assert names[0] == "S3-H1-N50-MN-L-f0+dv" and names[24] == "S3-H1-N50-MN-L-f0+dvs" and names[48].endswith("+exd") and names[64].startswith("S3i-H1-k1-D0")
    assert G9.neighbours_names("S3-H1-N50-MN-L-f0+lm63top4wNu+dv") == ["S3-H1-N50-MN-L-f0+lm63top3wNu+dv", "S3-H1-N50-MN-L-f0+lm63top6wNu+dv"]
    assert G9.neighbours_names("S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv") == [] and G9.neighbours_names("S3-H1-N50-MN-L-f0+exd") == []
    assert G9.neighbours_names("S3i-H1-k1-D5-L-c0") == ["S3i-H1-k1-D1-L-c0", "S3i-H1-k1-D20-L-c0"]
    assert sorted(G9.neighbours_names("S4i-H1-p20-m2-L-ev")) == ["S4i-H1-p20-m3-L-ev", "S4i-H1-p50-m2-L-ev"]
    for p in pts:
        for q in G9.neighbours_names(p.name):
            assert p.name in G9.neighbours_names(q) and G9.all_by_name9()[q].fam == p.fam
    assert sum(p.o("top") == 3 and p.wts == "1/N" for p in pts if p.fam == "CD") == 16 and {p.strat for p in pts if p.r9 == "S4i"} == {"S4"}


def test_grid9_sources_are_registered_points_of_circles_4_to_8():
    old = G9.G8.all_by_name8()
    for p in G9.krug9():
        if p.fam != "CD":
            assert p.src in old and p.base == p.src and old[p.src].strat == p.strat


# ───────────── реестр и ворота ─────────────
import hashlib  # noqa: E402
import subprocess  # noqa: E402
import cel_run9 as R9  # noqa: E402

SHA_FIRST_1051_LINES = "e2cf9c38a996a448d37b03c8cb4f53aa02bac581fae3d44f00bf20843e35c72e"          # sha256 заголовка и строк 1–1050 реестра в коммите 60b71d35a


def test_reestr_first_1050_rows_are_those_of_commit_60b71d35a_and_circle9_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    assert hashlib.sha256(b"\n".join(raw[:1051]) + b"\n").hexdigest() == SHA_FIRST_1051_LINES
    df = R.read_reestr(last_krug=9)
    assert len(R.read_reestr(last_krug=None)) == 1050                                                   # None — круги 1–8 (заморожены тестами кругов 1–8)
    if len(df) > 1050:
        d9 = df[df["krug"] == 9]
        assert len(df) == 1154 and list(d9["name"]) == [p.name for p in G9.krug9()] and list(d9["num"]) == list(range(1051, 1155))
        assert d9[["ret_k", "tpy_k", "mera_k", "K_k"]].notna().all().all() and set(d9["fam"]) == set(G9.FAMILY_RU9)


def test_append_reestr9_refuses_repeat_and_only_appends(tmp_path):
    p = tmp_path / "r.csv"
    base = pd.DataFrame([{c: 0.5 for c in R9.COLS9} | {"name": "a", "num": 1, "dd_port": -1.0, "wr_t": 50.0, "ret_k": 1.0}])
    base.to_csv(p, index=False)
    new = pd.DataFrame([{c: 0.7 for c in R9.COLS9} | {"name": "b", "num": 2}])
    R9.append_reestr9(new, p)
    out = pd.read_csv(p)
    assert list(out["name"]) == ["a", "b"]
    with pytest.raises(SystemExit):
        R9.append_reestr9(new, p)
    with pytest.raises(SystemExit):
        R9.append_reestr9(new.assign(name="c", num=9), p)


def synth_gate_market(mode):
    assert D.last_day(mode) == pd.Timestamp("2026-02-03")
    n = 1400
    r = np.random.default_rng(5)
    closes = {t: 100 * np.exp(np.cumsum(r.normal(0.002, 0.004, n))) for t in ("AFLT", "ALRS", "SBER")}          # устойчивый рост: длинная позиция держится
    mk, _ = mk3_from(closes, closes["AFLT"], rate=pd.Series(0.08, index=pd.date_range("2019-01-01", "2026-03-01")), start="2020-06-01")
    return mk


def test_gate_opens_circle9_pair_dividends_read_only_inside_gate(tmp_path, monkeypatch):
    s3, s4 = "S3-H1-N50-MN-L-f0+dv", "S4-H4-p40-m3-L-f0+dvs"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n06.12.2026,{s3},{s4},P-1\n", encoding="utf-8")
    svod = tmp_path / "svod.csv"
    svod.write_text("ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\nAFLT,2023-05-10,4.0,2023-04-01,1,,1\nAFLT,2026-03-02,7.0,2026-01-01,1,,1\n", encoding="utf-8")
    monkeypatch.setattr(DIV, "SVOD", svod)
    seen = []
    real = DIV.read_svod
    monkeypatch.setattr(DIV, "read_svod", lambda mode, path=None: (seen.append((mode, D._GATE["open"])), real(mode, path))[1])
    kw = {"propusk": tmp_path / "propuska.csv", "vorota": tmp_path / "vorota.csv", "outroot": tmp_path / "vorota", "loader": None, "loader3": synth_gate_market,
          "kr": pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))}
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)]                                                                  # дивиденды режима ворот прочитаны внутри gate()
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{s3}.parquet")
    assert row["num"] == 1 and q["date"].min() >= pd.Timestamp("2022-01-03") and (tmp_path / "vorota" / "1" / f"{s4}.parquet").exists()
    assert (tmp_path / "vorota_dop.csv").exists() and (tmp_path / "vorota_k.csv").exists()
    with pytest.raises(PermissionError):
        DIV.read_svod("vorota", svod)


def test_gate_circle9_dividend_changes_series_against_point_without_dividends(tmp_path, monkeypatch):
    svod = tmp_path / "svod.csv"
    svod.write_text("ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\nAFLT,2023-05-10,8.0,2023-04-01,1,,1\n", encoding="utf-8")
    monkeypatch.setattr(DIV, "SVOD", svod)
    with D.gate():
        mk = synth_gate_market("vorota")
        bundle = R9.Bundle(mk, "vorota")
    pt = G9.all_by_name9()["S3-H1-N50-MN-L-f0+dv"]
    wc, _ = R9.wides9(bundle, pt)
    base, _ = R9.R8.wides8(mk, G9.all_by_name9()[pt.base])
    j, k = D.TICKERS.index("AFLT"), D.TICKERS.index("SBER")
    diff = wc.G[:, j] - base.G[:, j]
    assert abs(diff).sum() > 0 and (diff[np.abs(wc.P[:, j]) == 0] == 0).all()                          # разница — только там, где бумага держалась через отсечку
    assert np.array_equal(wc.G[:, k], base.G[:, k])                                                      # у бумаги без выплат ряд тот же
