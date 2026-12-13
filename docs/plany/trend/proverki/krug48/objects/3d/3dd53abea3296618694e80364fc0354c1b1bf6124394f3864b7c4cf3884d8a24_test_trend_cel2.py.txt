"""Т-004, Л20: движок круга 2 — известные ответы на синтетике для каждого нового элемента (стоп, время, частичный, подтверждение, объём, вход на младшем ТФ, оба отбора
бумаг, веса 1/N, составная точка G, 10-минутные бары, сетка, реестр) и мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде).
Тест в сеть и к данным ≥ 2022 не ходит. Вспомогательные функции — из `test_trend_cel.py` (Л19)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_sel as SEL  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_strat2 as S2  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars, rw_market, synth_frames, walk  # noqa: E402

COMM = M.COMM
B = lambda *x: np.array(x, bool)  # noqa: E731


def market_from_closes(closes, start="2018-01-01"):
    """Рынок из дневных закрытий (внутри дня все часовые бары равны закрытию)."""
    n = len(next(iter(closes.values())))
    days = pd.bdate_range(start, periods=n)
    d, h = [], []
    for t, c in closes.items():
        c = np.asarray(c, float)
        d.append(pd.DataFrame({"ticker": t, "date": days, "open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1}))
        for hr in range(9):
            h.append(pd.DataFrame({"ticker": t, "datetime": days + pd.Timedelta(hours=10 + hr), "open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1}))
    idx = pd.Series(np.asarray(next(iter(closes.values())), float), index=days)
    return D.build_market(pd.concat(d), pd.concat(h), idx, "razrabotka", days[-1]), days


# ───────────── движок: известные ответы ─────────────
def test_engine_equals_circle1_on_random_walk():
    c, o, h, l = walk(600, seed=8)
    b = mkbars(c, o, h, l)
    for n, m in ((20, 20), (20, 10), (55, 27)):
        ent, hold = S2.s3_arrays(b, n, m)
        assert list(S2.run_engine(ent, hold, b.c)) == list(S.donchian_state(h, l, c, n, m, False).astype(float))
    for p, mult in ((10, 3), (20, 2)):
        ent, hold = S2.s4_arrays(b, p, mult)
        assert list(S2.run_engine(ent, hold, b.c)) == list((S.supertrend_dir(h, l, c, p, mult) > 0).astype(float))


def check_stop():
    one = np.ones(7)
    s = S2.run_engine(B(0, 1, 1, 1, 1, 1, 1), np.ones(7, bool), [10, 10, 11, 12, 11.5, 10.4, 10], atr=one, stop_k=1.5)
    assert list(s) == [0, 1, 1, 1, 1, 0, 0]          # выход при закрытии ниже (наибольшее закрытие 12 − 1,5 × 1 = 10,5); вход только после погасания условия
    assert list(S2.run_engine(B(0, 1, 1, 1, 1, 1, 1), np.ones(7, bool), [10, 10, 11, 12, 11.5, 10.4, 10], atr=one)) == [0, 1, 1, 1, 1, 1, 1]      # без стопа держит


def test_trailing_stop_known_answer_and_mutation(monkeypatch):
    check_stop()
    real = S2.run_engine
    monkeypatch.setattr(S2, "run_engine", lambda *a, **k: real(*a, **{**k, "stop_k": 0.0}))         # мутация: стоп не работает
    assert caught(check_stop)


def test_time_exit_and_rearm_only_after_new_breakout():
    ent = B(0, 1, 1, 1, 1, 1, 0, 1)
    s = S2.run_engine(ent, np.ones(8, bool), np.full(8, 10.0), tmax=3)
    assert list(s) == [0, 1, 1, 1, 0, 0, 0, 1]       # T = 3 такта: вход на t=1, выход на t=4; пока условие входа не погасло (t=6) — не входит
    assert list(S2.run_engine(ent, np.ones(8, bool), np.full(8, 10.0))) == [0, 1, 1, 1, 1, 1, 1, 1]       # без выхода по времени держит (базовый выход не сработал)


def test_partial_exit_halves_position_and_charges_commission(monkeypatch):
    c = [10, 10, 11, 13, 12, 12]
    s = S2.run_engine(B(0, 1, 1, 1, 1, 1), np.array([1, 1, 1, 1, 1, 0], bool), c, atr=np.ones(6), part_k=2)
    assert list(s) == [0, 1, 1, 0.5, 0.5, 0]          # прибыль 13 − 10 ≥ 2 × ATR(1) на t=3 → половина; полный выход базовым правилом

    def check_cost():
        r = M.bar_series(mkbars([10, 10, 11, 13, 12, 12]), s)                                            # p = [0,0,1,1,.5,.5]
        assert np.allclose(r["cost"], COMM * np.array([0, 0, 1, 0, 0.5, 0]))                              # частичный выход — комиссия за половину позиции
    check_cost()
    real = M.bar_series

    def mut(b, s_, comm=COMM):                                                                           # мутация: комиссия только на входе из нуля и выходе в ноль
        r = real(b, s_, comm)
        p = np.r_[0.0, s_[:-1]]
        r["cost"] = comm * ((p != 0) != np.r_[0.0, p[:-1]].astype(bool)).astype(float)
        return r
    monkeypatch.setattr(M, "bar_series", mut)
    assert caught(check_cost)


def test_confirmation_closes_in_a_row_and_volume():
    b = mkbars([10, 10, 10, 11, 12, 12.5, 9, 8, 7, 6, 5.5, 5])
    assert list(np.flatnonzero(S2.s3_arrays(b, 3, 3, conf=1)[0])) == [3, 4, 5]
    assert list(np.flatnonzero(S2.s3_arrays(b, 3, 3, conf=2)[0])) == [4, 5]       # второе закрытие подряд выше уровня первого пробоя (10)
    assert list(np.flatnonzero(S2.s3_arrays(b, 3, 3, conf=3)[0])) == [5]
    f = mkbars([10, 10, 10, 11, 9.9, 12, 12.5])                                    # закрытие 9,9 прерывает серию: новая серия с уровнем 11 → подтверждение на t=6
    assert list(np.flatnonzero(S2.s3_arrays(f, 3, 3, conf=1)[0])) == [3, 5, 6] and list(np.flatnonzero(S2.s3_arrays(f, 3, 3, conf=2)[0])) == [6]
    v = mkbars([10, 10, 10, 11, 12, 13], day=None)
    v.v = np.array([1, 1, 1, 5, 1, 9], float)
    assert list(np.flatnonzero(S2.s3_arrays(v, 3, 3, vol=1.5)[0])) == [3, 5]      # объём бара пробоя > 1,5 × среднего 3 предыдущих баров (на t=4 объём 1 — нет)
    assert list(np.flatnonzero(S2.s3_arrays(v, 3, 3)[0])) == [3, 4, 5]


def test_s4_confirmation_direction_holds_c_bars(monkeypatch):
    d = np.array([-1, 1, 1, 1, -1, 1, -1, 1, 1], np.int8)
    monkeypatch.setattr(S, "supertrend_dir", lambda *a: d)
    b = mkbars(np.arange(9) + 10.0)
    assert list(np.flatnonzero(S2.s4_arrays(b, 10, 3, conf=2)[0])) == [2, 3, 8]
    assert list(np.flatnonzero(S2.s4_arrays(b, 10, 3, conf=3)[0])) == [3]
    s = S2.run_engine(*S2.s4_arrays(b, 10, 3, conf=2), b.c)
    assert list(s) == [0, 0, 1, 1, 0, 0, 0, 0, 1]


# ───────────── уровни старшего ТФ — только завершённые дни ─────────────
def mtf_bars():
    """Дневные бары: high 10, 11, 12, 13, low 5, 6, 7, 8; внутридневные бары — на 4-й день (индекс 3) и на 2-й."""
    days = np.datetime64("2020-01-06") + np.arange(4)
    z = np.zeros(4, np.int8)
    bd = D.Bars(o=np.full(4, 9.0), h=np.array([10, 11, 12, 13.0]), l=np.array([5, 6, 7, 8.0]), c=np.array([9, 10, 11, 12.0]), day=days, didx=np.arange(4), days=days,
                cal=np.arange(4), fown=z, fmkt=z)
    c = np.array([11.9, 12.1, 12.1, 5.5])
    day = np.array([days[3]] * 4)
    b = mkbars(c, day=day)
    return b, bd


def check_levels():
    b, bd = mtf_bars()
    assert list(S2.day_level(b, bd, "max", 2)) == [12.0] * 4          # максимум high двух ЗАВЕРШЁННЫХ дней (индексы 1, 2); high самого дня (13) не входит
    assert list(S2.day_level(b, bd, "min", 3)) == [5.0] * 4
    ent, hold = S2.s3_mtf_arrays(b, bd, 2, 3)
    assert list(ent) == [False, True, True, False] and list(hold) == [True, True, True, False]       # выход — закрытие ниже минимума 3 завершённых дней (5)... 5,5 > 5? нет: 5.5 > 5


def test_higher_tf_levels_use_completed_days_only_and_unfinished_day_mutation(monkeypatch):
    b, bd = mtf_bars()
    assert list(S2.day_level(b, bd, "max", 2)) == [12.0] * 4
    assert list(S2.day_level(b, bd, "min", 3)) == [5.0] * 4
    bd2 = D.Bars(**{**bd.__dict__, "h": bd.h.copy(), "l": bd.l.copy()})
    bd2.h[3], bd2.l[3] = 1000.0, -1000.0                              # день бара «изменился» (в будущем) — уровни те же
    assert list(S2.day_level(b, bd2, "max", 2)) == [12.0] * 4

    def check():
        assert list(S2.day_level(b, bd, "max", 2)) == [12.0] * 4
    check()
    real = S2.day_level

    def mut(b_, bd_, kind, n):                                       # мутация: берём и незавершённый день бара
        x = bd_.h if kind == "max" else bd_.l
        cm = (pd.Series(x).rolling(n).max() if kind == "max" else pd.Series(x).rolling(n).min()).values
        return cm[np.searchsorted(bd_.days, b_.day, side="right") - 1]
    monkeypatch.setattr(S2, "day_level", mut)
    assert caught(check)
    assert real is not mut


def test_mtf_s3_with_one_bar_per_day_equals_daily_signal():
    c, o, h, l = walk(500, seed=4)
    bd = mkbars(c, o, h, l)
    ent, hold = S2.s3_mtf_arrays(bd, bd, 20, 10)
    assert list(S2.run_engine(ent, hold, bd.c)) == list(S.donchian_state(h, l, c, 20, 10, False).astype(float))


def test_mtf_s4_state_known_flips_and_no_lookahead():
    c = np.array([5, 9, 11, 12, 7, 8.0])
    up = S2._st_intraday(c, np.full(6, 10.0), np.full(6, 8.0))
    assert list(up) == [0, 0, 1, 1, 0, 0]                            # вверх — закрытие выше 10, вниз — ниже 8; между границами состояние сохраняется
    cc, o, h, l = walk(300, seed=12)
    bd = mkbars(cc, o, h, l)
    full = S2.s4_mtf_state(bd, bd, 10, 3)
    bd2 = D.Bars(**{**bd.__dict__, "h": h.copy(), "l": l.copy(), "c": cc.copy()})
    bd2.h[-1], bd2.l[-1], bd2.c[-1] = h[-1] * 5, l[-1] / 5, cc[-1] * 3
    b2 = D.Bars(**{**bd.__dict__, "c": bd2.c})
    assert S2.s4_mtf_state(b2, bd2, 10, 3)[-1] != 7 and list(S2.s4_mtf_state(b2, bd2, 10, 3)[:-1]) == list(full[:-1])    # границы дня t — по дням до t−1: прошлые бары не меняются
    assert S2._st_bands(bd.h, bd.l, bd.c, S2.atr_of(bd, 10), 10, 3.0)[0][10:].tolist() == list(S.supertrend_dir(bd.h, bd.l, bd.c, 10, 3)[10:].astype(float))


# ───────────── отбор бумаг ─────────────
def first_session_after(days, i0):
    k = SEL.month_key(days.values.astype("datetime64[D]"))
    return next(i for i in range(max(i0, 1), len(days)) if k[i] != k[i - 1])


def check_top(mutant=False):
    n = 420
    t = np.arange(n)
    base = {"AFLT": 100 * 1.002 ** t, "ALRS": np.full(n, 100.0), "SBER": 100 * 0.999 ** t}
    f = first_session_after(pd.bdate_range("2018-01-01", periods=n), 250)
    base["ALRS"][f:] = 300.0                                          # на первой сессии месяца бумага «взлетает»: до предыдущей сессии она стоит на месте
    mk, days = market_from_closes(base)
    key = SEL.month_key(days.values.astype("datetime64[D]"))[f]
    ia, ib, ic = (D.TICKERS.index(x) for x in ("AFLT", "ALRS", "SBER"))
    s1, s2 = SEL.top_select(mk, 1)[key], SEL.top_select(mk, 2)[key]
    assert list(np.flatnonzero(s1)) == [ia] and sorted(np.flatnonzero(s2)) == sorted([ia, ib])


def test_top_n_known_answer_and_current_session_mutation(monkeypatch):
    check_top()
    monkeypatch.setattr(SEL, "_i_before", lambda days, day: int(np.searchsorted(days, day, side="right")) - 1)       # мутация: доходность включает текущую сессию
    assert caught(check_top)


def check_prof():
    n = 400
    days = pd.bdate_range("2018-01-01", periods=n)
    f = first_session_after(days, 250)
    d64 = days.values.astype("datetime64[D]")
    up, dn = np.full(n, 0.001), np.full(n, -0.001)
    dn[f] += 0.5
    dn[f + 4] += 0.5                                                  # прибыль «плохой» бумаги — в текущем месяце (первая сессия и пятая)
    mk, _ = market_from_closes({"AFLT": np.linspace(100, 200, n), "ALRS": np.linspace(100, 90, n)})
    sel = SEL.prof_select(mk, {"AFLT": (d64, up), "ALRS": (d64, dn)}, 60)[SEL.month_key(d64)[f]]
    assert bool(sel[D.TICKERS.index("AFLT")]) and not bool(sel[D.TICKERS.index("ALRS")])
    assert not sel[[j for j in range(17) if D.TICKERS[j] not in ("AFLT", "ALRS")]].any()          # без ряда — вне рынка


def test_profitable_window_known_answer_and_current_month_mutations(monkeypatch):
    check_prof()
    monkeypatch.setattr(SEL, "_i_before", lambda days, day: int(np.searchsorted(days, day, side="right")) - 1)       # мутация 1: включает текущую сессию
    assert caught(check_prof)
    monkeypatch.undo()
    monkeypatch.setattr(SEL, "_i_before", lambda days, day: int(np.searchsorted(days, np.datetime64(day, "M") + 1, side="left")) - 1)   # мутация 2: до конца текущего месяца
    assert caught(check_prof)


# ───────────── веса 1/N ─────────────
def wide_for(top, wts):
    mk, _ = rw_market()
    pt = G2.P2(name="x", strat="S3", fam="E", base="", tf="D", a=3, b=1, opts=G2.opts(top=top, wts=wts))
    return R2.wides2(mk, pt)[0]


def check_weights():
    w = wide_for(2, "N")
    assert np.abs(w.P).max() == pytest.approx(8.5)                    # вес отобранной бумаги 1/2 = (1/17) × 8,5
    assert (np.abs(w.P).sum(axis=1) / 17).max() == pytest.approx(1.0)   # сумма весов ≤ 1 (плечо не используется); бывает ровно 1 — обе отобранные в рынке
    assert np.abs(wide_for(2, "17").P).max() == 1.0


def test_weights_one_over_n_known_answer_and_sum_over_one_mutation(monkeypatch):
    check_weights()
    monkeypatch.setattr(R2, "weight_k", lambda top, wts: 17.0 if wts == "1/N" else 1.0)           # мутация: каждой отобранной вес 1 (сумма весов 2 при N = 2)
    assert caught(check_weights)


# ───────────── составная точка G ─────────────
def g_market():
    c1 = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.001, 0.01, 1000)))
    c2 = 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(-0.0003, 0.012, 1000)))
    return market_from_closes({"AFLT": c1, "ALRS": c2}, "2019-01-01")


def test_composite_g_equals_each_ticker_own_point():
    mk, _ = g_market()
    names = {"AFLT": "S3-D-N20-MN-L-f0", "ALRS": "S3-H1-N100-MN2-L-f0"}
    wc, wn = SEL.wides_g(mk, "S3", names)
    pts = G.by_name()
    for t, n in names.items():
        b = mk.bars[pts[n].tf][t]
        ref = M.bar_series(b, S.signal(b, pts[n]))
        j = D.TICKERS.index(t)
        ci = np.searchsorted(wc.dates, b.days)
        assert np.allclose(wc.P[ci, j], ref["pos"]) and np.allclose(wc.G[ci, j], ref["g_close"]) and np.allclose(wn.G[ci, j], ref["g_next"])
    assert not wc.P[:, [j for j in range(17) if D.TICKERS[j] not in names]].any()


def check_g_cut():
    mk, days = g_market()
    full = SEL.select_g(mk, "S3", lambda w: np.ones(len(w.dates), bool))
    cut = pd.Timestamp("2021-12-30")
    n_cut = int((days <= cut).sum())
    cl = {t: b.c[:n_cut] for t, b in mk.bars["D"].items()}
    ref = SEL.select_g(market_from_closes(cl, "2019-01-01")[0], "S3", lambda w: np.ones(len(w.dates), bool))
    assert full == ref                                                # выбор не зависит от баров позже 30.12.2021


def test_g_choice_ignores_bars_after_development_end_and_mutation(monkeypatch):
    mk, days = g_market()
    assert days[-1] > pd.Timestamp("2021-12-30")                       # подложены бары 2022 года
    check_g_cut()
    monkeypatch.setattr(SEL, "DEV_END", pd.Timestamp("2030-01-01"))     # мутация: охраны даты нет
    assert caught(check_g_cut)


# ───────────── 10-минутные бары, SMA, сетка, реестр ─────────────
def test_m10_reader_keeps_main_session_cuts_at_read_and_matches_hourly(tmp_path, monkeypatch):
    ts = ["2021-12-30 09:50", "2021-12-30 10:00", "2021-12-30 10:10", "2021-12-30 10:50", "2021-12-30 11:00", "2021-12-30 18:40", "2021-12-30 19:00", "2022-01-10 10:00"]
    pd.DataFrame({"timestamp": pd.to_datetime(ts), "open": 1.0, "high": 2.0, "low": 0.5, "close": [1, 2, 3, 4, 5, 6, 7, 8.0], "volume": 1}).to_parquet(tmp_path / "AFLT.parquet", index=False)
    m = D.read_m10("razrabotka", ["AFLT"], tmp_path)
    assert list(m["datetime"].dt.strftime("%H:%M")) == ["10:00", "10:10", "10:50", "11:00", "18:40"] and m["datetime"].max() < pd.Timestamp("2021-12-31")
    h = pd.DataFrame({"ticker": "AFLT", "datetime": pd.to_datetime(["2021-12-30 10:00", "2021-12-30 11:00", "2021-12-30 12:00"]), "close": [4.0, 5.5, 9.0]})
    c = D.m10_consistency(m, h)
    assert c["hourly_bars"] == 3 and c["hourly_without_m10"] == 1 and c["share_close_same_of_covered"] == 0.5     # 10:00 → 4 совпало, 11:00 → 5 ≠ 5,5, 12:00 нет 10-минутных
    monkeypatch.setattr(D, "_cut_filter", lambda col, last, is_str=False: None)
    with pytest.raises(RuntimeError):
        D.read_m10("razrabotka", ["AFLT"], tmp_path)                    # без фильтра при чтении охранник не отдаёт бар 2022 года


def test_filter_with_other_sma_length_known_answer():
    mk, days = market_from_closes({"AFLT": [10, 11, 12, 13, 12, 9, 8, 14]})
    f3 = D.flag_sma(mk, "D", "AFLT", "own", 3)
    assert list(f3) == [0, 0, 1, 1, -1, -1, -1, 1]                    # закрытие против SMA 3 (включая день): 12 > 11, 13 > 12, 12 < 12,33, 9 < 11,33, 8 < 9,67, 14 > 10,33
    h = D.flag_sma(mk, "H1", "AFLT", "own", 3)
    assert list(h[::9]) == [0, 0, 0, 1, 1, -1, -1, -1]                # внутридневной бар — флаг последнего завершённого дня


def test_grid2_counts_names_and_neighbour_rule():
    g = G2.krug2()
    names = {p.name for p in g}
    assert len(g) == len(names) == 141 and not (names & {p.name for p in G.krug1()})
    fam = {f: sum(p.fam == f for p in g) for f in "ABCDEFGH"}
    assert fam == {"A": 38, "B": 34, "C": 12, "D": 12, "E": 32, "F": 10, "G": 2, "H": 1}
    assert all(p.base in G.by_name() for p in g if p.base)             # базы — точки круга 1
    assert G2.neighbours_names("S3-H1-N100-MN-L-f0+stop8") == ["S3-H1-N100-MN-L-f0+stop5", "S3-H1-N100-MN-L-f0"]    # база — сосед крайнего значения
    assert G2.neighbours_names("S3-H1-N25-MN-L-f0") == ["S3-H1-N50-MN-L-f0"] and G2.neighbours_names("S3-G-L") == []
    assert sorted(G2.neighbours_names("S4-D-p5-m3-L-own")) == sorted(["S4-D-p7-m3-L-own", "S4-D-p5-m2-L-own", "S4-D-p5-m4-L-own"])
    assert all(len(set(G2.neighbours_names(n))) == len(G2.neighbours_names(n)) for n in names)


def test_reestr_extension_keeps_circle1_values_and_refuses_duplicates(tmp_path):
    old = pd.DataFrame([{c: 1.5 for c in R.COLS} | {"name": "a"}, {c: 2.5 for c in R.COLS} | {"name": "b"}])
    old.to_csv(tmp_path / "r.csv", index=False, float_format="%.10g")
    new = pd.DataFrame([{c: 3.5 for c in R2.COLS2} | {"name": "c", "krug": 2, "fam": "A", "base": "", "wts": "1/17"}])
    R2.append_reestr2(new, tmp_path / "r.csv")
    out = pd.read_csv(tmp_path / "r.csv")
    assert list(out["name"]) == ["a", "b", "c"] and list(out["krug"]) == [1, 1, 2] and (out.loc[:1, R.COLS].drop(columns="name") == old.drop(columns="name")).all().all()
    with pytest.raises(SystemExit):
        R2.append_reestr2(new, tmp_path / "r.csv")
    assert [len(x) for x in R2.split_reestr(out)] == [2, 1]


# ───────────── ворота: любая точка кругов 1–2, веса 1/N и G ─────────────
def gate_market2(mode, m10=False):
    d, h, idx = synth_frames(n_days=1400, tickers=("AFLT", "ALRS", "SBER"), start="2020-06-01", ends_flat=100)
    return D.build_market(d, h, idx, mode, pd.Timestamp("2026-02-03"))


def test_gate_opens_circle2_pair_with_weights_and_composite(tmp_path):
    p3, p4 = "S3-G-L", "S4-D-p10-m4-L-own+top4wN"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3},{p4},P-1\n", encoding="utf-8")
    gf = tmp_path / "g_vybor.json"
    gf.write_text(json.dumps({"выбор": {"S3": {t: "S3-D-N20-MN-L-f0" for t in ("AFLT", "ALRS", "SBER")}, "S4": {}}}), encoding="utf-8")
    kw = {"propusk": tmp_path / "propuska.csv", "vorota": tmp_path / "vorota.csv", "outroot": tmp_path / "vorota", "loader": gate_market2, "gfile": gf,
          "kr": pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))}
    row = V.open_pair(p3, p4, **kw)
    assert row["num"] == 1 and (tmp_path / "vorota" / "1" / f"{p4}.parquet").exists() and (tmp_path / "vorota" / "1" / f"{p3}.parquet").exists()
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p4}.parquet")
    assert q["date"].min() >= pd.Timestamp("2022-01-03") and q["pos"].abs().max() <= 17 / 4 + 1e-9          # веса 1/4: позиция бумаги ≤ 17/4
    with pytest.raises(SystemExit):
        V.open_pair(p4, p3, **kw)                                                                          # S3 и S4 перепутаны
    gf.unlink()
    (tmp_path / "vorota.csv").unlink()
    with pytest.raises(SystemExit):
        V.open_pair(p3, p4, **kw)                                                                          # нет файла выбора G — отказ, ничего не выбирается на воротах


def test_state_ticker_s4_time_exit_uses_session_days():
    mk, _ = market_from_closes({"AFLT": 100 + np.arange(200.0)})
    pt = G2.P2(name="x", strat="S4", fam="B", base="", tf="H1", a=10, b=3, opts=G2.opts(time=5))
    s = R2.state_ticker(mk, pt, "AFLT")
    b = mk.bars["H1"]["AFLT"]
    on = np.flatnonzero(s > 0)
    assert len(on) and (b.didx[on[1:]] - b.didx[on[0]]).max() <= 5            # время в сессиях: дальше 5 дней от входа не держим
