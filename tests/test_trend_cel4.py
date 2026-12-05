"""Т-004, Л22: круг 4 — известные ответы на синтетике для M (окно Lm, число бумаг N), N (двойной моментум), O (ранг по результату стратегии), P (сильнейшие + прибыльные), Q (недельный
пересмотр), просадки портфеля, весов 1/N; сетка (102), реестр (столбец dd_port, дозапись), ворота для точек круга 4, названные варианты.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): ранг моментума включает текущую сессию; недельный пересмотр использует данные текущей недели;
в N не прошедшая бумага заменяется следующей; O ранжирует по доходности, включающей текущий месяц; сумма весов > 1; недели считаются от четверга; просадка портфеля — без знака / без деления
на 17 / единичной позиции. Тест в сеть и к данным ≥ 2022 не ходит."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc4 as DOC4  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run3 as R3  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, rw_market  # noqa: E402
from test_trend_cel3 import gate_kw, mk3_from  # noqa: E402

TK = {t: D.TICKERS.index(t) for t in ("AFLT", "ALRS", "SBER")}
SPEC = G4.BASES[0]


def pt4(sel="M", n=1, lm=126, per="M"):
    return G4._pt(SPEC, sel, n, "x", "", lm, per)


def first_of_period(days, per, i0):
    k = SEL4.period_key(days.values.astype("datetime64[D]"), per)
    return next(i for i in range(max(i0, 1), len(days)) if k[i] != k[i - 1])


def market(closes, n=None, rate_value=0.0, start="2018-01-01"):
    n = n or len(next(iter(closes.values())))
    return mk3_from(closes, [100.0] * n, rate_value=rate_value, start=start)


def key_at(days, i, per):
    return SEL4.period_key(days.values.astype("datetime64[D]"), per)[i]


def names(sel):
    return sorted(D.TICKERS[j] for j in np.flatnonzero(sel))


def inclusive(days, day):
    return int(np.searchsorted(days, day, side="right")) - 1                    # мутант: включает сам день отбора


# ───────────── M: окно моментума и число бумаг ─────────────
def m_closes():
    n = 460
    t = np.arange(n)
    days = pd.bdate_range("2018-01-01", periods=n)
    f = first_of_period(days, "M", 400)
    g0 = f - 30
    aflt = np.where(t < g0, 100 * 0.998 ** t, 100 * 0.998 ** g0 * 1.01 ** (t - g0))                # падает, за 30 сессий до отбора — рост 1 % в день
    aflt[f:] = aflt[f - 1] * 0.5                                                                    # на первой сессии месяца бумага обваливается: до предыдущей сессии она лидер короткого окна
    return {"AFLT": aflt, "ALRS": 100 * 1.001 ** t, "SBER": np.full(n, 100.0)}, days, f


def check_m(mutant=False):
    closes, days, f = m_closes()
    mk, _ = market(closes)
    key = key_at(days, f, "M")
    s63 = SEL4.select4(mk, pt4("M", 1, 63))[key]
    s252 = SEL4.select4(mk, pt4("M", 1, 252))[key]
    s2 = SEL4.select4(mk, pt4("M", 2, 63))[key]
    assert names(s63) == ["AFLT"]                                                                   # короткое окно: лидер — AFLT (рост перед отбором), обвал на самой первой сессии отбор не видит
    assert names(s252) == ["ALRS"]                                                                  # длинное окно: AFLT за год в минусе — лидер ALRS
    assert names(s2) == ["AFLT", "ALRS"] and not s2[[j for j in range(M.NT) if j not in (TK["AFLT"], TK["ALRS"])]].any()   # N = 2; бумаги без ряда не берутся


def test_m_window_and_n_known_answer_and_current_session_mutation(monkeypatch):
    check_m()
    monkeypatch.setattr(SEL4, "before", inclusive)                                                  # мутация: ранг включает текущую сессию
    assert caught(check_m)


def test_m_126_equals_circle3_top_point_and_history_gate():
    mk, _ = rw_market(n_days=900)
    old = G3.P3(name="o", strat="S3", fam="L", base="", tf="H1", a=20, b=1, opts=G2.opts(top=2, wts="N"))
    new = G4._pt(("S3", "H1", 20, 1, "f0"), "M", 2, "n", "", 126)
    a, b = R3.wides3(mk, old)[0], R4.wides4(mk, new)[0]
    assert np.array_equal(a.P, b.P) and np.array_equal(a.G, b.G) and np.array_equal(a.C, b.C) and a.scale == b.scale == 8.5       # (126; N) круга 4 = точка круга 3
    mk2, days = market({"AFLT": 100 * 1.002 ** np.arange(300)}, 300)
    first = SEL4.select4(mk2, pt4("M", 1, 252))                                                     # Lm = 252: до 253 закрытий бумага не участвует
    assert not any(first[k].any() for k in list(first)[:7]) and any(v.any() for v in first.values())


# ───────────── N: двойной моментум ─────────────
def n_closes():
    n = 460
    t = np.arange(n)
    days = pd.bdate_range("2018-01-01", periods=n)
    f = first_of_period(days, "M", 400)
    ramp = lambda start, r: np.where(t < start, 100.0, 100.0 * np.exp(r * (t - start)))             # noqa: E731
    aflt = 100 * np.exp(0.004 * t)                                                                  # сильнее всех и за 126, и за 252 сессии
    alrs = ramp(f - 126, 0.0015)                                                                    # за 126 вторая (+ ≈ 20 %), за 252 — те же + 20 %: ниже ставки 30 %
    sber = np.where(t < f - 126, 100 * np.exp(0.003 * np.minimum(t, f - 126)), 100 * np.exp(0.003 * (f - 126)))   # растёт до окна 126, потом стоит: за 126 — третья, за 252 > ставки
    return {"AFLT": aflt, "ALRS": alrs, "SBER": sber}, days, f


def check_n(mutant=False):
    closes, days, f = n_closes()
    mk, _ = market(closes, rate_value=0.30)
    key = key_at(days, f, "M")
    i = f - 1
    acc = (1 + 0.30 / 365) ** (days[i] - days[i - 252]).days - 1                                    # независимая запись накопленной ставки за 252 сессии (календарные дни)
    ret = {t: closes[t][i] / closes[t][i - 252] - 1 for t in closes}
    assert ret["AFLT"] > acc and ret["SBER"] > acc > ret["ALRS"]                                    # условие задачи: ALRS не проходит абсолютный фильтр, SBER проходит
    sel = SEL4.select4(mk, pt4("N", 2))[key]
    assert names(sel) == ["AFLT"]                                                                   # ALRS (вторая по моментуму) отсеяна и НЕ заменена третьей: доля 1/2 — в деньгах
    assert sel.sum() / 2 == 0.5                                                                     # сумма весов 1/2 < 1
    assert names(SEL4.select4(mk, pt4("M", 2))[key]) == ["AFLT", "ALRS"]                            # без абсолютного фильтра взяты обе


def test_double_momentum_known_answer_and_replacement_mutation(monkeypatch):
    check_n()
    monkeypatch.setattr(SEL4, "combine_abs", lambda score, ok, n: SEL4.top_mask(np.where(ok, score, -np.inf), n))   # мутация: непрошедшая заменяется следующей по рангу
    assert caught(check_n)


def test_double_momentum_no_history_means_cash():
    mk, days = market({"AFLT": 100 * 1.003 ** np.arange(200)}, 200)                                 # меньше 252 сессий истории — абсолютный фильтр не пройден
    assert not any(v.any() for v in SEL4.select4(mk, pt4("N", 1)).values())


# ───────────── O, P: результат самой стратегии ─────────────
def nets_case():
    n = 400
    days = pd.bdate_range("2018-01-01", periods=n)
    f = first_of_period(days, "M", 300)
    d64 = days.values.astype("datetime64[D]")
    z = lambda: np.zeros(n)  # noqa: E731
    a, b, c = z(), z(), z()
    a[f - 100:f - 90] = 0.01                                                                        # 0,10
    b[f - 100:f - 90] = 0.02                                                                        # 0,20
    c[f - 100:f - 90] = 0.005                                                                       # 0,05
    c[f] = 2.0                                                                                      # прибыль третьей бумаги на самой первой сессии месяца: отбор её видеть не должен
    return {"AFLT": (d64, a), "ALRS": (d64, b), "SBER": (d64, c)}, days, f


def nets_prof():
    nets, days, f = nets_case()
    d64 = nets["AFLT"][0]
    b = np.zeros(400)
    b[f - 100:f - 90] = -0.005                                                                      # ALRS на окне 252 в минусе (−0,05), на первой сессии месяца +1,0
    b[f] = 1.0
    return {"AFLT": nets["AFLT"], "ALRS": (d64, b), "SBER": nets["SBER"]}, days, f


def check_o(mutant=False):
    nets, days, f = nets_case()
    mk, _ = market({t: np.full(400, 100.0) for t in nets})
    key = key_at(days, f, "M")
    assert names(SEL4.select4(mk, pt4("O", 2), nets)[key]) == ["AFLT", "ALRS"]                      # ранг по сумме за 252 сессии ДО прошлой: 0,20 / 0,10 / 0,05
    assert names(SEL4.select4(mk, pt4("O", 1), nets)[key]) == ["ALRS"]


def test_o_known_answer_and_current_month_mutation(monkeypatch):
    check_o()
    monkeypatch.setattr(SEL4, "before", inclusive)                                                  # мутация: ранг включает текущую сессию (первую сессию месяца)
    assert caught(check_o)
    monkeypatch.undo()
    monkeypatch.setattr(SEL4, "before", lambda days, day: int(np.searchsorted(days, np.datetime64(day, "M") + 1, side="left")) - 1)   # мутация: до конца текущего месяца
    assert caught(check_o)


def test_o_ties_by_ticker_order_and_missing_history():
    n = 300
    days = pd.bdate_range("2018-01-01", periods=n)
    d64 = days.values.astype("datetime64[D]")
    zero = (d64, np.zeros(n))
    f = first_of_period(days, "M", 200)
    mk, _ = market({t: np.full(n, 100.0) for t in ("AFLT", "ALRS", "SBER")})
    sel = SEL4.select4(mk, pt4("O", 2), {"SBER": zero, "ALRS": zero, "AFLT": zero})[key_at(days, f, "M")]
    assert names(sel) == sorted(sorted(["AFLT", "ALRS", "SBER"], key=D.TICKERS.index)[:2])          # равенство (нули) — по порядку списка бумаг, а не словаря
    assert not SEL4.select4(mk, pt4("O", 2), {})[key_at(days, f, "M")].any()                         # нет рядов — никого


def check_p(mutant=False):
    nets, days, f = nets_prof()
    closes = {"AFLT": 100 * 1.003 ** np.arange(400), "ALRS": 100 * 1.002 ** np.arange(400), "SBER": 100 * 1.001 ** np.arange(400)}
    mk, _ = market(closes)
    key = key_at(days, f, "M")
    assert names(SEL4.select4(mk, pt4("M", 2))[key]) == ["AFLT", "ALRS"]                            # по моментуму две сильнейшие — AFLT и ALRS
    assert names(SEL4.select4(mk, pt4("P", 2), nets)[key]) == ["AFLT"]                              # ALRS на окне 252 в минусе (прибыль первой сессии месяца не видна) — вне; SBER (третья) не заменяет
    assert names(SEL4.prof_pass(nets, np.datetime64(days[f], "D"))) == ["AFLT", "SBER"]


def test_p_known_answer_and_current_session_mutation(monkeypatch):
    check_p()
    monkeypatch.setattr(SEL4, "before", inclusive)                                                  # мутация: окно захватывает текущую сессию
    assert caught(check_p)


# ───────────── Q: недельный пересмотр ─────────────
def q_case():
    n = 420
    t = np.arange(n)
    days = pd.bdate_range("2018-01-01", periods=n)
    fm = first_of_period(days, "M", 300)
    g = fm + 2
    aflt = np.where(t <= g, 100 * 1.01 ** t, 100 * 1.01 ** g)                                       # растёт до g, дальше стоит
    alrs = np.where(t <= g, 100.0, 100 * 1.02 ** (t - g))                                           # стоит до g, дальше растёт быстрее
    wk = first_of_period(days, "W", g + 9)
    sber = np.full(n, 100.0)
    sber[wk + 2:] = 300.0                                                                            # внутри недели пересмотра (среда) бумага взлетает: отбор недели её видеть не должен
    return {"AFLT": aflt, "ALRS": alrs, "SBER": sber}, days, fm, wk


def check_q(mutant=False):
    closes, days, fm, wk = q_case()
    mk, _ = market(closes)
    assert key_at(days, fm, "M") == key_at(days, wk, "M")                                           # неделя пересмотра — внутри того же месяца
    q = SEL4.select4(mk, pt4("Q", 1, 20, "W"))
    mo = SEL4.select4(mk, pt4("M", 1, 20, "M"))
    assert names(q[key_at(days, wk, "W")]) == ["ALRS"]                                              # недельный пересмотр: к этой неделе лидер — ALRS
    assert names(mo[key_at(days, wk, "M")]) == ["AFLT"]                                             # месячный отбор в начале месяца ещё держит AFLT
    assert len(q) > 3 * len(mo)                                                                     # недель примерно в 4 раза больше месяцев


def test_q_weekly_known_answer_and_current_week_mutation(monkeypatch):
    check_q()
    monkeypatch.setattr(SEL4, "before", lambda days, day: int(np.searchsorted(days, day + np.timedelta64(6, "D"), side="right")) - 1)   # мутация: данные до конца текущей недели
    assert caught(check_q)


def check_week_key():
    d = np.array(["2020-01-05", "2020-01-06", "2020-01-10", "2020-01-12", "2020-01-13"], "datetime64[D]")   # вс | пн … пт, вс | пн
    k = SEL4.period_key(d, "W")
    assert k[0] != k[1] and k[1] == k[2] == k[3] and k[3] != k[4]                                   # неделя — с понедельника (ISO), а не с четверга


def test_week_key_is_monday_based_and_mutation(monkeypatch):
    check_week_key()
    monkeypatch.setattr(SEL4, "period_key", lambda days, per: np.asarray(days).astype("datetime64[W]").astype(np.int64))   # мутация: недели numpy — от четверга
    assert caught(check_week_key)


# ───────────── веса 1/N ─────────────
def wide_for(top, mode=None):
    mk, _ = rw_market()
    return R4.wides4(mk, G4._pt(("S3", "D", 3, 1, "f0"), "M", top, "x", "", 126))[0]


def check_weights():
    w = wide_for(2)
    assert np.abs(w.P).max() == pytest.approx(8.5) and w.scale == 8.5                               # вес 1/2 = (1/17) × 8,5
    assert (np.abs(w.P).sum(axis=1) / 17).max() <= 1.0 + 1e-12                                      # сумма весов ≤ 1, плечо не используется
    assert (np.abs(w.P).sum(axis=1) / 17).max() == pytest.approx(1.0)                               # бывает ровно 1: обе отобранные в рынке


def test_weights_sum_not_over_one_and_mutation(monkeypatch):
    check_weights()
    monkeypatch.setattr(R2, "weight_k", lambda top, wts: 17.0 / (top - 1))                          # мутация: вес отобранной 1/(N−1) — сумма весов 2
    assert caught(check_weights)


# ───────────── просадка портфеля ─────────────
def wide_k(k, g, n=40):
    P = np.zeros((n, M.NT)); Gm = np.zeros((n, M.NT)); Mk = np.zeros((n, M.NT), bool)
    P[:, 0], Gm[:, 0], Mk[:, 0] = k, k * g, True
    z = np.zeros((n, M.NT))
    return M.Wide(dates=np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + n), P=P, G=Gm, C=z, Ct=z, E=z, M=Mk, scale=k)


G_DD = np.r_[np.full(30, 0.01), np.full(5, -0.02), np.zeros(5)]                                     # единичная позиция: пик 30 %, затем −10 %


def check_dd_port(fn):
    k = 17 / 4
    w = wide_k(k, G_DD)
    rows = np.ones(40, bool)
    assert fn(w, rows) == -2.5                                                                      # портфель: k/17 × 10 % = 2,5 % (просадка бумаги единичной позиции — 10 %)
    assert fn(wide_k(k, np.zeros(40)), rows) == 0.0 and not np.signbit(fn(wide_k(k, np.zeros(40)), rows))   # нулевой ряд — 0 без знака
    assert fn(wide_k(k, np.full(40, 0.01)), rows) == 0.0                                            # только рост — просадки нет
    assert fn(w, np.zeros(40, bool)) == 0.0                                                         # пустое окно


def test_dd_port_known_answer_and_mutations():
    check_dd_port(M.dd_port)
    def no_sign(w, rows): return -M.dd_port(w, rows)
    def sum_not_mean(w, rows):
        x = np.cumsum((w.G[rows] - w.C[rows]).sum(axis=1))
        return -round(float(np.max(np.maximum.accumulate(x) - x)) * 100, 2) if len(x) else 0.0
    def unit_position(w, rows): return M.dd_port(M.Wide(**{**w.__dict__, "G": w.G / w.scale, "C": w.C / w.scale}), rows) * 17    # просадка единичной позиции вместо портфеля
    for mutant in (no_sign, sum_not_mean, unit_position):
        assert caught(check_dd_port, mutant), mutant.__name__


def test_dd_port_gate_and_indicators_unchanged():
    w = wide_k(4.25, G_DD)
    r = M.indicators(w, np.ones(40, bool), pd.Series(0.0, index=pd.date_range("2019-01-01", "2021-01-01")), D.TICKERS)
    assert r["dd"] == -10.0                                                                         # правило карточки (единичная позиция) не тронуто
    assert R4.is_nw(pt4("M", 2)) and not R4.is_nw(G3.P3(name="x", strat="S3", fam="J", base="", tf="H1", a=50, b=1))


# ───────────── сетка, реестр, K ─────────────
def test_grid_has_102_points_with_card_counts_and_neighbours():
    pts = G4.krug4()
    fam = {f: sum(p.fam == f for p in pts) for f in "MNOPQ"}
    assert len(pts) == 102 and fam == {"M": 52, "N": 15, "O": 15, "P": 10, "Q": 10}
    assert sum(p.strat == "S3" and p.fam == "M" for p in pts) == 20 and sum(p.strat == "S4" and p.fam == "M" for p in pts) == 32
    assert len({p.name for p in pts}) == 102 and not {p.name for p in pts} & set(G3.all_by_name3())
    assert all(p.wts == "1/N" and not p.shorts and p.o("top") in (2, 3, 4, 6) and p.sel == p.fam and p.per == ("W" if p.fam == "Q" else "M") for p in pts)
    assert {p.lm for p in pts if p.fam == "M"} == {63, 126, 252} and {p.lm for p in pts if p.fam != "M"} == {126}
    nb = lambda n: sorted(G4.neighbours_names(n))  # noqa: E731
    assert nb("S3-H1-N50-MN-L-f0+lm126top3wNu") == sorted(["S3-H1-N50-MN-L-f0+lm63top3wNu", "S3-H1-N50-MN-L-f0+lm252top3wNu", "S3-H1-N50-MN-L-f0+lm126top2wNu",
                                                           "S3-H1-N50-MN-L-f0+top4wNu"])                  # шаг по Lm и по N; точка круга 3 (126; 4) — сосед
    assert nb("S4-H4-p40-m3-L-f0+lm63top4wNu") == sorted(["S4-H4-p40-m3-L-f0+top4wNu", "S4-H4-p40-m3-L-f0+lm63top3wNu", "S4-H4-p40-m3-L-f0+lm63top6wNu"])
    assert nb("S4-Dh-p10-m4-L-own+dm4wNu") == ["S4-Dh-p10-m4-L-own+dm3wNu", "S4-Dh-p10-m4-L-own+dm6wNu"]
    assert nb("S3-H1-N50-MN-L-f0+wk4wNu") == ["S3-H1-N50-MN-L-f0+wk6wNu"] and nb("S3-H1-N50-MN-L-f0+sr6wNu") == ["S3-H1-N50-MN-L-f0+sr4wNu"] and not nb("S3-H1-N50-MN-L-f0+top9wNu")
    assert {p.base for p in pts if p.fam == "O"} <= {p.name for p in pts} | set(G3.all_by_name3())
    assert all(p.base in {x.name for x in pts} | set(G3.all_by_name3()) | set(G2.all_by_name()) for p in pts)     # база каждой точки — существующая точка


def test_k_uses_circle3_nodes_and_admission():
    df4 = pd.DataFrame([{"name": "S3-H1-N50-MN-L-f0+lm126top3wNu", "mera": 0.5, "sharpe": 1.0, "sharpe_h1": 0.2, "sharpe_h2": 0.3, "sharpe_next": 0.9},
                        {"name": "S3-H1-N50-MN-L-f0+lm126top2wNu", "mera": 0.3, "sharpe": 1.0, "sharpe_h1": 0.2, "sharpe_h2": -0.3, "sharpe_next": 0.9}])
    prev = pd.DataFrame({"name": ["S3-H1-N50-MN-L-f0+top4wNu", "S3-H1-N50-MN-L-f0+lm63top3wNu", "S3-H1-N50-MN-L-f0+lm252top3wNu", "S3-H1-N50-MN-L-f0+lm63top2wNu",
                                  "S3-H1-N50-MN-L-f0+lm252top2wNu"], "mera": [0.1, 0.2, 0.3, 0.4, 0.6]})
    k = R4.add_k4(df4, prev)
    assert k.loc[0, "K"] == pytest.approx((0.5 + 0.1 + 0.2 + 0.3 + 0.3) / 5)                           # соседи: Lm 63 и 252, N = 2 (в таблице) и N = 4 (точка круга 3 — из реестра)
    assert k.loc[1, "K"] == pytest.approx((0.3 + 0.4 + 0.6 + 0.5) / 4) and list(k["admitted"]) == [True, False]   # второй половины нет — не допущена


def test_ddport_column_keeps_old_text_and_is_append_only(tmp_path):
    p = tmp_path / "r.csv"
    old = pd.DataFrame([{c: 0.5 for c in R2.COLS2} | {"name": n, "num": i, "tf": "H1", "sides": "L", "filt": "f0", "params": prm, "krug": 3, "fam": "K", "base": "", "wts": w}
                        for i, (n, prm, w) in enumerate((("a1", "x, y", "1/17"), ("b2", "N=2", "1/N")), start=1)])
    old[R2.COLS2].to_csv(p, index=False, float_format="%.10g")                                       # поле с запятой в кавычках, как в настоящем реестре
    before = p.read_text(encoding="utf-8").split("\n")
    R4.add_ddport_column(p, {"b2": -3.5})
    after = p.read_text(encoding="utf-8").split("\n")
    assert after[0] == before[0] + ",dd_port" and after[1] == before[1] + "," and after[2] == before[2] + ",-3.5"     # прежние столбцы — тот же текст; пусто там, где нет значения
    with pytest.raises(SystemExit):
        R4.add_ddport_column(p, {})                                                                  # повтор — отказ
    n4 = pd.DataFrame([{c: 1.0 for c in R4.COLS4} | {"name": "n4", "num": 3, "tf": "H1", "sides": "L", "filt": "f0", "krug": 4, "fam": "M", "base": "a1", "wts": "1/N", "dd_port": -1.5}])
    R4.append_reestr4(n4, p)
    assert p.read_text(encoding="utf-8").startswith("\n".join(after)) and len(pd.read_csv(p)) == 3
    with pytest.raises(SystemExit):
        R4.append_reestr4(n4, p)                                                                     # повтор имени — отказ
    with pytest.raises(SystemExit):
        R4.append_reestr4(n4.assign(name="n5", num=9), p)                                            # номера не подряд — отказ


# ───────────── названные варианты ─────────────
def mkdf(rows):
    base = {"sharpe": 1.0, "sharpe_h1": 0.5, "sharpe_h2": 0.5, "sharpe_next": 0.9, "admitted": True, "krug": 4, "K": 0.5, "mera": 0.5}
    return pd.DataFrame([{**base, **r} for r in rows]).assign(num=lambda d: range(1, len(d) + 1))


def test_named4_main_contrasts_and_frozen_opened(tmp_path):
    s3 = {"M": "S3-H1-N50-MN-L-f0+lm63top3wNu", "N": "S3-H1-N50-MN-L-f0+dm3wNu", "N6": "S3-H1-N50-MN-L-f0+dm6wNu"}
    s4 = {"M": "S4-H4-p40-m3-L-f0+lm63top3wNu", "N": "S4-H4-p40-m3-L-f0+dm3wNu", "N6": "S4-H4-p40-m3-L-f0+dm6wNu"}
    df = mkdf([{"name": s3["M"], "strat": "S3", "fam": "M", "K": 0.30}, {"name": s3["N"], "strat": "S3", "fam": "N", "K": 0.40}, {"name": s3["N6"], "strat": "S3", "fam": "N", "K": 0.35},
               {"name": s4["M"], "strat": "S4", "fam": "M", "K": 0.30}, {"name": s4["N"], "strat": "S4", "fam": "N", "K": 0.45}, {"name": s4["N6"], "strat": "S4", "fam": "N", "K": 0.50}])
    nm = DOC4.named4(df)
    assert nm[DOC4.ROLE_MAIN] == (s3["M"], s4["M"])                                                  # лучшие по K
    assert nm[DOC4.ROLE_A] == (s3["N6"], s4["N"])                                                    # лучшая по K пара семейства N: каждая лучшая своей стратегии
    assert DOC4.pair_same_rule(df) == (s3["M"], s4["M"]) and DOC4.ROLE_B not in nm                   # (б): одно правило (M, 63, 3) у обоих; совпало с главным — не называется
    assert DOC4.named4(df, [(s3["M"], s4["M"])])[DOC4.ROLE_MAIN] != (s3["M"], s4["M"])               # открывавшаяся пара пропускается — следующая по K
    assert DOC4.pair_same_rule(df.assign(admitted=df["name"] != s4["M"])) == (s3["N"], s4["N"])      # у S4 «M» не допущена: правило (N, dm3) — следующая по сумме K
    v = tmp_path / "v.csv"
    v.write_text("num,time,s3,s4\n" + "".join(f"{i},t,a{i},b{i}\n" for i in range(1, 6)), encoding="utf-8")
    assert V.opened_pairs(2, v) == [] and V.opened_pairs(3, v) == [("a1", "b1"), ("a2", "b2")] and len(V.opened_pairs(4, v)) == 4     # документы кругов не зависят от более поздних открытий


# ───────────── ворота: точки круга 4 ─────────────
def test_gate_opens_circle4_pair_writes_dd_port_aside_and_keeps_vorota_format(tmp_path):
    p3_, p4_ = "S3-H1-N50-MN-L-f0+lm63top2wNu", "S4-H4-p40-m3-L-f0+dm3wNu"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    rows = V.read_rows(tmp_path / "vorota.csv")
    assert list(rows[0]) == V.VCOLS and row["num"] == 1 and "S3_dd_port" in row                      # формат vorota.csv не менялся; dd_port — рядом
    dop = V.read_rows(tmp_path / V.DOP_NAME)
    assert len(dop) == 1 and float(dop[0]["S3_dd_port"]) <= 0.0 and float(dop[0]["S4_dd_port"]) <= 0.0 and dop[0]["s3"] == p3_
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p3_}.parquet")
    assert q["date"].min() >= pd.Timestamp("2022-01-03") and q["scale"].iloc[0] == 8.5
    with pytest.raises(SystemExit):
        V.open_pair(p3_, p4_, **gate_kw(tmp_path))                                                   # повторное открытие — отказ
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+lm63top9wNu", p4_, **gate_kw(tmp_path))                       # нет такой точки


def test_gate_pair_without_weights_one_over_n_writes_no_dop_file(tmp_path):
    p3_, p4_ = "S3-H1-N50-MN-J126", "S4-Dh-p10-m3-JI126"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    assert "S3_dd_port" not in row and not (tmp_path / V.DOP_NAME).exists()                         # поведение для точек кругов 1–3 с весами 1/17 не менялось
