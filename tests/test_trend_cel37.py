"""Т-009, Л70: круг 37 (G7A, G7B, G7C; только S4 на основе S4x) — известный ответ на синтетике для `eqK`, `wpa252` / `wpr252`, `xuK`, сетка, позиции, реестр (прежние 2399 строк равны коммиту e8497069c), кандидаты, `--check`,
`--vorota` (S3h и точки S3 кругов 15–37, двойник `exd`), сводка / итоги / `--check` на копии с синтетическим открытием. Мутации (`caught`): `eqK` с текущей сессией и по ряду самой точки; `wpa252` с текущей сессией и с долей
ниже 0,5; `xuK` в день выброса и с днём выброса в разбросе; точки как основа; условия кандидата не применяются."""
import hashlib
import statistics
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd37 as C37  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc27c as D27C  # noqa: E402
import cel_doc37 as DOC37  # noqa: E402
import cel_doc37c as DC37  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid33 as G33  # noqa: E402
import cel_grid34 as G34  # noqa: E402
import cel_grid35 as G35  # noqa: E402
import cel_grid36 as G36  # noqa: E402
import cel_grid37 as G37  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run37 as R37  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel25 as S25  # noqa: E402
from cel_sel25 import held_grid25  # noqa: E402
import cel_sel37 as S37  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3  # noqa: E402
from test_trend_cel3 import mk3_from  # noqa: E402
from test_trend_cel34 import market17  # noqa: E402

NT = 17
ALLP, twin = G37.all_by_name37(), G11.twin_name
S4W, S4X, S3H, S3F = G37.S4W, G37.S4X, G37.S3H, G25.S3F
G7A, G7B, G7C = (G37.family_nodes(f) for f in ("G7A", "G7B", "G7C"))
NODES = G7A + G7B + G7C
EQ20, EQ60, WPA, WPR, XU2, XU3 = NODES


def wp_market(n=500, seed=3):
    """Как `market17`, но бумага 0 — устойчивый рост при доле растущих дней 1/3 (два дня −0,4 %, затем +1,4 %): высокий ранг по моментуму при доле прибыльных сессий сигнала ниже 0,5."""
    r = np.random.default_rng(seed)
    f = np.cumsum(0.002 + 0.012 * r.normal(size=n))
    cl = {t: 100 * np.exp((f + 0.003 * np.cumsum(r.normal(size=n)) + 0.0001 * i * np.arange(n)) if i < 8 else np.cumsum(0.0015 + 0.012 * r.normal(size=n))) for i, t in enumerate(D.TICKERS)}
    cl[D.TICKERS[0]] = 100 * np.exp(np.cumsum(np.tile([-0.004, -0.004, 0.014], n // 3 + 1)[:n] + 0.0005 * r.normal(size=n)))
    mk = mk3_from(cl, np.mean([c / c[0] for c in cl.values()], axis=0))[0]
    mk.ev = {}
    return mk


def test_grid37_counts_names_neighbours_and_only_the_rule_of_each_node_differs_from_its_source():
    pts, old = G37.krug37(), set(G36.all_by_name36())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 12 and not set(names) & old and max(len(n) for n in names) <= 58 and {S4W, S4X} <= old
    assert {f: len(G37.family_nodes(f)) for f in G37.FAMILY_RU37} == {"G7A": 2, "G7B": 2, "G7C": 2} and len(G37.dv_points()) == 6
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G37.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[6:])
    assert G7A == [S4X.replace("-f0+mf", f"-f0+eq{k}+mf") for k in (20, 60)] and G7C == [S4X.replace("-f0+mf", f"-f0+xu{k}+mf") for k in (2, 3)]
    assert G7B == [S4X.replace("a63top3", "a63wpa252top3"), S4X.replace("+ch126a63", "+wpr252a63")]
    nb = G37.neighbours_names
    assert nb(EQ20) == [EQ60] and nb(WPR) == [WPA] and nb(XU3) == [XU2] and nb(S4X) == [] and G37.base_of(S4W) is None and all(G37.base_of(n) == S4W and ALLP[n].bs == S4W for n in NODES)
    for n in NODES:
        x, p = ALLP[S4X], ALLP[n]
        diff = {f for f in ("eq", "wp", "xu", "rk", "ch", "sq", "lv", "cz", "e5", "ag", "dn", "wm", "ma", "ce") if getattr(p, f, 0) != getattr(x, f, 0)}
        assert diff <= {"eq", "wp", "xu", "rk"} and len(diff - {"rk"}) == 1, n                                                                  # меняется только то, что названо в карточке
        assert p.o("top") == 3 and p.wm == "S50" and p.e5 == (100, 0.5) and p.ch == 126 and p.ag == "hDN" and p.dn == 50 and p.cx == x.cx + 1
    assert [(ALLP[n].eq, ALLP[n].wp, ALLP[n].xu) for n in NODES] == [(20, 0, 0), (60, 0, 0), (0, 1, 0), (0, 2, 0), (0, 0, 2), (0, 0, 3)] and twin(WPA).endswith("+exd") and ALLP[twin(XU3)].xu == 3


def test_eq_on_known_answer_first_k_sessions_on_and_zero_sum_is_off():
    assert list(S37.eq_on(np.array([1.0, -1.0, 1.0, 1.0, -3.0, 1.0]), 2)) == [True, True, False, False, True, False]            # суммы окон: —, —, 0 (не больше нуля), 0, 2, −2
    assert list(S37.eq_on(np.zeros(5), 2)) == [True, True, False, False, False] and S37.eq_on(np.full(3, -1.0), 5).all()         # S4x вне рынка — сумма 0 — выключено; рядов меньше K — как у S4x


def naive_on(mk, pt):
    """Независимо: теневой ряд — (G − C) среднее по 17 из пары Wide основы (`cel_run13.wides_on`), сумма окна — цикл; {дата: включена}."""
    w = R13.wides_on(mk, replace(pt, eq=0), {})[0]
    net, dates = (w.G - w.C).sum(axis=1) / NT, np.asarray(w.dates).astype("datetime64[D]")
    return {dates[j]: bool(j < pt.eq or sum(net[j - pt.eq:j]) > 0) for j in range(len(dates))}


def check_eq(mk, pt):
    """Позиции `eqK` = позиции S4x × (сессия включена); в выключенные сессии все веса на всех барах нули; выключено не всегда и не никогда."""
    src, got, on = S25.positions25(mk, replace(pt, eq=0), {}), S25.positions25(mk, pt, {}), naive_on(mk, pt)
    for t in src:
        keep = np.array([on[d] for d in mk.bars[pt.tf][t].day])
        assert np.array_equal(got[t], src[t] * keep), t
    assert 0 < sum(not v for v in on.values()) < len(on) and any((src[t] != 0).any() and (got[t] == 0).any() for t in src)


def test_eq_positions_equal_s4x_times_session_switch_and_mutants_are_caught(monkeypatch):
    mk = market17()
    for n in (EQ20, EQ60):
        check_eq(mk, ALLP[n])
    real_on, real_shadow = S37.eq_on, S37.shadow_net
    with monkeypatch.context() as m:
        m.setattr(S37, "eq_on", lambda net, k: np.array([j < k or bool(net[j - k + 1:j + 1].sum() > 0) for j in range(len(net))]))      # мутация: в сумму входит доходность текущей сессии
        assert caught(check_eq, mk, ALLP[EQ20])
    with monkeypatch.context() as m:
        def own(mk_, pt_, cache=None):
            d, net = real_shadow(mk_, pt_, cache)
            return d, net * real_on(net, pt_.eq)                                                                                      # мутация: теневой ряд самой точки (доходность только во включённые сессии)
        m.setattr(S37, "shadow_net", own)
        assert caught(check_eq, mk, ALLP[EQ20])
    pt, wc = ALLP[EQ20], R13.wides_on(mk, ALLP[EQ20], {})[0]
    for t, s in S25.positions25(mk, pt, {}).items():                                                                                  # комиссия — по собственным изменениям веса точки (в том числе выход и возврат по правилу)
        b, p = mk.bars[pt.tf][t], np.r_[0.0, s[:-1]]
        assert np.allclose(wc.C[b.cal, D.TICKERS.index(t)], 0.0005 * np.bincount(b.didx, weights=np.abs(p - np.r_[0.0, p[:-1]]), minlength=len(b.days)))


def test_eq_stats_off_share_by_year_and_switches_equal_independent_count():
    mk, pt = market17(), ALLP[EQ20]
    on = naive_on(mk, pt)
    days = sorted(on)
    st = S37.stats37(mk, pt, {})
    assert st["eq_n"] == len(days) and st["eq_sw"] == sum(on[a] != on[b] for a, b in zip(days[:-1], days[1:]))
    for y, share in st["eq_off"].items():
        sel = [on[d] for d in days if str(d)[:4] == y]
        assert abs(share - sel.count(False) / len(sel)) < 1e-12 and 0 < share < 1


def series_hand():
    """Четыре бумаги, 300 сессий; пересмотр f = сессия 290 (окно — сессии 38 … 289): 0 — всегда длинное, растёт до 289 и падает на сессии 290 (текущая); 1 — длинное 10 сессий (показатель не определён);
    2 — длинное всегда, растёт на сессиях i % 5 < 2 (доля 0,4); 3 — длинное ровно на 20 сессиях, из них 10 растущих (0,5, определён)."""
    days, i, on = np.datetime64("2020-01-01") + np.arange(300), np.arange(300), np.ones(300, bool)
    return {D.TICKERS[0]: (days, on, i < 290), D.TICKERS[1]: (days, (i >= 100) & (i < 110), on), D.TICKERS[2]: (days, on, i % 5 < 2), D.TICKERS[3]: (days, (i >= 100) & (i < 120), (i - 100) % 2 == 0)}


def check_wp_values(fn=S37.wp_values, ok=S37.wp_ok):
    f, v = np.datetime64("2020-01-01") + 290, fn(series_hand(), np.datetime64("2020-01-01") + 290)
    want = [1.0, np.nan, sum(1 for k in range(38, 290) if k % 5 < 2) / 252, 0.5]
    assert np.allclose(v[:4], want, equal_nan=True) and np.isnan(v[4:]).all() and abs(want[2] - 0.4) < 0.01                      # доля по 252 сессиям строго раньше f (сессия 290 не входит); 20 длинных сессий — определено
    assert list(ok(v)[:4]) == [True, False, False, True] and not ok(v)[4:].any()                                                    # ровно 0,5 допускается, 0,4 и «не определён» — нет


def test_wp_values_known_answer_undefined_below_20_sessions_and_mutants_are_caught(monkeypatch):
    check_wp_values()
    real = S37.wp_values
    with monkeypatch.context() as m:
        m.setattr(S37, "wp_values", lambda s, f: real(s, f + np.timedelta64(1, "D")))                                                # мутация: доля с текущей сессией
        assert caught(check_wp_values, S37.wp_values)
    assert caught(check_wp_values, real, lambda v: np.isfinite(v))                                                                   # мутация: допускается доля ниже 0,5
    sc = S37.wp_rank({D.TICKERS[0]: 0, D.TICKERS[1]: 0}, np.array([0.3, np.nan] + [np.nan] * 15))
    assert sc[0] == 0.3 and sc[1] == -1.0 and np.isneginf(sc[2:]).all()                                                              # без показателя — после всех, без баров — не в ранге


def naive_wp(mk, pt, f):
    """Независимо: состояния основы `states22`, цикл по сессиям окна 252 по прошлую сессию; доля c[k] / c[k − 1] > 1 среди сессий с длинным состоянием на первом баре; меньше 20 — nan."""
    bs, out = S22.states22(mk, pt, {}), np.full(NT, np.nan)
    for j, t in enumerate(D.TICKERS):
        db, b = mk.bars["D"][t], mk.bars[pt.tf][t]
        i = max([k for k in range(len(db.days)) if db.days[k] < f], default=-1)
        got = [db.c[k] / db.c[k - 1] > 1 for k in range(max(1, i - 251), i + 1) if bs[t][0][int(np.flatnonzero(b.day == db.days[k])[0])]]
        out[j] = sum(got) / len(got) if len(got) >= 20 else np.nan
    return out


def check_wp(mk):
    """`wpa252`: ранг как у S4x, допуск = `a63` И показатель определён и ≥ 0,5; `wpr252`: допуск как у S4x, ранг по убыванию показателя (без показателя — после всех)."""
    _, firsts, o0, k0 = S25.review25(mk, replace(ALLP[WPA], wp=0), {})
    _, _, oa, ka = S25.review25(mk, ALLP[WPA], {})
    _, _, orr, kr = S25.review25(mk, ALLP[WPR], {})
    for i, f in enumerate(firsts):
        v = naive_wp(mk, ALLP[WPA], f)
        assert np.array_equal(oa[i], o0[i]) and np.array_equal(ka[i], k0[i] & np.isfinite(v) & (np.nan_to_num(v) >= 0.5)), (i, "wpa")
        assert np.array_equal(kr[i], k0[i]) and list(orr[i][orr[i] >= 0]) == [int(j) for j in np.argsort(-np.where(np.isfinite(v), v, -1.0), kind="stable")], (i, "wpr")
    return (ka != k0).any(), (orr != o0).any()


def test_wpa_wpr_review_equals_independent_calc_and_mutants_are_caught(monkeypatch):
    mk = wp_market()
    assert check_wp(mk) == (True, True)                                                                                              # допуск что-то убирает, ранг что-то меняет
    with monkeypatch.context() as m:
        m.setattr(S37, "wp_ok", lambda v: np.isfinite(v))                                                                            # мутация: допускается доля ниже 0,5
        assert caught(check_wp, mk)
    assert S37.wp_ok(np.array([0.5, 0.49, np.nan])).tolist() == [True, False, False]


def test_wpa_removes_places_without_replacement_and_ticker_zero_is_dropped():
    mk = wp_market()
    base = R13.wides_on(mk, ALLP[S4X], {})[0]
    wc = R13.wides_on(mk, ALLP[WPA], {})[0]
    assert (np.abs(base.P[:, 0]) > 0).any() and not (np.abs(wc.P[:, 0]) > 0).any()                                                   # бумага с долей 1/3 не получает позиций
    ref, got = S25.review25(mk, replace(ALLP[WPA], wp=0), {}), S25.review25(mk, ALLP[WPA], {})
    assert (got[3] <= ref[3]).all() and np.array_equal(got[2], ref[2])


def hand_returns():
    """Дневные бары: доходности ±1 % по очереди; на сессии 30 — выброс +2,1 % (k = 2: 0,021 > 2σ окна 0,02052; с днём выброса в окне σ больше и порог 0,0221 — не пропуск); на сессии 40 — выброс +6 %."""
    ret = np.array([0.01 * (-1.0) ** i for i in range(60)])
    ret[0], ret[30], ret[40] = 0.0, 0.021, 0.06
    return ret, mkbars(100 * np.cumprod(1 + ret), day=np.datetime64("2020-01-01") + np.arange(60))


def naive_skip(c, k):
    """Независимо: сессия d пропускается, если c[d − 1] / c[d − 2] − 1 > k · stdev(20 доходностей по d − 2 включительно); меньше 20 — нет."""
    r = [None] + [c[i] / c[i - 1] - 1 for i in range(1, len(c))]
    return np.array([d >= 22 and r[d - 1] > k * statistics.stdev(r[d - 21:d - 1]) for d in range(len(c))])


def check_xu_skip(fn=S37.xu_skip):
    ret, db = hand_returns()
    for k in (2, 3):
        got = fn(db, k)
        assert np.array_equal(got, naive_skip(db.c, k)), k
    assert S37.xu_skip(db, 2)[31] and not S37.xu_skip(db, 2)[30] and not S37.xu_skip(db, 2)[32] and S37.xu_skip(db, 3)[41] and not S37.xu_skip(db, 3)[31] and not S37.xu_skip(db, 2)[:22].any()    # только сессия ПОСЛЕ выброса
    assert not ret[30] > 2 * statistics.stdev(ret[11:31]) and ret[30] > 2 * statistics.stdev(ret[10:30])                               # данные различают окно с днём выброса (не пропуск) и без него (пропуск)


def test_xu_skip_known_answer_next_session_only_and_mutants_are_caught(monkeypatch):
    check_xu_skip()
    real = S37.xu_skip
    with monkeypatch.context() as m:
        m.setattr(S37, "xu_skip", lambda db, k: np.r_[real(db, k)[1:], False])                                                      # мутация: снимается позиция в день выброса (сессия d − 1)
        assert caught(check_xu_skip, S37.xu_skip)
    def incl(db, k):                                                                                                                  # мутация: разброс считается с днём выброса
        r = S37.day_returns(db)
        return np.array([i >= 22 and bool(r[i - 1] > k * np.std(r[i - 20:i], ddof=1)) for i in range(len(r))])
    assert caught(check_xu_skip, incl)


def check_xu(mk, pt, fn=None):
    """Позиции `xuK` = позиции S4x, кроме бумаги в сессию после выброса: там нуль на всех барах; места и веса остальных бумаг прежние; позиция в день выброса не снимается."""
    src, got = S25.positions25(mk, replace(pt, xu=0), {}), S25.positions25(mk, pt, {})
    assert np.array_equal(held_grid25(mk, pt, {})[3], held_grid25(mk, replace(pt, xu=0), {})[3])
    removed = 0
    for t in src:
        db, day = mk.bars["D"][t], mk.bars[pt.tf][t].day
        sk = naive_skip(db.c, pt.xu)
        keep = ~sk[np.searchsorted(db.days, day)]
        assert np.array_equal(got[t], src[t] * keep), t
        removed += int(((src[t] != 0) & ~keep).sum())
    assert removed > 0


def test_xu_positions_equal_s4x_except_the_session_after_a_spike_and_stats_are_counted(monkeypatch):
    mk = market17()
    for n in (XU2, XU3):
        check_xu(mk, ALLP[n])
    real = S37.xu_skip
    with monkeypatch.context() as m:
        m.setattr(S37, "xu_skip", lambda db, k: np.r_[real(db, k)[1:], False])                                                      # мутация: позиция снимается в день выброса
        assert caught(check_xu, mk, ALLP[XU2])
    st = S37.stats37(mk, ALLP[XU2], {})
    trig = sum(int(naive_skip(mk.bars["D"][t].c, 2).sum()) for t in D.TICKERS)
    assert st["xu_trig"] == trig and st["xu_days"] == sum(len(mk.bars["D"][t].c) for t in D.TICKERS) and 0 < st["xu_hit"] <= st["xu_trig"] and 0 < st["xu_pos"] <= st["xu_days"]


def check_differs(rule_off=None):
    """Каждое правило круга 37 меняет набор дней в позиции против S4x на синтетическом рынке; не больше 3 бумаг; плеча нет (сумма весов ≤ 1, вес бумаги ≤ 50 %)."""
    for n in NODES:
        mk = wp_market() if n == WPA else market17()
        pt = ALLP[n] if rule_off is None else rule_off(ALLP[n])
        base, (wc, wn) = R13.wides_on(mk, ALLP[S4X], {})[0], R13.wides_on(mk, pt, {})
        assert ((np.abs(wc.P) > 0) != (np.abs(base.P) > 0)).any(), n
        assert max((np.abs(w.P).sum(axis=1) / NT).max() for w in (wc, wn)) <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, pt, {}) <= 3, n


def test_every_circle37_rule_changes_the_set_of_days_has_no_leverage_and_base_mutant_is_caught():
    check_differs()
    assert caught(check_differs, rule_off=lambda p: replace(p, eq=0, wp=0, xu=0))                                                    # мутация: точки считаются как основа
    with pytest.raises(AssertionError, match="плечо"):                                                                               # утверждение о плече срабатывает на весах больше 1
        S12.check_leverage(np.full((3, NT), 2.0))


OLD_LINES, SHA_OLD = 2400, "3a3522bb7ac1f606428a61d147d02d789c77691f5495b52be56c8c5442047b7b"        # заголовок и 2399 строк реестра в коммите e8497069c; sha256 — держит эту сумму при отсутствии коммита в копии


def test_reestr_first_2399_rows_are_those_of_commit_e8497069c_and_circle37_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "e8497069c:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d37 = R37.split37(R.read_reestr_all())
    if not len(d37):
        pytest.skip("круг 37 не посчитан")
    assert list(d37["name"]) == [p.name for p in G37.krug37()] and list(d37["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d37) + 1))
    assert d37[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d37["krug"] == 37).all()
    assert set(d37["fam"]) == set(G37.FAMILY_RU37) | {f + "0" for f in G37.FAMILY_RU37} and (d37["strat"] == "S4").all()


def test_check37_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d37 = R37.split37(df)
    if not len(d37):
        pytest.skip("круг 37 не посчитан")
    assert C37.check37(df) == [] and C37.check_reestr37(d_prev, d37) == []
    k = d37.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C37.check_reestr37(d_prev, k)                                                            # мутант: K не по соседям
    assert C37.check_reestr37(d_prev, d37.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d37.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C37.check_reestr37(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d37.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C37.check_reestr37(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_and_rule_stats_are_stored(monkeypatch):
    st = DOC37.load_json(R37.VOL37)
    if not st:
        pytest.skip("круг 37 не посчитан")
    pts = G37.krug37()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= 0.5 + 1e-9 and v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["compose_x"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]])
    assert all(st[n]["eq_n"] > 0 and st[n]["eq_sw"] >= 0 and all(0 <= x <= 1 for x in st[n]["eq_off"].values()) for n in G7A) and all(st[n]["xu_trig"] >= st[n]["xu_hit"] >= 0 and st[n]["xu_pos"] > 0 for n in G7C)
    assert C37.check_stats37(pts) == []
    for name, key, val in ((G7A[0], "eq_n", 0), (G7C[0], "xu_hit", 10 ** 9), (G7C[0], "xu_days", 0), (G7C[0], "wsum", 1.2)):          # мутанты статистики (нет сессий, пропусков при месте больше пропусков, нет бумаго-дней, сумма весов 1,2 — плечо)
        monkeypatch.setattr(DOC37, "load_json", lambda p, name=name, key=key, val=val: {n: {**v, key: val} if n == name else v for n, v in st.items()})
        assert C37.check_stats37(pts), key


def test_run_krug37_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 37).any():
        pytest.skip("круг 37 не посчитан")
    with pytest.raises(SystemExit):
        C37.cmd_run37()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle37_days_differ_from_the_source_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 37).any():
        pytest.skip("круг 37 не посчитан")
    names = DOC37.own_names(df)
    for n in NODES:
        ref, pt = (D27C.ticker_days(DOC37.series_path(x, names)).index for x in (S4X, n))
        assert (~pt.isin(ref)).any() or (~ref.isin(pt)).any(), n                                     # набор бумаго-дней в позиции отличается от S4x


def synth_nodes(rows, wr_x):
    return pd.DataFrame([{"name": n, "fam": "G7A", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "sh1": h1, "sh2": h2, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "wr_x": wr_x, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, h1, h2, rt, wr) in enumerate(rows, 1)])


ROWS = [("x1", 0.01, 1.2, 1.1, 1.3, 20.0, 51.74), ("x2", 0.02, 1.2, 1.1, 1.3, 20.0, 51.85), ("x3", 0.03, 0.9, 1.1, 1.3, 20.0, 52.0), ("x4", 0.04, 1.2, 1.1, 1.3, 14.0, 52.0), ("x7", 0.045, 1.2, 0.8, 1.6, 20.0, 52.0),
        ("x5", 0.05, 1.0, 0.95, 1.05, 17.0, 51.9), ("x6", 0.09, 1.1, 1.0, 1.2, 18.0, 52.5)]


def check_select_conditions(monkeypatch, wr_x=51.88, want="x5"):
    """G7A (доля S4w 51,69; S4x — wr_x): x1 — доля к S4w +0,05; x2 — 51,85; x3 — Шарп ниже цели; x4 — доходность ниже цели; x7 — Шарп в первой половине 0,8; x5 и x6 — все условия. При доле S4x 51,88 берётся x5; при 51,70 — x2."""
    nr = synth_nodes(ROWS, wr_x)
    monkeypatch.setattr(DOC37, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC37.select37(pd.DataFrame({"krug": [37], "name": ["x1"]}), [])
    assert named == {"S4 из G7A": want} and set(none) == {"S4 из G7B", "S4 из G7C"}


def test_select37_requires_share_targets_and_sharpe_in_each_half_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        check_select_conditions(m, 51.70, "x2")
    for name in ("share_ok", "reach_targets", "halves_ok"):
        with monkeypatch.context() as m:
            m.setattr(DOC37, name, lambda rows: rows)                                                # мутация: условие не применяется
            assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC37, "gains", lambda nr: nr)                                                     # мутация: условие на долю к S4w не применяется
        assert caught(check_select_conditions, m, 51.70, "x2")
    assert [(s, f) for _, s, f, _ in DOC37.ROLES] == [("S4", f) for f in ("G7A", "G7B", "G7C")]


def test_select37_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 37).any():
        pytest.skip("круг 37 не посчитан")
    opened = V.opened_pairs(37)
    named, dropped, over, none = DOC37.select37(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC37.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC37.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G37.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert min(by.loc[n, "sharpe_h1"], by.loc[n, "sharpe_h2"]) >= tg["sharpe"]                    # Шарп не ниже цели в каждой половине
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC37.MIN_GAIN - 1e-9 and by.loc[n, "wr_t"] >= by.loc[S4X, "wr_t"] - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC37.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей все условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC37.conditions(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc37_helper_rows_known_answer(monkeypatch):
    ids = {"a": "G7A01", "b": "G7C01", S4X: "S4x"}
    assert DC37.eq_rows(ids, ["a"], {"a": {"eq_off": {"2015": 0.5, "2016": 0.25}, "eq_sw": 7}}) == [["G7A01", "50.0", "25.0", "—", "—", "—", "—", "—", "7"]] and DC37.eq_rows(ids, ["a"], {}) == []
    assert DC37.xu_rows(ids, ["b"], {"b": {"xu_days": 200, "xu_trig": 5, "xu_pos": 50, "xu_hit": 2}}) == [["G7C01", "2.50", "5", "4.00", "2"]] and DC37.xu_rows(ids, ["b"], {"b": {"xu_days": 0}}) == []
    assert DC37.wp_rows(ids, ["a"], {"a": {"empty": 0.1, "compose_x": 0.75}, S4X: {"empty": 0.0}}) == [["G7A01", "10.0", "0.0", "25.0"]]
    ix = pd.MultiIndex.from_arrays([pd.to_datetime(["2015-01-05"] * 4), list("ABCD")])
    days = {"x": pd.Series([1.0, -1.0, 2.0, -2.0], index=ix), "n": pd.Series([1.0, 2.0], index=ix[[0, 2]])}
    monkeypatch.setattr(DC37.C27, "ticker_days", lambda p: days[p])
    assert DC37.removed_rows({"n": "G7A01", S4X: "S4x"}, ["n"], lambda n: "x" if n == S4X else n) == [["G7A01", "2", "50.0", "0.0", "100.0"]]       # убраны −1 и −2 (прибыльных 0 %), остались +1 и +2 (100 %)


def test_doc37_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 37).any():
        pytest.skip("круг 37 не посчитан")
    text, inside = DOC37.DOC37.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC37.build(df)
    for part in ("общ.осн", "Шарп по годам", "Доля прибыльных дней по годам", "Δприб", "Шnext", "оборот", "<30", "Σвес%", "Ш/осн", "Ш/S4x", "нет у S4w", "нет у S4x", "вых/100", "сост=S4w", "сост≠S4x", "корр.", "убрано",
                 "приб.убр", "приб.ост", "перекл.", "проп/100", "пустых", "ддпорт", "S4w", "S4x", "Г84", "Г85", "Г86", "G7A01", "G7B01", "G7C01", "ср.бум"):
        assert part in text, part
    assert "Узлов по перечню 6" in text and "(текст — `cel/vyvody_krug37.md`" not in text


@pytest.mark.parametrize("s3,s4", [(S3H, n) for n in NODES] + [(S3F, WPR), (S3_P20, XU3), (S3_EO, EQ60), (HH126_S3, WPA), (SX_S3, XU2), (twin(S3H), twin(WPA)), (twin(S3F), twin(EQ20)), (twin(HH126_S3), twin(XU3))])
def test_gate_opens_circle37_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle37_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{XU2}+x"), (S3H, EQ20.replace("eq20", "eq30")), (S3H, WPA.replace("wpa252", "wpa250")), (EQ20, EQ20), (S3H, XU2.replace("+xu2+", "+xu4+")), (S3H, S3F)):     # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и рядов с синтетическими открытиями: S4 (круга 37, затем прежних — `pool`) с S3h и двойник `exd` последней пары (двойник самой длинной точки — `wpa252`); точки — не из `vorota.csv`, со сверкой `tpy_k`."""
    df = R.read_reestr_all()
    d37 = df[(df["krug"] == 37) & df["fam"].isin(G37.FAMILY_RU37)]
    pool = [WPA, *d37["name"], *df[(df["krug"] == 36) & df["fam"].isin(G36.FAMILY_RU36)]["name"], *df[(df["krug"] == 35) & df["fam"].isin(G35.FAMILY_RU35)]["name"], *df[(df["krug"] == 34) & df["fam"].isin(G34.FAMILY_RU34)]["name"],
            *df[(df["krug"] == 33) & df["fam"].isin(G33.FAMILY_RU33)]["name"]]
    if not len(d37):
        pytest.skip("круг 37 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in dict.fromkeys(pool) if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=2)
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3H, free[0]), (S3H, free[1]), (twin(S3H), twin(free[1]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle37_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 37 (или прежнего круга) и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle37_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out.strip()
    assert out.endswith("OK") and f"открытий {rows[-1]['num']}" in out
