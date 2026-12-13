"""Т-004, Л23: круг 5 — известные ответы на синтетике для U (край окна, N = 1), V (двойной моментум, окно 63), W (смена стороны по состоянию рынка: длинные по сильнейшим при бычьем флаге,
короткие по слабейшим при медвежьем, смена флага внутри месяца), X (в медвежьем состоянии — деньги), Y (недельный пересмотр); сетка (62), реестр (K по узлам круга 4, дозапись), ворота для точек круга 5.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): в W флаг рынка берёт текущий день; короткие открываются в бычьем состоянии; слабейшие ранжируются с текущей
сессией (и слабейшие = сильнейшие); сумма |весов| > 1; в X в медвежьем состоянии остаётся длинная; в V непрошедшая заменяется следующей; вес N = 1 не 1. Тест в сеть и к данным ≥ 2022 не ходит."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd5 as C5  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc5 as DOC5  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run5 as R5  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel5 as SEL5  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, rw_market  # noqa: E402
from test_trend_cel3 import gate_kw, mk3_from  # noqa: E402
from test_trend_cel4 import first_of_period, inclusive, key_at, market, mkdf, names  # noqa: E402

TK = {t: D.TICKERS.index(t) for t in ("AFLT", "ALRS", "SBER")}
SPEC3, SPEC4 = G5.BASES5


def by_name():
    return {p.name: p for p in G5.krug5()}


def p5(sel, n=1, sm=3, la=126, spec=("S3", "D", 3, 1, "f0")):
    """Точка V / W / X на дневных барах (малые окна — синтетика); имя и база не важны."""
    return G5._p5(spec, sel, "x", "", n, sm=sm if sel != "V" else 0, la=la if sel == "V" else 0)


# ───────────── W: известный ответ ─────────────
def w_case(n=200):
    t = np.arange(n)
    days = pd.bdate_range("2020-01-06", periods=n)
    f = first_of_period(days, "M", 110)
    g = f + 6                                                                  # день обвала индекса внутри месяца
    nm = first_of_period(days, "M", f + 1)
    aflt = 100 * 1.01 ** t                                                     # сильнейшая за 63 сессии, сигнал «длинная» с t = 3
    alrs = 100 * 0.997 ** t                                                    # слабейшая до f (−19 %), сигнал «короткая» с t = 3
    sber = np.where(t < f, 100.0, 40.0)                                        # стоит, на первой сессии месяца обваливается: отбор месяца этого не видит
    idx = np.where(t < g, 100.0 + t, 100.0 + g - 40 - 5.0 * (t - g))           # растёт до g − 1, на g обвал и дальше вниз
    mk, _ = mk3_from({"AFLT": aflt, "ALRS": alrs, "SBER": sber}, idx, start="2020-01-06")
    return mk, days, idx, f, g, nm


def flag_prev(idx, s, d):
    """Независимый расчёт: знак (закрытие − SMA s) последнего дня строго раньше d."""
    i = d - 1
    return int(np.sign(idx[i] - idx[i - s + 1:i + 1].mean())) if i >= s - 1 else 0


def check_w(sel="W"):
    mk, days, idx, f, g, nm = w_case()
    lg, sg = SEL5.sides_ws(mk, p5(sel))
    fl = {d: flag_prev(idx, 3, d) for d in range(f, nm)}
    assert fl[g] > 0 and fl[g + 1] < 0 and all(v > 0 for d, v in fl.items() if d <= g) and all(v < 0 for d, v in fl.items() if d > g)     # флаг по прошлому дню: смена на g + 1
    assert [float(lg["AFLT"][d]) for d in range(f, nm)] == [1.0 if fl[d] > 0 else 0.0 for d in range(f, nm)]      # бычий: длинная по сильнейшей (AFLT)
    assert [float(sg["ALRS"][d]) for d in range(f, nm)] == [-1.0 if fl[d] < 0 and sel == "W" else 0.0 for d in range(f, nm)]   # медвежий: короткая по слабейшей (ALRS); у X — деньги
    assert not lg["ALRS"][f:nm].any() and not lg["SBER"][f:nm].any() and not sg["AFLT"][f:nm].any() and not sg["SBER"][f:nm].any()   # SBER (обвал на первой сессии) и прочие не выбраны
    both = {t: ((lg[t] != 0) & (sg[t] != 0)).any() for t in lg}
    assert not any(both.values())                                              # на одной бумаге длинная и короткая не бывают вместе
    assert (np.sum([np.abs(lg[t]) + np.abs(sg[t]) for t in lg], axis=0) <= 1).all()   # N = 1: на баре не больше одной бумаги, сумма |весов| ≤ 1


def test_w_known_answer_both_sides_and_flag_change_inside_month():
    check_w("W")
    mk, days, idx, f, g, nm = w_case()
    wc, _ = R5.wides5(mk, p5("W"))
    k = 17.0
    pos = lambda d, t: float(wc.P[d, TK[t]])  # noqa: E731
    assert pos(g + 1, "AFLT") == k and pos(g + 1, "ALRS") == 0.0                # позиция бара g + 1 — состояние закрытия g (флаг прошлого дня g − 1: бычий)
    assert pos(g + 2, "AFLT") == 0.0 and pos(g + 2, "ALRS") == -k               # сторона сменилась со следующего бара после смены флага (флаг g + 1 — медвежий)
    assert wc.scale == k and (np.abs(wc.P).sum(axis=1) / 17).max() <= 1.0 + 1e-12


def test_w_mutations_are_caught(monkeypatch):
    current_day = lambda mk, b, s: D.asof_flag(mk.ref["idx"][0], D.day_flags(*mk.ref["idx"], s), b.day, False)  # noqa: E731
    muts = {"market_flag": current_day,
            "side_allowed": lambda sel, fl: (fl > 0, (fl > 0) & (sel == "W")),                                  # короткие открываются в бычьем состоянии
            "bottom_mask": SEL4.top_mask}                                                                        # «слабейшие» = сильнейшие
    for attr, fn in muts.items():
        monkeypatch.setattr(SEL5, attr, fn)
        assert caught(check_w), attr
        monkeypatch.undo()
    check_w()
    monkeypatch.setattr(SEL4, "before", inclusive)                                                               # слабейшие ранжируются с текущей сессией (обвал SBER на первой сессии месяца)
    assert caught(check_w)


# ───────────── X: в медвежьем состоянии — деньги ─────────────
def test_x_keeps_cash_in_bear_and_same_long_side_as_w(monkeypatch):
    check_w("X")
    mk, days, idx, f, g, nm = w_case()
    lw, sw = SEL5.sides_ws(mk, p5("W"))
    lx, sx = SEL5.sides_ws(mk, p5("X"))
    assert all(np.array_equal(lw[t], lx[t]) for t in lw) and not any(sx[t].any() for t in sx)                   # бычья сторона та же, коротких нет
    assert (lx["AFLT"][g + 1:] == 0).all() and lx["AFLT"][f:g + 1].min() == 1.0                                   # в медвежьем состоянии AFLT (сигнал «длинная» держится) — вне рынка
    monkeypatch.setattr(SEL5, "side_allowed", lambda sel, fl: (np.ones(len(fl), bool), (fl < 0) & (sel == "W")))     # мутация: в медвежьем состоянии длинная остаётся
    assert caught(check_w, "X")


def test_weights_sum_not_over_one_with_both_sides_and_mutation(monkeypatch):
    mk, _ = rw_market(n_days=900)
    pt = G5._p5(("S3", "D", 3, 1, "f0"), "W", "x", "", 2, sm=20)

    def check():
        w = R5.wides5(mk, pt)[0]
        s = np.abs(w.P).sum(axis=1) / 17
        assert w.scale == 8.5 and (w.P < 0).any() and (w.P > 0).any()                                       # обе стороны встретились
        assert s.max() <= 1.0 + 1e-12 and s.max() == pytest.approx(1.0)                                     # сумма |весов| ≤ 1 и бывает ровно 1
    check()
    monkeypatch.setattr(R2, "weight_k", lambda top, wts: 17.0 / (top - 1))                                  # мутация: вес 1/(N−1)
    assert caught(check)


def test_sides_split_adds_up_to_the_whole_and_bear_share_known_answer():
    mk, days, idx, f, g, nm = w_case()
    pt = p5("W")
    wc, _ = R5.wides5(mk, pt)
    wl, ws = R5.side_wides(mk, pt)
    assert np.allclose(wl.P + ws.P, wc.P) and np.allclose(wl.G + ws.G, wc.G) and np.allclose(wl.C + ws.C, wc.C) and (wl.P >= 0).all() and (ws.P <= 0).all()   # части складываются в целое
    rows, kr = np.ones(len(wc.dates), bool), pd.Series(0.0, index=pd.date_range("2019-01-01", "2021-01-01"))
    (rl, el), (rs, es) = R5.side_stats(wl, rows), R5.side_stats(ws, rows)
    total = M.indicators(wc, rows, kr, D.TICKERS)
    assert abs(rl + rs - total["ret"]) < 0.01 and abs(el + es - total["expo"]) < 0.1 and es > 0 and rs != 0.0    # доходность и экспозиция сторон дают целое (до округления по бумагам)
    share = R5.bear_share(mk, 3, years=[2020])[2020]
    d = days[days.year == 2020]
    expect_bear = np.mean([flag_prev(idx, 3, i) < 0 for i in range(len(d))])
    expect_undef = np.mean([flag_prev(idx, 3, i) == 0 for i in range(len(d))])
    assert share == pytest.approx((expect_bear, expect_undef)) and 0 < share[0] < 1 and share[1] > 0           # доля медвежьих сессий года и «не определён» (SMA ещё не набрана)


# ───────────── V: двойной моментум с окном 63 ─────────────
def v_closes():
    n = 460
    t = np.arange(n)
    days = pd.bdate_range("2018-01-01", periods=n)
    f = first_of_period(days, "M", 400)
    aflt = 100 * np.exp(0.004 * t)                                                                             # сильнейшая и за 63, и за 126 сессий
    alrs = np.where(t < f - 63, 100.0, 100.0 * np.exp(0.0015 * (t - f + 63)))                                  # вторая за 63 (≈ +10 %); за 126 те же +10 % — ниже ставки 16 %
    sber = np.where(t < f - 126, 100.0, 100.0 * np.exp(0.003 * np.minimum(t - f + 126, 63)))                   # за 63 — третья (стоит), за 126 — +21 % выше ставки
    return {"AFLT": aflt, "ALRS": alrs, "SBER": sber}, days, f


def check_v(mutant=False):
    closes, days, f = v_closes()
    mk, _ = market(closes, rate_value=0.30)
    key, i = key_at(days, f, "M"), f - 1
    acc = (1 + 0.30 / 365) ** (days[i] - days[i - 126]).days - 1                                               # независимая запись накопленной ставки за 126 сессий
    ret = {t: closes[t][i] / closes[t][i - 126] - 1 for t in closes}
    r63 = {t: closes[t][i] / closes[t][i - 63] - 1 for t in closes}
    assert ret["AFLT"] > acc and ret["SBER"] > acc > ret["ALRS"] and r63["AFLT"] > r63["ALRS"] > r63["SBER"]    # условие задачи
    sel = SEL5.select_v(mk, p5("V", n=2, la=126))[key]
    assert names(sel) == ["AFLT"] and sel.sum() / 2 == 0.5                                                      # ALRS отсеяна и не заменена SBER: доля 1/2 — в деньгах
    assert names(SEL4.select4(mk, G4._pt(G4.BASES[0], "M", 2, "x", "", 63))[key]) == ["AFLT", "ALRS"]          # без абсолютного фильтра по окну 63 — обе
    assert names(SEL5.select_v(mk, p5("V", n=2, la=63))[key]) == ["AFLT", "ALRS"]                              # окно La = 63: ALRS (+10 %) выше накопленной за 63 сессии (≈ 8 %)


def test_v_known_answer_and_replacement_mutation(monkeypatch):
    check_v()
    monkeypatch.setattr(SEL4, "combine_abs", lambda score, ok, n: SEL4.top_mask(np.where(ok, score, -np.inf), n))   # мутация: непрошедшая заменяется следующей по рангу
    assert caught(check_v)


# ───────────── U (N = 1) и Y (недельный пересмотр, окно 63) ─────────────
def u_closes():
    n, t = 300, np.arange(300)
    days = pd.bdate_range("2018-01-01", periods=n)
    f = first_of_period(days, "M", 200)
    aflt = np.where(t < f - 63, 100.0, 100.0 * np.exp(0.01 * np.minimum(t - f + 63, 33)))                      # растёт 33 сессии, последние 30 стоит: сильнейшая за 63, слабая за 21
    alrs = np.where(t < f - 30, 100.0, 100.0 * np.exp(0.005 * (t - f + 30)))                                   # растёт последние 30 сессий: сильнейшая за 21
    alrs[f:] = alrs[f - 1]
    return {"AFLT": aflt, "ALRS": alrs, "SBER": np.full(n, 100.0)}, days, f


def test_u_single_name_weight_one_and_window_edge(monkeypatch):
    closes, days, f = u_closes()
    mk, _ = market(closes)
    pts = by_name()
    p21, p63 = pts[f"{G5.stem(SPEC3)}+lm21top1wNu"], pts[f"{G5.stem(SPEC3)}+lm63top1wNu"]
    key = key_at(days, f, "M")
    assert names(SEL4.select4(mk, p21)[key]) == ["ALRS"] and names(SEL4.select4(mk, p63)[key]) == ["AFLT"]    # N = 1: одна бумага; окно 21 и 63 дают разных лидеров
    assert p21.fam == "U" and p21.o("top") == 1 and R2.weight_k(1, "1/N") == 17.0

    def check_weight():
        w = R5.wides5(rw_market(n_days=600)[0], replace(p21, tf="D", a=3, b=1))[0]                                # дневные бары синтетики: тот же отбор
        s = np.abs(w.P).sum(axis=1) / 17
        assert w.scale == 17.0 and np.abs(w.P).max() == 17.0 and s.max() == pytest.approx(1.0) and s.max() <= 1.0 + 1e-12     # вес единственной бумаги 1
    check_weight()
    monkeypatch.setattr(R2, "weight_k", lambda top, wts: 17.0 / (top + 1))                                       # мутация: вес N = 1 равен 1/2
    assert caught(check_weight)


def test_y_weekly_review_window_63_known_answer(monkeypatch):
    n = 420
    t = np.arange(n)
    days = pd.bdate_range("2018-01-01", periods=n)
    fm = first_of_period(days, "M", 300)
    g = fm + 2
    aflt = np.where(t <= g, 100 * 1.002 ** t, 100 * 1.002 ** g)                                                # растёт медленно до g, потом стоит
    alrs = np.where(t <= g, 100.0, 100 * 1.02 ** (t - g))                                                      # стоит до g, потом растёт быстрее
    wk = first_of_period(days, "W", g + 9)
    sber = np.full(n, 100.0)
    sber[wk + 2:] = 300.0                                                                                      # взлёт внутри недели пересмотра — отбор недели его видеть не должен
    mk, _ = market({"AFLT": aflt, "ALRS": alrs, "SBER": sber})
    pt = G5.krug5()[-1]
    one = G4._pt(SPEC3, "Q", 1, "x", "", 63, "W")

    def check():
        assert key_at(days, fm, "M") == key_at(days, wk, "M")
        q = SEL4.select4(mk, one)
        mo = SEL4.select4(mk, G4._pt(SPEC3, "M", 1, "x", "", 63, "M"))
        assert names(q[key_at(days, wk, "W")]) == ["ALRS"] and names(mo[key_at(days, wk, "M")]) == ["AFLT"] and len(q) > 3 * len(mo)
    check()
    assert pt.fam == "Y" and pt.per == "W" and pt.lm == 63 and pt.sel == "Q"
    monkeypatch.setattr(SEL4, "before", lambda days, day: int(np.searchsorted(days, day + np.timedelta64(6, "D"), side="right")) - 1)   # мутация: данные до конца текущей недели
    assert caught(check)


# ───────────── сетка, K, реестр ─────────────
def test_grid_has_62_points_with_card_counts_names_and_neighbours():
    pts = G5.krug5()
    fam = {f: sum(p.fam == f for p in pts) for f in "UVWXY"}
    assert len(pts) == 62 and fam == {"U": 14, "V": 18, "W": 12, "X": 12, "Y": 6}
    assert len({p.name for p in pts}) == 62 and not {p.name for p in pts} & set(G4.all_by_name4())
    assert {s: sum(p.strat == s for p in pts) for s in ("S3", "S4")} == {"S3": 31, "S4": 31}
    assert all(p.wts == "1/N" and p.o("top") in (1, 2, 3, 4) and p.base in {x.name for x in pts} | set(G4.all_by_name4()) for p in pts)
    assert all(p.shorts == (p.fam == "W") for p in pts) and {p.sm for p in pts if p.fam in "WX"} == {100, 200} and {p.la for p in pts if p.fam == "V"} == {63, 126, 252}
    assert {(p.lm, p.o("top")) for p in pts if p.fam == "U" and p.strat == "S3"} == {(a, b) for a in (21, 42) for b in (1, 2, 3)} | {(63, 1)}   # (63; 2), (63; 3) — круг 4
    nb = lambda n: sorted(G5.neighbours_names(n))  # noqa: E731
    s3 = G5.stem(SPEC3)
    assert nb(f"{s3}+lm63top3wNu") == sorted([f"{s3}+lm42top3wNu", f"{s3}+lm63top2wNu", f"{s3}+lm63top4wNu"])     # точки круга 4 — соседи в семействе U
    assert nb(f"{s3}+lm21top1wNu") == sorted([f"{s3}+lm42top1wNu", f"{s3}+lm21top2wNu"])
    assert nb(f"{s3}+dm63a126top3wNu") == sorted([f"{s3}+dm63a126top2wNu", f"{s3}+dm63a126top4wNu", f"{s3}+dm63a63top3wNu", f"{s3}+dm63a252top3wNu"])
    assert nb(f"{s3}+sw100top2wNu") == sorted([f"{s3}+sw200top2wNu", f"{s3}+sw100top3wNu"]) and nb(f"{s3}+cs200top4wNu") == sorted([f"{s3}+cs100top4wNu", f"{s3}+cs200top3wNu"])
    assert nb(f"{G5.stem(SPEC4)}+wk63top3wNu") == sorted([f"{G5.stem(SPEC4)}+wk63top2wNu", f"{G5.stem(SPEC4)}+wk63top4wNu"])
    assert not set(G5.neighbours_names(f"{s3}+sw100top2wNu")) & {p.name for p in pts if p.fam == "X"}       # W и X соседями друг другу не бывают


def test_k_uses_circle4_nodes_admission_and_append_only(tmp_path):
    s3 = G5.stem(SPEC3)
    row = {"sharpe": 1.0, "sharpe_h1": 0.2, "sharpe_h2": 0.3, "sharpe_next": 0.9}
    df5 = pd.DataFrame([{"name": f"{s3}+lm42top3wNu", "mera": 0.5, **row}, {"name": f"{s3}+lm42top2wNu", "mera": 0.3, **row, "sharpe_h2": -0.3}, {"name": f"{s3}+lm42top1wNu", "mera": 0.2, **row}])
    prev = pd.DataFrame({"name": [f"{s3}+lm63top3wNu", f"{s3}+lm63top2wNu", f"{s3}+lm63top1wNu", f"{s3}+lm21top1wNu", f"{s3}+lm21top2wNu", f"{s3}+lm21top3wNu"],
                         "mera": [0.2, 0.9, 0.4, 0.6, 0.1, 0.7]})                                              # (63; 2), (63; 3) — точки круга 4 из реестра
    k = R5.add_k5(df5, prev)
    assert list(k["K"]) == pytest.approx([(0.5 + 0.7 + 0.2 + 0.3) / 4, (0.3 + 0.1 + 0.9 + 0.2 + 0.5) / 5, (0.2 + 0.6 + 0.4 + 0.3) / 4])     # шаг по Lm и по N, узлы круга 4 — соседи
    assert list(k["admitted"]) == [True, False, True]                                                          # второй половины нет — не допущена
    p = tmp_path / "r.csv"
    old = pd.DataFrame([{c: 0.5 for c in R5.COLS5} | {"name": "a1", "num": 1, "tf": "H1", "sides": "L", "filt": "f0", "params": "x, y", "krug": 4, "fam": "M", "base": "", "wts": "1/N", "dd_port": -1.0}])
    old[R5.COLS5].to_csv(p, index=False, float_format="%.10g")
    before = p.read_bytes()
    n5 = old.assign(name="n5", num=2, krug=5, fam="U")
    R5.append_reestr5(n5, p)
    assert p.read_bytes().startswith(before) and len(pd.read_csv(p)) == 2
    with pytest.raises(SystemExit):
        R5.append_reestr5(n5, p)                                                                             # повтор имени — отказ
    with pytest.raises(SystemExit):
        R5.append_reestr5(n5.assign(name="n6", num=9), p)                                                    # номера не подряд — отказ
    d14, d5 = R5.split5(pd.concat([old, n5, n5.assign(name="n7", num=3, krug=3)], ignore_index=True))
    assert list(d5["name"]) == ["n5"] and set(d14["name"]) == {"a1", "n7"}                                    # круги 1–4 и круг 5 разделены по `krug`


def reestr_frames():
    """Согласованные таблицы кругов 1–4 (только узлы U — точки круга 4) и круга 5 по сетке: check_reestr5 обязан их принять."""
    s3, s4 = G5.stem(SPEC3), G5.stem(SPEC4)
    nodes = [f"{s}+lm63top{n}wNu" for s in (s3, s4) for n in (2, 3, 4)]
    df14 = pd.DataFrame({"name": nodes, "mera": 0.5, "num": range(1, 7)})
    pts = G5.krug5()
    d5 = pd.DataFrame([{"name": p.name, "num": 7 + i, "mera": 0.4, "lag_sharpe": 0.4, "lag_ret": 0.1, "lag_dd": 0.0, "lag_wr": 0.2, "sharpe": 1.0, "sharpe_h1": 0.2, "sharpe_h2": 0.3,
                        "sharpe_next": 0.9, "fam": p.fam, "base": p.base, "wts": p.wts, "dd_port": -2.0, "sides": "LS" if p.shorts else "L"} for i, p in enumerate(pts)])
    return df14, R5.add_k5(d5, df14)


def test_check_reestr5_accepts_consistent_and_catches_wrong_k_admission_or_order():
    df14, d5 = reestr_frames()
    assert C5.check_reestr5(df14, d5) == []
    assert C5.check_reestr5(df14, d5.assign(K=d5["K"] + 0.01))
    assert C5.check_reestr5(df14, d5.assign(admitted=~d5["admitted"]))
    assert C5.check_reestr5(df14, d5.iloc[::-1])                                                              # порядок и номера — как в сетке
    assert C5.check_reestr5(df14, d5.assign(dd_port=np.nan))                                                  # просадка портфеля задана у всех точек круга 5
    assert C5.check_reestr5(df14, d5.assign(sides="L"))                                                       # W — длинные и короткие


# ───────────── названные варианты ─────────────
def test_named5_main_contrasts_and_frozen_opened_pairs(tmp_path):
    s3, s4 = G5.stem(SPEC3), G5.stem(SPEC4)
    a = {"U": f"{s3}+lm42top3wNu", "W": f"{s3}+sw100top3wNu", "V": f"{s3}+dm63a126top3wNu"}
    b = {"U": f"{s4}+lm42top3wNu", "W": f"{s4}+sw100top3wNu", "V": f"{s4}+dm63a126top3wNu"}
    df = mkdf([{"name": a["U"], "strat": "S3", "fam": "U", "K": 0.30}, {"name": a["W"], "strat": "S3", "fam": "W", "K": 0.40}, {"name": a["V"], "strat": "S3", "fam": "V", "K": 0.35},
               {"name": b["U"], "strat": "S4", "fam": "U", "K": 0.30}, {"name": b["W"], "strat": "S4", "fam": "W", "K": 0.45}, {"name": b["V"], "strat": "S4", "fam": "V", "K": 0.50}]).assign(krug=5)
    nm = DOC5.named5(df)
    assert nm[DOC5.ROLE_MAIN] == (a["U"], b["U"]) and nm[DOC5.ROLE_A] == (a["W"], b["W"]) and nm[DOC5.ROLE_B] == (a["V"], b["V"])    # главный — лучшие по K; (а) — W; (б) — V
    assert DOC5.named5(df, [(a["U"], b["U"])])[DOC5.ROLE_MAIN] != (a["U"], b["U"])                            # открывавшаяся пара пропускается — следующая по K
    assert DOC5.named5(df.assign(admitted=df["fam"] != "W"))[DOC5.ROLE_MAIN] == (a["U"], b["U"]) and DOC5.ROLE_A not in DOC5.named5(df.assign(admitted=df["fam"] != "W"))
    assert "нет допущенных точек (S3: 0, S4: 0)" in DOC5.absent5(df.assign(admitted=df["fam"] != "W"), DOC5.ROLE_A)
    v = tmp_path / "v.csv"
    v.write_text("num,time,s3,s4\n" + "".join(f"{i},t,a{i},b{i}\n" for i in range(1, 11)), encoding="utf-8")
    assert V.opened_pairs(5, v) == [(f"a{i}", f"b{i}") for i in range(1, 8)] and len(V.opened_pairs(4, v)) == 4     # документ круга 5 не зависит от более поздних открытий


# ───────────── ворота: точки круга 5 ─────────────
def test_gate_opens_circle5_pair_writes_dd_port_aside_and_keeps_vorota_format(tmp_path):
    p3_, p4_ = f"{G5.stem(SPEC3)}+sw100top2wNu", f"{G5.stem(SPEC4)}+dm63a126top2wNu"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    rows = V.read_rows(tmp_path / "vorota.csv")
    assert list(rows[0]) == V.VCOLS and row["num"] == 1 and "S3_dd_port" in row and "S4_dd_port" in row    # формат vorota.csv не менялся; dd_port — рядом
    dop = V.read_rows(tmp_path / V.DOP_NAME)
    assert len(dop) == 1 and float(dop[0]["S3_dd_port"]) <= 0.0 and float(dop[0]["S4_dd_port"]) <= 0.0 and dop[0]["s4"] == p4_
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p3_}.parquet")
    assert q["date"].min() >= pd.Timestamp("2022-01-03") and q["scale"].iloc[0] == 8.5
    with pytest.raises(SystemExit):
        V.open_pair(p3_, p4_, **gate_kw(tmp_path))                                                           # повторное открытие — отказ
    with pytest.raises(SystemExit):
        V.open_pair(f"{G5.stem(SPEC3)}+sw100top9wNu", p4_, **gate_kw(tmp_path))                              # нет такой точки


def test_gate_opens_u_and_x_pair_and_old_circles_still_open(tmp_path):
    p3_, p4_ = f"{G5.stem(SPEC3)}+lm21top1wNu", f"{G5.stem(SPEC4)}+cs200top3wNu"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n05.12.2026,S3-H1-N50-MN-J126,S4-Dh-p10-m3-JI126,P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    assert row["num"] == 1 and float(row["S3_dd_port"]) <= 0.0 and float(row["S4_dd_port"]) <= 0.0
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p3_}.parquet")
    assert q["scale"].iloc[0] == 17.0 and q["pos"].abs().max() <= 17.0
    old = V.open_pair("S3-H1-N50-MN-J126", "S4-Dh-p10-m3-JI126", **gate_kw(tmp_path))                        # точки кругов 1–4 — как раньше (без dd_port)
    assert old["num"] == 2 and "S3_dd_port" not in old


def test_wides5_delegates_old_points_and_p5_has_own_rule():
    mk, _ = rw_market(n_days=600)
    old = G4._pt(("S3", "D", 3, 1, "f0"), "M", 2, "x", "", 126)
    a, b = R5.wides5(mk, old)[0], R4.wides4(mk, old)[0]
    assert np.array_equal(a.P, b.P) and np.array_equal(a.G, b.G) and a.scale == b.scale == 8.5               # U, Y и точки кругов 1–4 считает прежний движок
    w = [p for p in G5.krug5() if p.fam == "W"][0]
    assert isinstance(w, G5.P5) and isinstance(w, G3.P3) and R4.is_nw(w) and w.tf_label == "H1" and w.shorts
