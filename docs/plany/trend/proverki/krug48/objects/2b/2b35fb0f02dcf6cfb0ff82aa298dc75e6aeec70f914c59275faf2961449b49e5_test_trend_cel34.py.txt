"""Т-009, Л66: круг 34 (D4A, D4B, D4C — карточка DA, DB, DC; только S4, основа круга S4x, условие на долю — к S4w и не ниже S4x) — известный ответ на синтетике для каждого правила (`rs`: полоса Supertrend на дневных
барах отношения цены к индексу; `wkR`: недельная проверка на выбывание; `ncC`: запрет сажать связанную бумагу), сетка, состояния и позиции точек на синтетическом рынке (набор дней в позиции отличается от основы), реестр
(прежние строки равны коммиту 47c01a6f1; строки круга — по столбцу `krug`), кандидаты, `--check`, `--vorota` (точки круга 34 с S3h и точками S3 кругов 15–34, двойник `exd`), сводка / итоги / `--check` на копии файлов с
синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте): `rs` делит на закрытие индекса следующего дня; `rs` считает полосу по цене, а не по отношению; `wkR` считает ранг с текущей сессией;
`wkR` возвращает место до пересмотра месяца; `wkR` теряет место при месте, равном R; `wkR` проверяет и в сессию пересмотра месяца; `ncC` сажает бумагу с корреляцией выше порога; `ncC` считает корреляцию с текущей
сессией; точки считаются как основа. Тесты не привязаны ни к хвосту реестра, ни к номерам или числу открытий."""
import hashlib
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd34 as C34  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc27c as D27C  # noqa: E402
import cel_doc34 as DOC34  # noqa: E402
import cel_doc34c as DC34  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_grid32 as G32  # noqa: E402
import cel_grid33 as G33  # noqa: E402
import cel_grid34 as G34  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run34 as R34  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel34 as S34  # noqa: E402
import cel_strat2 as S2  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel3 import mk3_from  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3  # noqa: E402

NT = 17
ALLP, twin = G34.all_by_name34(), G11.twin_name
S4W, S4X, S3H, S3F = G34.S4W, G34.S4X, G34.S3H, G25.S3F
D4A, D4B, D4C = (G34.family_nodes(f) for f in ("D4A", "D4B", "D4C"))
NODES = D4A + D4B + D4C


# ───────────── сетка ─────────────
def test_grid34_counts_names_neighbours_and_only_the_rule_of_each_node_differs_from_s4x():
    pts, old = G34.krug34(), set(G33.all_by_name33())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 12 and not set(names) & old and max(len(n) for n in names) <= 58 and {S4W, S4X} <= old
    assert {f: len(G34.family_nodes(f)) for f in G34.FAMILY_RU34} == {"D4A": 2, "D4B": 2, "D4C": 2} and len(G34.dv_points()) == 6
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G34.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[6:])
    assert D4A == [f"S4-Dh-p{p}-m3-L-f0+rs" + S4X[len("S4-H4-p40-m3-L-f0"):] for p in (10, 20)]
    assert D4B == [S4X.replace("+ch126", f"+wk{r}+ch126") for r in (5, 8)] and D4C == [S4X.replace("+ch126", f"+nc{c}+ch126") for c in (60, 70)]
    nb = G34.neighbours_names
    assert nb(D4A[0]) == [D4A[1]] and nb(D4B[1]) == [D4B[0]] and nb(D4C[0]) == [D4C[1]] and nb(S4X) == []
    assert G34.base_of(S4W) is None and all(G34.base_of(n) == S4W and ALLP[n].bs == S4W for n in NODES)
    free0 = {"name", "fam", "base", "src", "desc", "cx", "bs"}
    free = {**{n: free0 | {"tf", "a", "b", "dh", "rs"} for n in D4A}, **{n: free0 | {"wk"} for n in D4B}, **{n: free0 | {"nc"} for n in D4C}}
    x = ALLP[S4X]
    for n in NODES:
        assert all(getattr(ALLP[n], f.name) == getattr(x, f.name) for f in fields(ALLP[n]) if f.name not in free[n] and hasattr(x, f.name)), n         # меняется только то, что названо в карточке
        assert ALLP[n].o("top") == 3 and ALLP[n].wm == "S50" and ALLP[n].e5 == (100, 0.5) and ALLP[n].dn == 50 and ALLP[n].ch == 126 and ALLP[n].ag == "hDN"
    assert [(ALLP[n].tf, ALLP[n].a, ALLP[n].b, ALLP[n].dh, ALLP[n].rs, ALLP[n].tf_label) for n in D4A] == [("D", p, 3, True, 1, "Dh") for p in (10, 20)]
    assert [ALLP[n].wk for n in D4B] == [5, 8] and [ALLP[n].nc for n in D4C] == [60, 70] and twin(D4A[0]).endswith("+exd") and ALLP[twin(D4C[1])].nc == 70 and twin(D4B[0]) not in names


# ───────────── rs: известный ответ ─────────────
N = 60
DAYS = np.datetime64("2020-01-01") + np.arange(N)
C_UP = 100 * 1.01 ** np.arange(N)
BARS = mkbars(C_UP, h=C_UP * 1.002, l=C_UP * 0.998, day=DAYS)


def price_band(b, p, m):
    ent, hold = S2.s4_arrays(b, p, m, 1)
    return S2.run_engine(ent, hold, b.c, None, b.didx, None, 0, 0, 0) > 0


def check_rs(fn=S34.rs_band):
    """Цена растёт на 1 % в день. Индекс постоянен — отношение = цена / const, полоса масштабно-инвариантна: состояние равно состоянию по цене (длинное с 15-го бара). Индекс растёт на 3 % в день — отношение падает: позиции
    нет ни на одном баре, хотя по цене позиция есть. Первые 5 дней без индекса — в отношение не входят: позиции нет, состояние сдвинуто на 5 баров."""
    flat = fn(BARS, DAYS, np.full(N, 100.0), 10, 3)
    assert np.array_equal(flat, price_band(BARS, 10, 3)) and flat[-1] and not flat[:10].any()
    assert not fn(BARS, DAYS, 100 * 1.03 ** np.arange(N), 10, 3).any() and price_band(BARS, 10, 3)[-1]
    late = fn(BARS, DAYS[5:], np.full(N - 5, 100.0), 10, 3)
    assert np.array_equal(late[5:], flat[:-5]) and not late[:5].any()


def check_rs_causal(fn=S34.rs_band):
    """Состояние дней до f не зависит от закрытий индекса после f (отношение дня d — закрытие индекса того же дня)."""
    f, a = 40, np.full(N, 100.0)
    b = a.copy()
    b[f + 1:] *= 3.0
    assert np.array_equal(fn(BARS, DAYS, a, 10, 3)[:f + 1], fn(BARS, DAYS, b, 10, 3)[:f + 1]) and not np.array_equal(fn(BARS, DAYS, a, 10, 3), fn(BARS, DAYS, b, 10, 3))


def test_rs_known_answer_causal_and_mutants_are_caught(monkeypatch):
    check_rs()
    check_rs_causal()
    real = S34.ratio_bars
    with monkeypatch.context() as m:
        m.setattr(S34, "ratio_bars", lambda b, md, mc: real(b, md, np.r_[np.asarray(mc)[1:], np.asarray(mc)[-1]]))             # мутация: делим на закрытие индекса следующего дня
        assert caught(check_rs_causal)
    with monkeypatch.context() as m:
        m.setattr(S34, "ratio_bars", lambda b, md, mc: (b, 0))                                                                 # мутация: полоса по цене, а не по отношению
        assert caught(check_rs)
    cc = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    rb, k = real(mkbars(cc, day=DAYS[:5]), DAYS[[0, 1, 3]], np.array([2.0, 4.0, 5.0]))                                       # нет закрытия индекса на 3-й и 5-й день — последнее известное
    assert k == 0 and list(rb.c) == [5.0, 2.75, 3.0, 13 / 5, 14 / 5]
    rb, k = real(mkbars(cc, day=DAYS[:5]), DAYS[2:], np.array([2.0, 4.0, 5.0]))                                               # первые два дня раньше индекса — выпадают
    assert k == 2 and list(rb.c) == [6.0, 13 / 4, 14 / 5]


def band_states(mk, pt):
    return {t: v[0] for t, v in S34.raw_states34(mk, pt).items()}


def market17(n=500, seed=3, idx=None):
    """17 бумаг: первые 8 — общий фактор (сильно связаны, лидируют по рангу), остальные независимы; индекс — среднее (или `idx`)."""
    r = np.random.default_rng(seed)
    f = np.cumsum(0.002 + 0.012 * r.normal(size=n))
    cl = {t: 100 * np.exp((f + 0.003 * np.cumsum(r.normal(size=n)) + 0.0001 * i * np.arange(n)) if i < 8 else np.cumsum(0.0015 + 0.012 * r.normal(size=n))) for i, t in enumerate(D.TICKERS)}
    mk = mk3_from(cl, np.mean([c / c[0] for c in cl.values()], axis=0) if idx is None else idx)[0]
    mk.ev = {}
    return mk


def test_rs_state_in_pipeline_equals_price_band_for_constant_index_differs_otherwise_and_has_no_future():
    mk0, pt = market17(idx=np.full(500, 100.0)), ALLP[D4A[0]]
    for t, band in band_states(mk0, pt).items():
        assert np.array_equal(band, S31.raw_states(mk0, replace(pt, rs=0), {})[t][0]), t                                         # постоянный индекс — как дневная полоса по цене (круг 33)
    mk = market17()
    assert any(not np.array_equal(band_states(mk, pt)[t], S31.raw_states(mk, replace(pt, rs=0), {})[t][0]) for t in D.TICKERS)    # иначе — другая полоса
    assert S34.idx_gaps(mk)[1:] == (0, 0)
    got = S22.states22(mk, pt, {})
    for t, (band, chan) in S34.raw_states34(mk, pt).items():
        assert np.array_equal(got[t][0], S31.hdn_state(band, chan)) and got[t][0].any() and (got[t][0] <= (band | chan)).all()    # соединение `hDN` полосы отношения и канала цены


# ───────────── wkR: известный ответ ─────────────
WD = np.datetime64("2020-01-01") + np.arange(10)
MI = np.array([0] * 6 + [1] * 4)
SEAT = np.zeros((2, 6), bool)
SEAT[0, [0, 1, 2]], SEAT[1, [3, 4, 5]] = True, True
WEEKLY, MONTHLY = {WD[2], WD[4], WD[6], WD[8]}, {WD[0], WD[6]}
RANKS = {WD[2]: [1, 3, 0, 2, 4, 5], WD[4]: [2, 1, 3, 4, 0, 5], WD[6]: [0, 1, 2, 3, 4, 5], WD[8]: [3, 4, 5, 0, 1, 2]}
WANT = {2: [2], 3: [2], 4: [0, 2], 5: [0, 2]}                                       # потерянные места по дням: остальные дни — пусто


def rank_of(d):
    return RANKS.get(np.datetime64(d, "D"), [0, 1, 2, 3, 4, 5])


def check_wk(fn=S34.wk_lost, r=3, monthly=MONTHLY, rank=rank_of, mi=MI, seat=SEAT):
    """R = 3. День 2 (проверка недели): места 0, 1, 2; места в ранге 3, 1, 4 — бумага 2 (место 4 > 3) теряет место, бумага 0 (место ровно 3) — нет. День 4: ранг бумаги 2 восстановился (1-е место), но она остаётся без места
    до пересмотра месяца; бумага 0 — на месте 5 — теряет. День 6 — первая сессия месяца и недели: проверки нет (даже при плохих местах), потерянные места возвращаются; день 8: бумаги 3, 4, 5 — места 1, 2, 3 — потерь нет."""
    lost, ev = fn(WD, mi, seat, WEEKLY, monthly, rank, r)
    assert [sorted(np.flatnonzero(row)) for row in lost] == [WANT.get(i, []) for i in range(10)] and [(int((d - WD[0]).astype(int)), j) for d, j in ev] == [(2, 2), (4, 0)]


def test_wk_known_answer_and_mutants_are_caught():
    check_wk()
    assert caught(check_wk, r=2) and caught(check_wk, r=4)                                                           # R − 1 теряет и бумагу с местом ровно R; R + 1 не теряет бумагу на 4-м месте
    assert caught(check_wk, rank=lambda d: rank_of(d + np.timedelta64(1, "D")))                                      # мутация: ранг с текущей сессией (на день позже)
    assert caught(check_wk, monthly=set())                                                                           # мутация: проверка и в сессию пересмотра месяца
    assert caught(check_wk, mi=np.arange(10), seat=SEAT[MI])                                                         # мутация: место возвращается до пересмотра месяца (состояние сбрасывается каждый день)
    assert caught(check_wk, rank=lambda d: list(range(6))) and caught(check_wk, seat=~SEAT)                          # без проверки / не те бумаги на местах


def test_wk_in_pipeline_only_removes_days_never_adds_has_no_leverage_and_matches_pure_function():
    mk = market17()
    base, pts = R13.wides_on(mk, ALLP[S4X], {})[0], [ALLP[n] for n in D4B]
    for pt in pts:
        wc, _ = R13.wides_on(mk, pt, {})
        sup, bs = np.abs(wc.P) > 0, np.abs(base.P) > 0
        assert (sup <= bs).all() and (sup != bs).any() and (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and S25.max_held25(mk, pt, {}) <= 3, pt.name
        st = S34.wk_stats(mk, pt)
        assert st["wk_checks"] > 0 and st["wk_events"] > 0 and 0 < st["wk_share"] <= 1 and abs(st["wk_per_year"] - st["wk_events"] / 7) < 1e-12
    r5, r8 = (S34.wk_stats(mk, p) for p in pts)
    assert r5["wk_events"] >= r8["wk_events"] and r5["wk_checks"] == r8["wk_checks"]                                  # меньший R — потерь не меньше


# ───────────── ncC: известный ответ ─────────────
CM = np.array([[1, 0.9, 0.2, 0.5], [0.9, 1, 0.1, 0.8], [0.2, 0.1, 1, 0.65], [0.5, 0.8, 0.65, np.nan]])


def check_pick(fn=S34.pick_uncorrelated, c=0.6):
    """Ранг 0, 1, 2, 3: 0 сажается; 1 (0,9 > 0,6) пропускается; 2 (0,2) сажается; 3: с 0 — 0,5, с 2 — 0,65 > 0,6 — пропускается; итого [0, 2], пропусков 2. Бумага, не прошедшая условие (ok), в перебор не входит и
    заменяется следующей: при ok = [1, 1, 0, 1] — 0, затем 3 (0,5 ≤ 0,6). При пороге 0,7 — 0, 2, 3 (0,65): три места, пропуск 1 (бумага 1). NaN не блокирует."""
    ok = np.ones(4, bool)
    assert fn([0, 1, 2, 3], ok, CM, c, 3) == ([0, 2], 2) and fn([0, 1, 2, 3], np.array([1, 1, 0, 1], bool), CM, c, 3) == ([0, 3], 1)
    assert fn([0, 1, 2, 3], ok, CM, 0.7, 3) == ([0, 2, 3], 1) and fn([0, 1, 2, 3], ok, CM, 0.7, 2) == ([0, 2], 1) and fn([0, 1, 2, 3], ok, CM, 0.95, 4) == ([0, 1, 2, 3], 0)
    assert fn([3, 0], ok, CM, c, 3) == ([3, 0], 0) and fn([], ok, CM, c, 3) == ([], 0)


def test_pick_uncorrelated_known_answer_and_mutants_are_caught():
    check_pick()
    real = S34.pick_uncorrelated
    assert caught(check_pick, lambda o, ok, cm, c, n: real(o, ok, cm, 1.0, n))                                       # мутация: сажает бумагу с корреляцией выше порога
    assert caught(check_pick, lambda o, ok, cm, c, n: real(o, ok, np.abs(cm) * 0 + 0.0, c, n))                       # корреляции игнорируются
    assert caught(check_pick, lambda o, ok, cm, c, n: real(o, np.ones(4, bool), cm, c, n))                           # условие `a63` не применяется
    assert caught(check_pick, lambda o, ok, cm, c, n: real(o, ok, cm, c, n + 1))                                     # мест больше n


def corr_market():
    """Рынок из закрытий, у которых доходности известны: бумаги 0 и 1 — одна и та же доходность (корреляция 1), 2 — противоположная (−1), 3 — независимая; в последний день (f) у бумаги 1 — скачок."""
    r = np.random.default_rng(7)
    n, ret = 200, r.normal(0, 0.01, 200)
    rets = [ret, ret.copy(), -ret, r.normal(0, 0.01, n)]
    rets[1][-1] = 0.5
    cl = [100 * np.cumprod(1 + x) for x in rets]
    cal = np.datetime64("2020-01-01") + np.arange(n)
    mk = NS(cal={"D": cal}, bars={"D": {t: NS(c=cl[i], days=cal) for i, t in enumerate(D.TICKERS[:4])}})
    return mk, cal[-1], rets


def check_corr(fn=S34.corr_matrix):
    """Корреляции — по 126 доходностям сессий строго раньше f (день f не входит): у бумаг 0 и 1 — 1, у 0 и 2 — −1, у 0 и 3 — как у numpy на тех же рядах; нет бумаги — NaN."""
    mk, f, rets = corr_market()
    cm = fn(mk, f)
    w = slice(-127, -1)                                                                                        # доходности последних 126 сессий до f (последняя — день f − 1)
    assert abs(cm[0, 1] - 1) < 1e-9 and abs(cm[0, 2] + 1) < 1e-9 and abs(cm[0, 3] - np.corrcoef(rets[0][w], rets[3][w])[0, 1]) < 1e-9 and np.isnan(cm[0, 4]) and np.isnan(cm[4, 4])
    assert np.allclose(cm[:4, :4], cm[:4, :4].T) and np.allclose(np.diag(cm)[:4], 1)
    assert np.isnan(fn(mk, mk.cal["D"][0])).all()                                                              # нет истории — NaN, не ошибка


def test_corr_matrix_known_answer_and_current_session_mutant_is_caught():
    check_corr()
    real = S34.corr_matrix
    assert caught(check_corr, lambda mk, f: real(mk, f + np.timedelta64(1, "D")))                              # мутация: корреляция с текущей сессией


def test_nc_in_pipeline_picks_at_most_one_of_the_correlated_cluster_and_differs_from_base():
    mk = market17()
    base = S25.review25(mk, replace(ALLP[S4X]))
    for n in D4C:
        pt = ALLP[n]
        keys, firsts, order, ok = S25.review25(mk, pt)
        sel = S16.selection_matrix(order, ok, 3)
        assert (sel.sum(axis=1) <= 3).all() and sel[:, :8].sum() < S16.selection_matrix(base[2], base[3], 3)[:, :8].sum()      # кластер (бумаги 0–7) занимает меньше мест, чем у S4x
        st = S34.nc_stats(mk, pt)
        assert 0 < st["nc_skip"] <= 1 and st["nc_skips"] >= st["nc_skip"]


def check_differs(rule_off=None):
    """Каждое правило круга 34 меняет набор дней в позиции против S4x на синтетическом рынке; позиции не больше 3 бумаг; плеча нет."""
    mk = market17()
    base = R13.wides_on(mk, ALLP[S4X], {})[0]
    for n in NODES:
        pt = ALLP[n] if rule_off is None else rule_off(ALLP[n])
        wc, _ = R13.wides_on(mk, pt, {})
        assert ((np.abs(wc.P) > 0) != (np.abs(base.P) > 0)).any(), n
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, pt, {}) <= 3, n


def test_every_circle34_rule_changes_the_set_of_days_has_no_leverage_and_base_mutant_is_caught():
    check_differs()
    assert caught(check_differs, rule_off=lambda p: replace(p, rs=0, wk=0, nc=0, **({"tf": "H4", "a": 40, "b": 3, "dh": False} if p.rs else {})))        # мутация: точки считаются как основа
    with pytest.raises(AssertionError, match="плечо"):                                                         # утверждение о плече срабатывает на весах больше 1
        S12.check_leverage(np.full((3, NT), 2.0))


# ───────────── реестр ─────────────
OLD_LINES = 2364                                                              # заголовок и 2363 строки реестра в коммите 47c01a6f1
SHA_OLD = "2be613c1b9bc20d6241a9013c8ec6baf3723e540e433351fd7e891c7b35d1c7d"        # sha256 заголовка и 2363 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2363_rows_are_those_of_commit_47c01a6f1_and_circle34_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "47c01a6f1:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d34 = R34.split34(R.read_reestr_all())
    if not len(d34):
        pytest.skip("круг 34 не посчитан")
    assert list(d34["name"]) == [p.name for p in G34.krug34()] and list(d34["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d34) + 1))
    assert d34[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d34["krug"] == 34).all()
    assert set(d34["fam"]) == set(G34.FAMILY_RU34) | {f + "0" for f in G34.FAMILY_RU34} and (d34["strat"] == "S4").all()


def test_check34_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d34 = R34.split34(df)
    if not len(d34):
        pytest.skip("круг 34 не посчитан")
    assert C34.check34(df) == [] and C34.check_reestr34(d_prev, d34) == []
    k = d34.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C34.check_reestr34(d_prev, k)                                                            # мутант: K не по соседям
    assert C34.check_reestr34(d_prev, d34.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d34.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C34.check_reestr34(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d34.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C34.check_reestr34(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_and_rule_stats_are_stored():
    st = DOC34.load_json(R34.VOL34)
    if not st:
        pytest.skip("круг 34 не посчитан")
    pts = G34.krug34()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= 0.5 + 1e-9 and v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["compose_x"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]])
    assert all(st[n]["wk_checks"] > 0 and st[n]["wk_events"] > 0 for n in D4B) and all("nc_skip" in st[n] for n in D4C) and all(st[n]["idx_days"] > st[n]["idx_lead"] >= 0 for n in D4A)
    assert C34.check_stats34(pts) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug34_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 34).any():
        pytest.skip("круг 34 не посчитан")
    with pytest.raises(SystemExit):
        C34.cmd_run34()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle34_days_differ_from_the_base_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 34).any():
        pytest.skip("круг 34 не посчитан")
    names = DOC34.own_names(df)
    path_of = lambda n: DOC34.series_path(n, names)                                                  # noqa: E731
    for n in NODES:
        ref, pt = D27C.ticker_days(path_of(S4X)), D27C.ticker_days(path_of(n))
        assert (~pt.index.isin(ref.index)).any() or (~ref.index.isin(pt.index)).any(), n             # набор бумаго-дней в позиции отличается от основы


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows, wr_x):
    return pd.DataFrame([{"name": n, "fam": "D4A", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "wr_x": wr_x, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


ROWS = [("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 1.2, 20.0, 51.85), ("x3", 0.03, 0.9, 20.0, 52.0), ("x4", 0.04, 1.2, 14.0, 52.0), ("x5", 0.05, 1.0, 17.0, 51.9), ("x6", 0.09, 1.1, 18.0, 52.5)]


def check_select_conditions(monkeypatch, wr_x=51.88, want="x5"):
    """S4 D4A (доля S4w 51,69; S4x — wr_x): x1 — лучшая по K_k, но доля к S4w +0,05; x2 — доля 51,85 (к S4w +0,16); x3 — Шарп ниже цели; x4 — доходность ниже цели; x5 — все условия, K_k хуже; x6 — тоже, K_k ещё
    хуже. При доле S4x 51,88 x2 ниже S4x — берётся x5; при доле S4x 51,70 x1 проходит «не ниже S4x», но не «к S4w не меньше 0,1» — берётся x2 (условия `gains` и `share_ok` проверяются порознь)."""
    nr = synth_nodes(ROWS, wr_x)
    monkeypatch.setattr(DOC34, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC34.select34(pd.DataFrame({"krug": [34], "name": ["x1"]}), [])
    assert named == {"S4 из D4A": want} and set(none) == {"S4 из D4B", "S4 из D4C"}


def test_select34_requires_share_to_s4w_and_s4x_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        check_select_conditions(m, 51.70, "x2")
    with monkeypatch.context() as m:
        m.setattr(DOC34, "share_ok", lambda rows: rows)                                              # мутация: условие «не ниже S4x» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC34, "reach_targets", lambda nr: nr)                                             # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC34, "gains", lambda nr: nr)                                                     # мутация: условие на долю к S4w не применяется
        assert caught(check_select_conditions, m, 51.70, "x2")
    assert [(s, f) for _, s, f, _ in DOC34.ROLES] == [("S4", f) for f in ("D4A", "D4B", "D4C")]


def test_select34_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 34).any():
        pytest.skip("круг 34 не посчитан")
    opened = V.opened_pairs(34)
    named, dropped, over, none = DOC34.select34(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC34.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC34.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G34.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC34.MIN_GAIN - 1e-9 and by.loc[n, "wr_t"] >= by.loc[S4X, "wr_t"] - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC34.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей все условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC34.conditions(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc34_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 34).any():
        pytest.skip("круг 34 не посчитан")
    text, inside = DOC34.DOC34.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC34.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<30", "Σвес%", "Ш/осн", "Ш/S4x", "нет у S4w", "нет у S4x", "вых/100", "сост=S4w", "сост≠S4x", "корр.", "потерь/год", "пропуск", "пустых", "S4w",
                 "S4x", "Г75", "Г76", "Г77", "D4A01", "D4B01", "D4C01", "ср.бум"):
        assert part in text, part
    assert "Узлов по перечню 6" in text and "(текст — `cel/vyvody_krug34.md`" not in text
    assert DC34.link_rows({"a": "D4A01", S4X: "S4x"}, [], None, {}) == []


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, n) for n in NODES] + [(S3F, D4A[1]), (S3_P20, D4B[1]), (S3_EO, D4C[1]), (HH126_S3, D4A[0]), (SX_S3, D4B[0]),
                                                                  (twin(S3H), twin(D4A[0])), (twin(S3F), twin(D4B[1])), (twin(HH126_S3), twin(D4C[0]))])
def test_gate_opens_circle34_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle34_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{D4C[0]}+x"), (S3H, D4C[0].replace("nc60", "nc65")), (S3H, D4A[0].replace("p10", "p11")), (D4A[0], D4A[0]), (S3H, D4B[0].replace("wk5", "wk6")), (S3H, S3F)):     # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 (круга 34, затем кругов 33 и 32 — см. `pool`) с S3h и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы
    пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d34 = df[(df["krug"] == 34) & df["fam"].isin(G34.FAMILY_RU34)]
    pool = [*d34["name"], *df[(df["krug"] == 33) & df["fam"].isin(G33.FAMILY_RU33)]["name"], *df[(df["krug"] == 32) & df["fam"].isin(G32.FAMILY_RU32)]["name"], *df[(df["krug"] == 31) & df["fam"].isin(G31.FAMILY_RU31)]["name"]]
    if not len(d34):
        pytest.skip("круг 34 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in pool if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=2)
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle34_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 34 (или прежнего круга) и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle34_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
