"""Т-009, Л69: круг 36 (F6A, F6B, F6C; только S4, основы S4x и S4w) — известный ответ на синтетике для `sq126` / `sr126`, `lvQ`, `ce`, сетка, позиции (набор дней в позиции отличается от основы), реестр (прежние строки
равны коммиту 9461bcd7a), кандидаты, `--check`, `--vorota` (с S3h и точками S3 кругов 15–36, двойник `exd`), сводка / итоги / `--check` на копии файлов с синтетическим открытием. Мутации (`caught`): `sr126` и `lvQ` с
текущей сессией; `sq126` равен `hh126`; `lvQ` допускает бумагу выше квантили; `ce` после дня с диапазоном выше среднего, с диапазоном текущей сессии, внутри сессии; точки как основа; условия кандидата не применяются."""
import hashlib
import statistics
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
import cel_cmd36 as C36  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc27c as D27C  # noqa: E402
import cel_doc36 as DOC36  # noqa: E402
import cel_doc36c as DC36  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid33 as G33  # noqa: E402
import cel_grid34 as G34  # noqa: E402
import cel_grid35 as G35  # noqa: E402
import cel_grid36 as G36  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run36 as R36  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel25 as S25  # noqa: E402
from cel_sel25 import held_grid25  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel36 as S36  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3  # noqa: E402
from test_trend_cel34 import market17  # noqa: E402

NT = 17
ALLP, twin = G36.all_by_name36(), G11.twin_name
S4W, S4X, S3H, S3F = G36.S4W, G36.S4X, G36.S3H, G25.S3F
F6A, F6B, F6C = (G36.family_nodes(f) for f in ("F6A", "F6B", "F6C"))
NODES = F6A + F6B + F6C
SRC = {F6A[0]: S4X, F6A[1]: S4X, F6B[0]: S4X, F6B[1]: S4X, F6C[0]: S4X, F6C[1]: S4W}


def test_grid36_counts_names_neighbours_and_only_the_rule_of_each_node_differs_from_its_source():
    pts, old = G36.krug36(), set(G35.all_by_name35())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 12 and not set(names) & old and max(len(n) for n in names) <= 58 and {S4W, S4X} <= old
    assert {f: len(G36.family_nodes(f)) for f in G36.FAMILY_RU36} == {"F6A": 2, "F6B": 2, "F6C": 2} and len(G36.dv_points()) == 6
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G36.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[6:])
    assert F6A == [S4X.replace("+ch126", f"+{t}126") for t in ("sq", "sr")] and F6B == [S4X.replace("a63top3", f"a63lv{q}top3") for q in (50, 67)]
    assert F6C == [S4X.replace("-f0+mf", "-f0+ce+mf"), S4W.replace("-f0+mf", "-f0+ce+mf")]
    nb = G36.neighbours_names
    assert nb(F6A[0]) == [F6A[1]] and nb(F6B[1]) == [F6B[0]] and nb(F6C[0]) == [F6C[1]] and nb(S4X) == []
    assert G36.base_of(S4W) is None and all(G36.base_of(n) == S4W and ALLP[n].bs == S4W for n in NODES)
    free0 = {"name", "fam", "base", "src", "desc", "cx", "bs"}
    free = {**{n: free0 | {"sq", "rk"} for n in F6A}, **{n: free0 | {"lv"} for n in F6B}, **{n: free0 | {"cz"} for n in F6C}}
    for n in NODES:
        x = ALLP[SRC[n]]
        assert all(getattr(ALLP[n], f.name) == getattr(x, f.name) for f in fields(ALLP[n]) if f.name not in free[n] and hasattr(x, f.name)), n         # меняется только то, что названо в карточке
        assert ALLP[n].o("top") == 3 and ALLP[n].wm == "S50" and ALLP[n].e5 == (100, 0.5) and ALLP[n].ch == 126
    assert [(ALLP[n].sq, ALLP[n].lv, ALLP[n].cz) for n in NODES] == [(1, 0, 0), (2, 0, 0), (0, 50, 0), (0, 67, 0), (0, 0, 20), (0, 0, 20)] and twin(F6B[0]).endswith("+exd") and ALLP[twin(F6C[1])].cz == 20


N, DAYS = 320, np.datetime64("2019-01-01") + np.arange(320)


def test_std_and_return_known_answer_and_ratio_scores_edge_cases():
    c, days = np.array([100.0, 101.0, 103.0, 102.0, 104.0]), np.arange(5)
    rets = [103 / 101 - 1, 102 / 103 - 1, 104 / 102 - 1]                                                         # последние три доходности по сессию 4 (строго раньше f = 5)
    assert abs(S36.std_at(days, c, 5, 3) - statistics.stdev(rets)) < 1e-12 and abs(S36.ret_at(days, c, 5, 3) - (104 / 101 - 1)) < 1e-12
    assert np.isnan(S36.std_at(days, c, 3, 3)) and np.isnan(S36.ret_at(days, c, 3, 3)) and not np.isnan(S36.std_at(days, c, 4, 3))      # на сессии 2 — только 2 доходности из трёх
    r = S36.ratio_scores(NS(bars={"D": {D.TICKERS[0]: mkbars(np.full(N, 100.0), day=DAYS), D.TICKERS[1]: mkbars(100 * 1.001 ** np.arange(N), day=DAYS)}}), DAYS[300])
    assert np.isneginf(r[0]) and np.isneginf(r[2:]).all() and S36.std_at(days, np.full(5, 100.0), 5, 3) == 0.0   # нулевой разброс и отсутствие бумаги — показателя нет


def series17(seed=3):
    """Шесть бумаг со случайными блужданиями разной доходности и разброса; у бумаги 1 в последний день скачок +40 % (текущая сессия f — в расчёт не входит); остальные бумаги — без баров."""
    r = np.random.default_rng(seed)
    out = []
    for j in range(6):
        c = 100 * np.exp(np.cumsum(0.0004 * (j - 2) + 0.004 * (1 + j % 3) * r.normal(size=N) + 0.0006 * np.sin(np.arange(N) / (20 + 7 * j))))
        out.append(c)
    out[1][-1] *= 1.4
    return out


def ratio_market():
    return NS(bars={"D": {t: mkbars(c, day=DAYS) for t, c in zip(D.TICKERS, series17())}})


def naive_ratio(mk, f):
    """Независимый расчёт: доходность за 63 сессии / `statistics.stdev` 126 дневных доходностей по сессию строго раньше f; нет истории — −inf."""
    out = np.full(NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i = max(k for k in range(len(b.c)) if b.days[k] < f)
        if i >= 126:
            out[j] = (b.c[i] / b.c[i - 63] - 1) / statistics.stdev([b.c[k] / b.c[k - 1] - 1 for k in range(i - 125, i + 1)])
    return out


def naive_places(a, b):
    """Среднее перцентильных мест (число меньших + (равных − 1) / 2) / (n − 1) среди бумаг с обоими конечными значениями."""
    ok = [j for j in range(NT) if np.isfinite(a[j]) and np.isfinite(b[j])]
    place = lambda v, j: (sum(v[k] < v[j] for k in ok) + (sum(v[k] == v[j] for k in ok) - 1) / 2) / (len(ok) - 1)      # noqa: E731
    out = np.full(NT, -np.inf)
    for j in ok:
        out[j] = (place(a, j) + place(b, j)) / 2
    return out


def check_scores(fn=S36.scores36):
    """`sr126` — показатель; `sq126` — среднее мест `hh126` и показателя; оба равны независимому расчёту на сессии f = последний день данных (скачок бумаги 1 в расчёт не входит)."""
    mk, f = ratio_market(), DAYS[N - 1]
    want = naive_ratio(mk, f)
    assert np.allclose(fn(mk, ALLP[F6A[1]], f), want) and np.isfinite(want[:6]).all() and np.isneginf(want[6:]).all()
    assert np.allclose(fn(mk, ALLP[F6A[0]], f), naive_places(S24.hh_scores(mk, f, 126), want))


def test_sq126_sr126_known_answer_differ_from_ch126_and_mutants_are_caught(monkeypatch):
    check_scores()
    mk, f = ratio_market(), DAYS[N - 1]
    hh, ratio = S24.hh_scores(mk, f, 126), naive_ratio(mk, f)
    order = lambda s: tuple(np.argsort(-s[:6], kind="stable"))                                                    # noqa: E731
    assert len({order(hh), order(ratio), order(naive_places(hh, ratio))}) == 3                                    # на этих данных ранги различаются, иначе мутанты не видны
    assert not np.allclose(S25.scores25(mk, ALLP[F6A[0]], f), S25.scores25(mk, replace(ALLP[F6A[0]], sq=0), f)) and np.allclose(S25.scores25(mk, ALLP[F6A[1]], f), ratio)
    real, real_mp = S36.std_at, S20.mean_places
    with monkeypatch.context() as m:
        m.setattr(S36, "std_at", lambda days, c, f_, w=126: real(days, c, f_ + np.timedelta64(1, "D"), w))        # мутация: разброс с текущей сессией (заглядывание)
        assert caught(check_scores)
    with monkeypatch.context() as m:
        m.setattr(S36.S20, "mean_places", lambda a, b: real_mp(a, a))                                   # мутация: sq126 равен рангу hh126 (второе слагаемое потеряно)
        assert caught(check_scores)


def lv_market(shock=True):
    """Шесть бумаг: доходности чередуются ±s_j, s_j = 0,004 (j + 1); разброс за 126 сессий = s_j √(126 / 125); у бумаги 2 в последний день скачок +30 %."""
    out = {}
    for j in range(6):
        c = 100 * np.cumprod(1 + 0.004 * (j + 1) * (-1.0) ** np.arange(N))
        out[D.TICKERS[j]] = mkbars(c * np.r_[np.ones(N - 1), 1.3 if (shock and j == 2) else 1.0], day=DAYS)
    return NS(bars={"D": out})


def check_lv(fn=S36.lv_ok):
    """Квантиль 0,5 из шести разбросов (0,004 … 0,024) — между третьим и четвёртым: допущены три спокойные; квантиль 0,67 — между четвёртым и пятым: допущены четыре; бумаги без баров — нет."""
    mk, f = lv_market(), DAYS[N - 1]
    assert list(np.flatnonzero(fn(mk, f, 0.5))) == [0, 1, 2] and list(np.flatnonzero(fn(mk, f, 0.67))) == [0, 1, 2, 3] and not fn(mk, f, 0.5)[6:].any()
    assert not fn(NS(bars={"D": {}}), f, 0.5).any()


def test_lv_ok_known_answer_quantile_and_mutants_are_caught(monkeypatch):
    check_lv()
    mk, f = lv_market(), DAYS[N - 1]
    s = S36.per_ticker(mk, f, S36.std_at)
    assert np.allclose(s[:6], 0.004 * np.arange(1, 7) * np.sqrt(126 / 125)) and abs(np.quantile(s[:6], 0.5) - (s[2] + s[3]) / 2) < 1e-15
    with monkeypatch.context() as m:
        m.setattr(S36, "lv_ok", lambda mk_, f_, q: np.isfinite(S36.per_ticker(mk_, f_, S36.std_at)))             # мутация: допускается бумага с разбросом выше квантили
        assert caught(check_lv, S36.lv_ok)
    with monkeypatch.context() as m:
        real = S36.std_at
        m.setattr(S36, "std_at", lambda days, c, f_, w=126: real(days, c, f_ + np.timedelta64(1, "D"), w))        # мутация: квантиль (и разбросы) с текущей сессией
        assert caught(check_lv)


def test_lv_points_only_remove_candidates_places_are_not_replaced_and_empty_share_grows():
    mk = market17()
    pt, base = ALLP[F6B[0]], replace(ALLP[F6B[0]], lv=0)
    (_, firsts, order, ok), (_, _, order0, ok0) = S25.review25(mk, pt), S25.review25(mk, base)
    assert np.array_equal(order, order0) and (ok <= ok0).all() and (ok != ok0).any()                              # ранг тот же, допуск уже; место не передаётся следующей
    for i, f in enumerate(firsts):
        assert np.array_equal(ok[i], ok0[i] & S36.lv_ok(mk, f, 0.5))


def test_true_range_calm_flags_calm_on_bars_and_ce_state_known_answers():
    tr = S36.true_range([15, 20], [14, 19], [14.5, 19.5])
    assert np.isnan(tr[0]) and tr[1] == 5.5                                                                       # разрыв: |20 − 14,5| больше h − l
    h, l, c = np.array([11, 11, 11, 13, 11, 11.0]), np.array([9, 9, 9, 7, 9, 9.0]), np.full(6, 10.0)             # TR: —, 2, 2, 6, 2, 2
    assert list(S36.calm_flags(h, l, c, 3)) == [False, False, False, False, True, True]                         # 6 > среднего (2, 2, 6); равенство — спокойная
    assert list(S36.calm_flags(c + 1, c - 1, c, 3)) == [False, False, False, True, True, True]
    assert list(S36.calm_on_bars(np.array([1, 2, 2, 3, 4]), np.array([1, 2, 3]), [False, True, False])) == [False, False, False, True, False]   # сессия d — по d − 1
    assert list(S36.first_bar_mask(np.array([1, 1, 2, 3, 3]))) == [True, False, True, True, False]
    enter, hold, held0 = (np.array(x, bool).reshape(-1, 1) for x in ([0, 1, 0, 0, 1, 0], [1, 1, 1, 0, 1, 1], [1, 1, 1, 1, 1, 0]))
    assert list(S36.ce_held(held0, enter, hold)[:, 0]) == [0, 1, 1, 0, 1, 0]                                      # вход по условию, удержание, выход по основе, потеря места
    enter, hold, held0 = (np.array(x, bool).reshape(-1, 1) for x in ([0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 1, 1]))
    assert list(S36.ce_held(held0, enter, hold)[:, 0]) == [0, 1, 0, 0, 0]                                         # бумага вернулась на место при длинном состоянии — входит только по условию входа


def naive_ce(mk, pt, grid_keys):
    """Независимый расчёт позиций `ce` по местам основы: на барах бумаги — первый бар сессии, сессия d − 1 спокойна (простой цикл по TR), условие входа основы; состояние ведётся циклом по барам."""
    held0 = held_grid25(mk, replace(pt, cz=0), {})[3]
    out = np.zeros_like(held0)
    for t, (band, chan) in S31.raw_states(mk, pt, {}).items():
        b, db, j = mk.bars[pt.tf][t], mk.bars["D"][t], D.TICKERS.index(t)
        assert np.array_equal(grid_keys[t], grid_keys["grid"])                                                    # у всех бумаг одни бары: сетка равна ключам
        tr = [None] + [max(db.h[k] - db.l[k], abs(db.h[k] - db.c[k - 1]), abs(db.l[k] - db.c[k - 1])) for k in range(1, len(db.c))]
        calm = [k >= 20 and tr[k] <= sum(tr[k - 19:k + 1]) / 20 for k in range(len(tr))]
        on = False
        for k in range(len(b.c)):
            prev = [i for i in range(len(db.days)) if db.days[i] < b.day[k]]
            ok = bool(prev) and calm[prev[-1]] and (k == 0 or b.day[k - 1] != b.day[k])
            entry = bool(band[k] and chan[k]) if pt.ag == "hDN" else bool(band[k] or chan[k])
            on = bool(held0[k, j] and (band[k] or chan[k])) if on else bool(held0[k, j] and entry and ok)
            out[k, j] = on
    return out


def test_ce_positions_equal_independent_calc_and_are_inside_the_places_of_the_base():
    mk = market17()
    for n in F6C:
        _, keys, grid, held, _ = held_grid25(mk, ALLP[n], {})
        assert np.array_equal(held, naive_ce(mk, ALLP[n], {**keys, "grid": grid}))
    pt = ALLP[F6C[0]]
    h1, h0 = held_grid25(mk, pt, {})[3], held_grid25(mk, replace(pt, cz=0), {})[3]
    assert (h1 <= h0).all() and (h1 != h0).any() and h1.any()                                                     # только внутри мест основы; правило что-то откладывает


def check_ce_inputs():
    """Два бара в день, 8 дней; TR дневных баров: —, 2, 2, 6, 2, 2, 2, 6, окно 3: спокойны дни 4, 5, 6 (равенство — спокойный), значит спокойны сессии 5, 6, 7 (по предыдущему дню; день 7 с TR 6 — не входит).
    Условие входа основы на барах 3 (сессия 1, не спокойная), 10 (первый бар сессии 5), 13 (второй бар сессии 6), 14 (первый бар сессии 7): вход — только на барах 10 и 14."""
    pt, t = replace(ALLP[F6C[0]], cz=3), D.TICKERS[0]
    days = np.datetime64("2020-01-06") + np.arange(8)
    on = np.zeros(16, bool)
    on[[3, 10, 13, 14]] = True
    b = mkbars(np.full(16, 10.0), day=np.repeat(days, 2))
    db = mkbars(np.full(8, 10.0), h=np.array([11, 11, 11, 13, 11, 11, 11, 13.0]), l=np.array([9, 9, 9, 7, 9, 9, 9, 7.0]), day=days)
    mk, keys = NS(bars={pt.tf: {t: b}, "D": {t: db}}), {t: S12.bar_keys(b)}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(S31, "raw_states", lambda mk_, pt_, cache=None: {t: (on, on)})
        enter, hold = S36.ce_inputs(mk, pt, [t], keys, keys[t], {})
    assert list(np.flatnonzero(enter[:, 0])) == [10, 14] and list(np.flatnonzero(hold[:, 0])) == [3, 10, 13, 14]


def test_ce_inputs_known_answer_first_bar_and_previous_session_range_and_mutants_are_caught(monkeypatch):
    check_ce_inputs()
    real_calm, real_on = S36.calm_flags, S36.calm_on_bars
    for name, bad in (("first_bar_mask", lambda day: np.ones(len(day), bool)),                                    # мутация: вход внутри сессии
                      ("calm_flags", lambda h, l, c, w=20: real_calm(h, l, c, w) ^ (np.arange(len(c)) >= w)),    # мутация: вход после дня с диапазоном выше среднего
                      ("calm_on_bars", lambda bd, d, s: real_on(np.asarray(bd) + np.timedelta64(1, "D"), d, s))):   # мутация: диапазон текущей сессии
        with monkeypatch.context() as m:
            m.setattr(S36, name, bad)
            assert caught(check_ce_inputs), name


def test_ce_entry_multiplier_is_fixed_at_the_actual_entry_bar():
    mk, pt = market17(idx=np.r_[np.linspace(100, 160, 250), np.linspace(160, 90, 250)]), ALLP[F6C[0]]
    tk, _, _, held, mul = held_grid25(mk, pt, {})
    wants = set()
    for t in tk:
        j, fl = D.TICKERS.index(t), S12.flag_of(mk, pt, 100, t)
        for a in np.flatnonzero(held[:, j] & ~np.r_[False, held[:-1, j]]):
            b = a + int(np.argmin(held[a:, j])) if not held[a:, j].all() else len(held)
            wants.add(1.0 if fl[a] > 0 else 0.5)
            assert (mul[a:b, j] == (1.0 if fl[a] > 0 else 0.5)).all()
    assert wants == {0.5, 1.0}                                                                                    # на этом рынке есть входы и при индексе выше, и ниже средней


def check_differs(rule_off=None):
    """Каждое правило круга 36 меняет набор дней в позиции против своей основы на синтетическом рынке; позиции не больше 3 бумаг; плеча нет."""
    mk = market17()
    for n in NODES:
        pt = ALLP[n] if rule_off is None else rule_off(ALLP[n])
        base = R13.wides_on(mk, ALLP[SRC[n]], {})[0]
        wc, _ = R13.wides_on(mk, pt, {})
        assert ((np.abs(wc.P) > 0) != (np.abs(base.P) > 0)).any(), n
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, pt, {}) <= 3, n


def test_every_circle36_rule_changes_the_set_of_days_has_no_leverage_and_base_mutant_is_caught():
    check_differs()
    assert caught(check_differs, rule_off=lambda p: replace(p, sq=0, lv=0, cz=0))                                 # мутация: точки считаются как основа
    with pytest.raises(AssertionError, match="плечо"):                                                            # утверждение о плече срабатывает на весах больше 1
        S12.check_leverage(np.full((3, NT), 2.0))


OLD_LINES = 2388                                                              # заголовок и 2387 строк реестра в коммите 9461bcd7a
SHA_OLD = "055e77d2b9c93bf92fa607a5f53a5334487a3828b557930e40227a56cefab43e"        # sha256 заголовка и прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2387_rows_are_those_of_commit_9461bcd7a_and_circle36_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "9461bcd7a:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d36 = R36.split36(R.read_reestr_all())
    if not len(d36):
        pytest.skip("круг 36 не посчитан")
    assert list(d36["name"]) == [p.name for p in G36.krug36()] and list(d36["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d36) + 1))
    assert d36[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d36["krug"] == 36).all()
    assert set(d36["fam"]) == set(G36.FAMILY_RU36) | {f + "0" for f in G36.FAMILY_RU36} and (d36["strat"] == "S4").all()


def test_check36_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d36 = R36.split36(df)
    if not len(d36):
        pytest.skip("круг 36 не посчитан")
    assert C36.check36(df) == [] and C36.check_reestr36(d_prev, d36) == []
    k = d36.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C36.check_reestr36(d_prev, k)                                                            # мутант: K не по соседям
    assert C36.check_reestr36(d_prev, d36.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d36.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C36.check_reestr36(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d36.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C36.check_reestr36(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_and_rule_stats_are_stored(monkeypatch):
    st = DOC36.load_json(R36.VOL36)
    if not st:
        pytest.skip("круг 36 не посчитан")
    pts = G36.krug36()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= 0.5 + 1e-9 and v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["compose_x"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]])
    assert all(st[n]["ce_runs"] > 0 and st[n]["ce_delay"] >= 0 and 0 <= st[n]["ce_cancel"] <= 1 for n in F6C) and C36.check_stats36(pts) == []
    for key, val in (("ce_runs", 0), ("ce_cancel", 1.5), ("wsum", 1.2)):                              # мутанты статистики (нет заходов, доля вне [0; 1], сумма весов 1,2 — плечо) обязаны считаться ошибкой проверкой
        monkeypatch.setattr(DOC36, "load_json", lambda p, key=key, val=val: {n: {**v, key: val} if n == F6C[0] else v for n, v in st.items()})
        assert C36.check_stats36(pts), key


def test_run_krug36_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 36).any():
        pytest.skip("круг 36 не посчитан")
    with pytest.raises(SystemExit):
        C36.cmd_run36()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle36_days_differ_from_the_source_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 36).any():
        pytest.skip("круг 36 не посчитан")
    names = DOC36.own_names(df)
    for n in NODES:
        ref, pt = (D27C.ticker_days(DOC36.series_path(x, names)).index for x in (SRC[n], n))
        assert (~pt.isin(ref)).any() or (~ref.isin(pt)).any(), n                                     # набор бумаго-дней в позиции отличается от основы


def synth_nodes(rows, wr_x):
    return pd.DataFrame([{"name": n, "fam": "F6A", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "sh1": h1, "sh2": h2, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "wr_x": wr_x, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, h1, h2, rt, wr) in enumerate(rows, 1)])


ROWS = [("x1", 0.01, 1.2, 1.1, 1.3, 20.0, 51.74), ("x2", 0.02, 1.2, 1.1, 1.3, 20.0, 51.85), ("x3", 0.03, 0.9, 1.1, 1.3, 20.0, 52.0), ("x4", 0.04, 1.2, 1.1, 1.3, 14.0, 52.0), ("x7", 0.045, 1.2, 0.8, 1.6, 20.0, 52.0),
        ("x5", 0.05, 1.0, 0.95, 1.05, 17.0, 51.9), ("x6", 0.09, 1.1, 1.0, 1.2, 18.0, 52.5)]


def check_select_conditions(monkeypatch, wr_x=51.88, want="x5"):
    """F6A (доля S4w 51,69; S4x — wr_x): x1 — доля к S4w +0,05; x2 — 51,85; x3 — Шарп ниже цели; x4 — доходность ниже цели; x7 — Шарп в первой половине 0,8; x5 и x6 — все условия. При доле S4x 51,88 берётся x5; при 51,70 — x2."""
    nr = synth_nodes(ROWS, wr_x)
    monkeypatch.setattr(DOC36, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC36.select36(pd.DataFrame({"krug": [36], "name": ["x1"]}), [])
    assert named == {"S4 из F6A": want} and set(none) == {"S4 из F6B", "S4 из F6C"}


def test_select36_requires_share_targets_and_sharpe_in_each_half_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        check_select_conditions(m, 51.70, "x2")
    for name, want in (("share_ok", "x5"), ("reach_targets", "x5"), ("halves_ok", "x5")):
        with monkeypatch.context() as m:
            m.setattr(DOC36, name, lambda rows: rows)                                                # мутация: условие не применяется
            assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC36, "gains", lambda nr: nr)                                                     # мутация: условие на долю к S4w не применяется
        assert caught(check_select_conditions, m, 51.70, "x2")
    assert [(s, f) for _, s, f, _ in DOC36.ROLES] == [("S4", f) for f in ("F6A", "F6B", "F6C")]


def test_select36_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 36).any():
        pytest.skip("круг 36 не посчитан")
    opened = V.opened_pairs(36)
    named, dropped, over, none = DOC36.select36(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC36.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC36.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G36.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert min(by.loc[n, "sharpe_h1"], by.loc[n, "sharpe_h2"]) >= tg["sharpe"]                    # Шарп не ниже цели в каждой половине
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC36.MIN_GAIN - 1e-9 and by.loc[n, "wr_t"] >= by.loc[S4X, "wr_t"] - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC36.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей все условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC36.conditions(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc36_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 36).any():
        pytest.skip("круг 36 не посчитан")
    text, inside = DOC36.DOC36.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC36.build(df)
    for part in ("общ.осн", "Шарп по годам", "Доля прибыльных дней по годам", "Δприб", "Шnext", "оборот", "<30", "Σвес%", "Ш/осн", "Ш/S4x", "нет у S4w", "нет у S4x", "вых/100", "сост=S4w", "сост≠S4x", "корр.",
                 "задержка", "отмен.", "пустых", "ддпорт", "S4w", "S4x", "Г81", "Г82", "Г83", "F6A01", "F6B01", "F6C01", "ср.бум"):
        assert part in text, part
    assert "Узлов по перечню 6" in text and "(текст — `cel/vyvody_krug36.md`" not in text
    assert DC36.year_share(pd.Series([1.0, -1.0, 2.0, 1.0], index=pd.MultiIndex.from_arrays([pd.to_datetime(["2015-01-05", "2015-01-06", "2016-01-05", "2016-01-06"]), list("AAAB")])), [2015, 2016, 2017]) == ["50.0", "100.0", "—"]
    assert DC36.ce_rows({"a": "F6C01"}, ["a"], {"a": {"ce_runs": 10, "ce_delay": 0.5, "ce_cancel": 0.1}}) == [["F6C01", "10", "0.50", "10.0"]] and DC36.ce_rows({"a": "x"}, ["a"], {}) == []


@pytest.mark.parametrize("s3,s4", [(S3H, n) for n in NODES] + [(S3F, F6A[1]), (S3_P20, F6B[1]), (S3_EO, F6C[1]), (HH126_S3, F6A[0]), (SX_S3, F6C[0]),
                                                                  (twin(S3H), twin(F6A[0])), (twin(S3F), twin(F6B[1])), (twin(HH126_S3), twin(F6C[0]))])
def test_gate_opens_circle36_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle36_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{F6C[0]}+x"), (S3H, F6B[0].replace("lv50", "lv55")), (S3H, F6A[0].replace("sq126", "sq127")), (F6A[0], F6A[0]), (S3H, F6C[0].replace("+ce+", "+cf+")), (S3H, S3F)):     # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и рядов с синтетическими открытиями: S4 (круга 36, затем прежних — `pool`) с S3h и двойник `exd` последней пары; точки — не из `vorota.csv`, со сверкой `tpy_k` (помощники теста круга 16)."""
    df = R.read_reestr_all()
    d36 = df[(df["krug"] == 36) & df["fam"].isin(G36.FAMILY_RU36)]
    pool = [*d36["name"], *df[(df["krug"] == 35) & df["fam"].isin(G35.FAMILY_RU35)]["name"], *df[(df["krug"] == 34) & df["fam"].isin(G34.FAMILY_RU34)]["name"], *df[(df["krug"] == 33) & df["fam"].isin(G33.FAMILY_RU33)]["name"]]
    if not len(d36):
        pytest.skip("круг 36 не посчитан")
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle36_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 36 (или прежнего круга) и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle36_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out.strip()
    assert out.endswith("OK") and f"открытий {rows[-1]['num']}" in out
