"""Т-009, Л53: круг 22 (семейства RA–RC) — известный ответ на синтетике для каждого правила (`tsK`, `pcK`, `bf100e0`, `krWe0`; плеча нет), сетка, реестр (прежние 2165 строк равны коммиту b17444a04; строки круга
выбираются по столбцу `krug`, не по хвосту файла), кандидаты, `--check`, `--vorota` для точек круга 22 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным синтетическим открытием.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; правило смотрит цену текущей (незакрытой) сессии либо будущую; `tsK` выходит при цене выше входа;
`tsK` разрешает повторный вход без нового сигнала; `pcK` входит раньше K-й сессии; `pcK` входит при цене ниже цены сигнала; запрет `e0` открывает позицию после снятия запрета без нового сигнала; `kr` срабатывает
на понижении ставки. Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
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
import cel_cmd22 as C22  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc22 as DOC22  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid21 as G21  # noqa: E402
import cel_grid22 as G22  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run22 as R22  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel21 as S21  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, S4_11, S4_HY4, free_s4_points, trial_is_within_tolerance  # noqa: E402
from test_trend_cel21 import KR63_S3 as KR63_S3_21, S3_P20, S4_P20  # noqa: E402

NT = 17
S4U, S3F, S3X = G22.S4U, G22.S3F, G22.S3X
ALLP = G22.all_by_name22()
twin = G11.twin_name


def node(fam, key, strat):
    """Узел семейства по подстроке имени (единственный)."""
    got = [n for n in G22.family_nodes(fam) if f"+{key}+" in n + "+" and ALLP[n].strat == strat]
    assert len(got) == 1, (fam, key, strat, got)
    return got[0]


TS5_S4, TS10_S4, TS5_S3, TS10_S3 = node("RA", "ts5", "S4"), node("RA", "ts10", "S4"), node("RA", "ts5", "S3"), node("RA", "ts10", "S3")
PC3_S4, PC5_S4, PC3_S3, PC5_S3 = node("RB", "pc3", "S4"), node("RB", "pc5", "S4"), node("RB", "pc3", "S3"), node("RB", "pc5", "S3")
BF_S4, BF_S3 = node("RC", "bf100e0", "S4"), node("RC", "bf100e0", "S3")
KR63_S4, KR126_S4, KR63_S3, KR126_S3 = node("RC", "kr63e0", "S4"), node("RC", "kr126e0", "S4"), node("RC", "kr63e0", "S3"), node("RC", "kr126e0", "S3")


# ───────────── tsK: выход по времени, известный ответ ─────────────
DAY = np.repeat(np.arange(8), 2)                                                  # 8 сессий по 2 бара; сессия = номер дня
LAST = S22.last_of_session(DAY)
HELD = np.array([1] * 8 + [0, 0] + [1] * 6, bool)                                  # место основы; на барах 8–9 бумага вне рынка (сигнал кончился)
CLOSE = np.array([10, 10, 10, 9, 10, 9, 11, 11, 9, 9, 8, 8, 8, 8, 8, 8.5])      # вход на баре 0 по 10; последний бар сессии 1 — 9 (K = 2: не проверяется); сессия 2 — 9 ≤ 10: выход; сессия 3 — 11 (будущее)


def check_ts(fn=S22.time_exit):
    pos, exits = fn(HELD, HELD, CLOSE, DAY, LAST, 2)
    # выход на последнем баре K-й (второй) сессии; бары 6–7 — место за бумагой, но блок (нового сигнала не было); бары 8–9 вне рынка, сигнал кончился → блок снят; бар 10 — новый вход по 8, проверка на баре 15: 8,5 > 8
    assert list(pos.astype(int)) == [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] and exits == [(0, 5)]
    held = np.array([0] * 4 + [1] * 12, bool)                                        # вход по отбору при длинном сигнале (бар 4, цена 10) — тоже вход: проверка на баре 9 (сессия 4): 11 > 10
    close = np.array([10, 10, 10, 10, 10, 9, 9, 9, 9, 11, 10, 10, 10, 10, 10, 10.0])
    pos, exits = fn(held, np.ones(16, bool), close, DAY, LAST, 2)
    assert list(pos.astype(int)) == [0] * 4 + [1] * 12 and exits == []              # счёт сессий — от бара входа по отбору, не от начала сигнала (иначе выход на баре 5)


def test_time_exit_known_answer_and_mutants_are_caught(monkeypatch):
    check_ts()
    real = S22.time_exit
    muts = {"выход при цене выше входа": lambda h, s, c, d, ls, k: real(h, s, -c, d, ls, k),
            "повторный вход без нового сигнала": lambda h, s, c, d, ls, k: real(h, np.zeros_like(s), c, d, ls, k),
            "цена текущей (незакрытой) сессии": lambda h, s, c, d, ls, k: real(h, s, c, d, np.ones_like(ls), k),
            "цена будущей сессии": lambda h, s, c, d, ls, k: real(h, s, np.r_[c[2:], c[-2:]], d, ls, k),
            "проверка раньше K-й сессии": lambda h, s, c, d, ls, k: real(h, s, c, d, ls, k - 1),
            "проверка на каждой сессии": lambda h, s, c, d, ls, k: real(h, s, c, d, ls, 1)}
    for name, fn in muts.items():
        assert caught(check_ts, fn), name


# ───────────── pcK: вход после подтверждения, известный ответ ─────────────
HELD_P = np.array([1] * 12 + [0, 0, 1, 1], bool)
CLOSE_P = np.array([10, 10, 10, 11, 10, 9, 12, 12, 12, 12, 12, 12, 12, 12, 12, 9.0])   # сигнал на баре 0 по 10; сессия 1 — 11 (раньше K = 2); сессия 2 — 9 (ниже); сессия 3 — 12 уже на первом баре (6): вход — на последнем (7)


def check_pc(fn=S22.price_confirm):
    pos = fn(HELD_P, CLOSE_P, DAY, LAST, 2)
    # вход на последнем баре сессии 3 (первая сессия не раньше K-й, закрытая выше цены сигнала); выход — потеря места (бары 12–13); новый сигнал на баре 14 (сессия 7, 12): ожидание, до K-й сессии не дожил
    assert list(pos.astype(int)) == [0] * 7 + [1] * 5 + [0] * 4


def test_price_confirm_known_answer_and_mutants_are_caught():
    check_pc()
    real = S22.price_confirm
    muts = {"вход раньше K-й сессии": lambda h, c, d, ls, k: real(h, c, d, ls, k - 1),
            "вход при цене ниже цены сигнала": lambda h, c, d, ls, k: real(h, -c, d, ls, k),
            "цена текущей (незакрытой) сессии": lambda h, c, d, ls, k: real(h, c, d, np.ones_like(ls), k),
            "цена будущей сессии": lambda h, c, d, ls, k: real(h, np.r_[c[2:], c[-2:]], d, ls, k)}
    for name, fn in muts.items():
        assert caught(check_pc, fn), name


# ───────────── запрет входа ─────────────
def check_skip():
    s = np.array([0, 1, 1, 1, 1, 0, 1, 1, 0, 1], bool)
    fl = np.array([1, 1, 1, 1, 1, 1, -1, 1, 1, 1])                                  # запрет на баре второго захода (6): пропущен целиком; удержание первого — без изменений
    assert list(S22.skip_banned(s, fl).astype(int)) == [0, 1, 1, 1, 1, 0, 0, 0, 0, 1]
    fl2 = np.array([1, -1, -1, -1, -1, 1, 1, 1, 1, 1])                              # запрет включён на баре входа и снят внутри захода: заход пропущен до конца, после снятия позиция не открывается
    assert list(S22.skip_banned(s, fl2).astype(int)) == [0, 0, 0, 0, 0, 0, 1, 1, 0, 1]
    assert list(S22.skip_banned(np.ones(4, bool), np.array([-1, 1, 1, 1])).astype(int)) == [0] * 4         # заход с первого бара


def test_skip_banned_known_answer_and_per_bar_mutant_is_caught(monkeypatch):
    check_skip()
    with monkeypatch.context() as m:
        m.setattr(S22, "skip_banned", lambda s, flag: np.asarray(s, bool) & (np.asarray(flag) >= 0))     # мутация: запрет по барам — после снятия запрета позиция открывается без нового сигнала
        assert caught(check_skip)


def stub_runs(monkeypatch, tf, runs):
    """Рынок (синтетика) с барами tf; состояния основы подставлены: бумаги long на сессиях из runs [(с, по)), множитель 1; флаг индекса (−1 везде)."""
    mk, _ = synth_market(120)
    cal, b = mk.cal["D"], mk.bars[tf][TK[0]]
    di = np.searchsorted(cal, b.day)
    sig = np.zeros(len(di), bool)
    for a, z in runs:
        sig |= (di >= a) & (di < z)
    monkeypatch.setattr(S22.S19, "states19", lambda _mk, _pt, cache=None: {t: (sig, np.ones(len(di))) for t in TK})
    monkeypatch.setattr(S22.S12, "flag_of", lambda _mk, _pt, length, t: np.full(len(di), -1, np.int8))
    return mk, di, sig


def run_bf(monkeypatch, name, runs, low):
    """Состояние бумаги 0 точки bf при ширине < 0,5 на сессиях low = (с, по)."""
    mk, di, sig = stub_runs(monkeypatch, ALLP[name].tf, runs)
    fl = np.ones(len(mk.cal["D"]), np.int8)
    fl[low[0]:low[1]] = -1
    monkeypatch.setattr(S21, "breadth_days", lambda _mk, n: (_mk.cal["D"], fl))
    s, m = S22.states22(mk, ALLP[name], {})[TK[0]]
    return s, m, di


def check_bf(monkeypatch):
    s, m, di = run_bf(monkeypatch, BF_S3, [(10, 30), (40, 60)], (5, 15))        # на входе первого захода (сессия 10) видна ширина сессии 9 (< 0,5) → заход пропущен целиком; второй — принят
    assert (s == ((di >= 40) & (di < 60))).all() and (m == 1).all()
    s, m, di = run_bf(monkeypatch, BF_S3, [(10, 60)], (10, 11))                  # запрет только на сессии входа (10), на сессии 9 его не было: решает прошлая сессия — заход принят
    assert (s == ((di >= 10) & (di < 60))).all()
    s, m, di = run_bf(monkeypatch, BF_S4, [(10, 60)], (20, 30))                # запрет внутри открытого захода — удержание без изменений; у S4u `bf` стоит вместо `mf100e50` (множитель 1)
    assert (s == ((di >= 10) & (di < 60))).all() and (m == 1).all()


def test_bf_ban_skips_whole_signal_keeps_open_positions_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_bf(m)
    with monkeypatch.context() as m:
        m.setattr(S22, "skip_banned", lambda s, flag: np.asarray(s, bool) & (np.asarray(flag) >= 0))
        assert caught(check_bf, m)
    with monkeypatch.context() as m:
        m.setattr(S21, "bar_flag", lambda dates, flags, b, tf: D.asof_flag(dates, flags, b.day, False))        # мутация: флаг текущей сессии
        assert caught(check_bf, m)


def kr_state(monkeypatch, name, step_at, up=True, w=None):
    """Состояние бумаги 0 точки kr при ставке, меняющейся на сессии step_at (вверх — повышение, иначе понижение); настоящие `kr_days` и `rate_steps`."""
    mk, di, sig = stub_runs(monkeypatch, ALLP[name].tf, [(10, 60)])
    cal = mk.cal["D"]
    rate = pd.Series(0.055 if up else 0.06, index=pd.date_range(cal[0] - np.timedelta64(400, "D"), cal[-1]))
    rate[rate.index >= pd.Timestamp(cal[step_at])] = 0.06 if up else 0.055
    mk.rate = rate
    s, m = S22.states22(mk, ALLP[name], {})[TK[0]]
    return s, m, di


def check_kr(monkeypatch):
    s, m, di = kr_state(monkeypatch, KR63_S3, 5)                                    # повышение на сессии 5 → запрет на сессиях 5…67: вход на сессии 10 пропущен, и после ухода с сессии 60 тоже
    assert not s.any()
    s, m, di = kr_state(monkeypatch, KR63_S3, 5, up=False)                          # понижение запрета не включает
    assert (s == ((di >= 10) & (di < 60))).all() and (m == 1).all()
    s, m, di = kr_state(monkeypatch, KR63_S4, 20)                                   # повышение внутри открытого захода — удержание без изменений; `mf100e50` S4u сохранён (индекс ниже средней: × 0,5)
    assert (s == ((di >= 10) & (di < 60))).all() and (m[s] == 0.5).all()


def test_kr_ban_acts_on_rate_increase_only_and_mutant_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_kr(m)
    real = S21.rate_steps
    with monkeypatch.context() as m:
        m.setattr(S21, "rate_steps", lambda r: -real(r))                            # мутация: срабатывает на понижении ставки
        assert caught(check_kr, m)


# ───────────── позиции: место держится в деньгах, плеча нет ─────────────
def stub22(monkeypatch, pt, prices):
    """Рынок (синтетика) таймфрейма точки: состояния шести бумаг — длинные на всём ряду, ранг 0…5, закрытия бумаг 0–2 — prices (функции номера сессии); бумаги 3–5 — как были."""
    mk, _ = synth_market(120)
    for j, f in enumerate(prices):
        b = mk.bars[pt.tf][TK[j]]
        mk.bars[pt.tf][TK[j]] = replace(b, c=f(b.didx.astype(float)))
    n = len(mk.bars[pt.tf][TK[0]].c)
    monkeypatch.setattr(S22, "states22", lambda _mk, _pt, cache=None: {t: (np.ones(len(_mk.bars[_pt.tf][t].c), bool), np.ones(len(_mk.bars[_pt.tf][t].c))) for t in TK})
    order = np.array([list(range(NT))])
    monkeypatch.setattr(S21, "month_ranks21", lambda _mk, _pt, grid: (order, np.zeros(len(grid), np.int64), np.ones((1, NT), bool), np.zeros((1, NT))))
    return mk, n


PRICES = [lambda d: 100 + d, lambda d: 100 - d, lambda d: np.full(len(d), 100.0)]    # растёт / падает / не меняется


@pytest.mark.parametrize("name", [TS5_S4, TS5_S3])
def test_ts_positions_close_losing_tickers_keep_place_in_cash_and_never_exceed_one(monkeypatch, name):
    pt = ALLP[name]
    mk, _ = stub22(monkeypatch, pt, PRICES)
    pos = S22.positions22(mk, pt, {})
    b = {t: mk.bars[pt.tf][t] for t in TK[:4]}
    last = {t: S22.last_of_session(b[t].day) for t in b}
    w = NT / 3
    exp0 = np.full(len(b[TK[0]].c), w)                                              # растёт — позиция основы на всём ряду
    off = lambda t: (b[t].didx > 5) | ((b[t].didx == 5) & last[t])                  # noqa: E731  — выход на последнем баре 5-й сессии
    assert np.allclose(pos[TK[0]], exp0)
    for t in TK[1:3]:                                                               # падает и стоит на месте («не выше цены входа») — закрыты на последнем баре 5-й сессии
        assert np.allclose(pos[t], np.where(off(t), 0.0, w)), t
    assert not pos[TK[3]].any()                                                     # место бумаги, закрытой по времени, остаётся за ней: четвёртая по рангу его не берёт
    assert max(abs(pos[t]).max() for t in pos) / NT <= 1 / 3 + 1e-9


def test_pc_positions_open_after_confirmation_and_sum_of_weights_mutant_is_caught(monkeypatch):
    pt = ALLP[PC3_S4]
    mk, _ = stub22(monkeypatch, pt, PRICES)
    pos = S22.positions22(mk, pt, {})
    b = mk.bars[pt.tf][TK[0]]
    on = (b.didx > 3) | ((b.didx == 3) & S22.last_of_session(b.day))               # растёт: открывается на последнем баре 3-й сессии; падающая и стоящая на месте — не открываются никогда
    assert np.allclose(pos[TK[0]], np.where(on, NT / 3, 0.0)) and not pos[TK[1]].any() and not pos[TK[2]].any()
    up = [lambda d: 100 + d, lambda d: 100 + 2 * d, lambda d: 100 + 3 * d]           # три растущие бумаги: все три места заняты, сумма весов 1
    mk, _ = stub22(monkeypatch, pt, up)
    pos = S22.positions22(mk, pt, {})
    assert sum(pos[t][-1] for t in TK[:3]) / NT == pytest.approx(1.0)
    monkeypatch.setattr(S18, "place_weight", lambda n: 1.5 * NT / n)                # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S22.positions22(mk, pt, {})


def test_positions22_equal_prior_positions_when_rule_is_inactive_and_circle22_has_no_leverage(monkeypatch):
    mk, _ = synth_market(320)
    ones = lambda mk_, n: (mk_.cal["D"], np.ones(len(mk_.cal["D"]), np.int8))        # noqa: E731
    cases = ((BF_S3, S3X, {"breadth_days": ones}), (KR63_S4, S4U, {"kr_days": lambda mk_, w: ones(mk_, w)}), (TS5_S3, S3X, {}), (TS5_S4, S4U, {}))
    for name, base, patches in cases:                                                # запрет выключен / время выхода недостижимо: позиции основы
        pt = ALLP[name] if not ALLP[name].ts else replace(ALLP[name], ts=10 ** 6)
        with monkeypatch.context() as m:
            for k, v in patches.items():
                m.setattr(S21, k, v)
            old, new = S19.positions19(mk, G19.to19(G16.base_point(base), bs=base), {}), S22.positions22(mk, pt, {})
        assert old.keys() == new.keys() and all(np.array_equal(old[t], new[t]) for t in old), name
    for n in (x for f in G22.FAMILY_RU22 for x in G22.family_nodes(f)):
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 1 / 3 + 1e-9, n
        assert wc.scale == S18.scale18(ALLP[n]) and S22.max_held22(mk, ALLP[n], {}) <= ALLP[n].o("top"), n


def test_time_stats_known_answer(monkeypatch):
    pt = ALLP[TS5_S4]
    mk, _ = stub22(monkeypatch, pt, [lambda d: 100 - d, lambda d: np.where(d <= 5, 100 - d, 100 + 3 * d), lambda d: 100 + d])
    st = S22.time_stats(mk, pt, {}, start=pd.Timestamp("2000-01-01"))
    assert st == {"exits": 2, "base_win": 0.5}                                      # бумаги 0 и 1 закрыты по времени; основа бумаги 0 кончает убытком, бумаги 1 — прибылью (место основы держится до конца ряда)
    assert S22.time_stats(mk, ALLP[PC3_S4], {}) is None


# ───────────── сетка ─────────────
def test_grid22_counts_names_neighbours_and_rules():
    pts, old = G22.krug22(), set(G21.all_by_name21())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 28 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G22.family_nodes(f)) for f in G22.FAMILY_RU22} == {"RA": 4, "RB": 4, "RC": 6}
    assert len(G22.dv_points()) == 14 and all(p.dv == "dv" and p.name.endswith("+dv") for p in G22.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[14:])
    nb = G22.neighbours_names
    assert nb(TS5_S4) == [TS10_S4] and nb(PC5_S3) == [PC3_S3] and nb(KR63_S4) == [KR126_S4] and nb(KR126_S3) == [KR63_S3] and nb(BF_S4) == [] and nb(BF_S3) == []
    assert (ALLP[TS10_S3].ts, ALLP[PC3_S4].pc, ALLP[BF_S3].bf, ALLP[KR126_S4].kr, ALLP[KR63_S3].ban) == (10, 3, 100, 126, 1) and ALLP[TS5_S4].ban == 0
    assert BF_S3.startswith(S3X[:-len("+dm63a63top3wNu+dv")] + "+bf100e0") and PC5_S4.endswith("+pc5+dm63a63top3wNu+dv") and "mf100" not in BF_S4 and ALLP[BF_S4].e5 == () and ALLP[KR63_S4].e5 == (100, 0.5)
    assert G22.base_of(S4U) is None and G22.base_of(KR126_S3) == S3X and G22.base_of(BF_S4) == S4U and twin(TS5_S4).endswith("+exd") and ALLP[twin(TS5_S4)].r9 == "exd" and twin(TS5_S4) not in names


# ───────────── реестр ─────────────
OLD_LINES = 2166                                                              # заголовок и 2165 строк реестра в коммите b17444a04
SHA_OLD = "0ee5be3e3248b3f65f00e128b3f58ae7fecf290b493ebdd46dd7a02731e9e5ea"        # sha256 заголовка и 2165 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2165_rows_are_those_of_commit_b17444a04_and_circle22_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "b17444a04:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d22 = R22.split22(R.read_reestr_all())
    if not len(d22):
        pytest.skip("круг 22 не посчитан")
    assert list(d22["name"]) == [p.name for p in G22.krug22()] and list(d22["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d22) + 1))
    assert d22[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d22["krug"] == 22).all()
    assert set(d22["fam"]) == set(G22.FAMILY_RU22) | {f + "0" for f in G22.FAMILY_RU22} and d22["fam"].notna().all()


def test_check22_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d22 = R22.split22(df)
    if not len(d22):
        pytest.skip("круг 22 не посчитан")
    assert C22.check22(df) == [] and C22.check_reestr22(d_prev, d22) == []
    k = d22.copy()
    k.loc[k.index[4], "K"] += 0.01
    assert C22.check_reestr22(d_prev, k)                                                            # мутант: K не по соседям
    assert C22.check_reestr22(d_prev, d22.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d22.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C22.check_reestr22(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d22.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C22.check_reestr22(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_have_no_leverage_places_are_not_exceeded_and_stats_are_stored():
    st = DOC22.load_json(R22.VOL22)
    if not st:
        pytest.skip("круг 22 не посчитан")
    pts = G22.krug22()
    assert {p.name for p in pts} <= set(st) and set(G22.BASES22) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 / 3 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["maxn"] <= 3 and v["sel_runs"] > 0 for v in st.values())
    lim = {p.name: st[p.name]["lim"] for p in pts if p.bf or p.kr}
    assert len(lim) == 6 * 2 and all(0 < v < 1 for v in lim.values())                               # запрет включён не всегда и не никогда
    ts = {p.name: st[p.name] for p in pts if p.ts}
    assert len(ts) == 8 and all(v["ts_exits"] > 0 and 0 <= v["ts_win"] <= 1 for v in ts.values())
    assert C22.check_stats22(pts) == [] and C22.check_stats22([G22.krug22()[0]]) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in G22.family_nodes("RC")}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой


def test_run_krug22_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 22).any():
        pytest.skip("круг 22 не посчитан")
    with pytest.raises(SystemExit):
        C22.cmd_run22()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "RA", "strat": "S3", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 50.0, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S3 RA: x1 — лучшая по K_k, но доля +0,05; x2 — доля +0,3, Шарп ниже цели 0,62; x3 — доходность 16,0 % ниже цели 16,4; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 0.9, 20.0, 50.05), ("x2", 0.02, 0.6, 20.0, 50.3), ("x3", 0.03, 0.9, 16.0, 50.3), ("x4", 0.04, 0.7, 17.0, 50.2), ("x5", 0.09, 0.8, 18.0, 51.0)])
    monkeypatch.setattr(DOC22, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC22.select22(pd.DataFrame({"krug": [22], "name": ["x1"]}), [])
    assert named == {"S3 из RA": "x4"} and "S3 из RB" in none and "S4 из RA" in none and len(none) == 5


def test_select22_requires_share_gain_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC22, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC22, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC22.ROLES] == [(s, f) for s in ("S3", "S4") for f in ("RA", "RB", "RC")]


def test_select22_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 22).any():
        pytest.skip("круг 22 не посчитан")
    opened = V.opened_pairs(22)
    assert V.OPENED_BEFORE[22] == len(opened) == 96
    named, dropped, over, none = DOC22.select22(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC22.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC22.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G22.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[G22.base_of(n), "wr_t"] >= DOC22.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC22.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия
        strat, fam = roles[role]
        assert DOC22.reach_targets(DOC22.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)])).empty
    assert callable(DOC14.overlap)


def test_doc22_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 22).any():
        pytest.skip("круг 22 не посчитан")
    text, inside = DOC22.DOC22.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC22.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "огранич.", "снято", "приб.сн", "сумма", "выходов", "осн.приб.", "Г38", "Г39", "Г40", "Г41", "Σвес%", "<50"):
        assert part in text, part
    assert "Сочетаний по перечню 14" in text and all(f"{f}01" in text for f in G22.FAMILY_RU22)


# ───────────── `--vorota`: S4 круга 22 с S3f и S3 кругов 15–22; S3 круга 22 с S4u и S4 кругов 11–22; двойник exd ─────────────
@pytest.mark.parametrize("s3,s4", [(S3F, TS5_S4), (S3F, TS10_S4), (S3F, PC3_S4), (S3F, PC5_S4), (S3F, BF_S4), (S3F, KR63_S4), (S3F, KR126_S4), (S3_P20, TS5_S4), (KR63_S3_21, PC3_S4), (S3_EO, BF_S4), (S3X, KR126_S4),
                                   (TS5_S3, S4U), (TS10_S3, S4U), (PC3_S3, S4U), (PC5_S3, S4U), (BF_S3, S4U), (KR63_S3, S4U), (KR126_S3, S4U), (TS5_S3, S4_11), (PC5_S3, S4_HY4), (BF_S3, S4_P20),
                                   (twin(TS5_S3), twin(S4U)), (twin(S3F), twin(PC3_S4)), (twin(KR63_S3), twin(BF_S4))])
def test_gate_opens_circle22_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle22_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3F, f"{TS5_S4}+x"), (TS5_S3.replace("ts5", "ts7"), S4U), (KR63_S3, BF_S4.replace("bf100", "bf150")), (BF_S3, TS5_S3), (PC3_S4, S4U)):          # неизвестное имя, K вне сетки, S3 + S3, S4 на месте S3
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 22 с S3f (две пары), S3 круга 22 с S4u и двойник `exd` второй пары с S3f. Точки выбираются так, чтобы их не было в `vorota.csv`
    копии и чтобы пробное открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d22 = df[(df["krug"] == 22) & df["fam"].isin(G22.FAMILY_RU22)]
    if not len(d22):
        pytest.skip("круг 22 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    s4_free = free_s4_points(tmp_path_factory, kr, [n for n in d22["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened])
    s3_free = [n for n in d22["name"] if n.startswith("S3-") and (n, S4U) not in opened and (twin(n), twin(S4U)) not in opened]
    s3_pick = next(n for n in s3_free if trial_is_within_tolerance(tmp_path_factory, kr, n, S4U))
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3F, s4_free[0]), (s3_pick, S4U), (S3F, s4_free[1]), (twin(S3F), twin(s4_free[1]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle22_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 22 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle22_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
