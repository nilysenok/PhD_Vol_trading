"""Т-009, Л44: круг 16 (семейства KA–KE) — известный ответ на синтетике для каждого нового правила (отбор с памятью `hyK`, пересмотр раз в квартал `qr`, отбор среди ликвидных `lqM`, вход на первом баре следующей
сессии `eo`, запрет выхода первые H сессий `mhH`; плеча нет), сетка, реестр (прежние 1887 строк равны коммиту 367183c4f), кандидаты (правило У6, сверка рядов), «из чего складывается доля прибыльных дней», `--check`,
`--vorota` для точек круга 16 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным синтетическим открытием, выбор лучшей пары `dv` при равной мере пары (меньше сумма мер стратегий).
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; `hyK` оставляет бумагу с рангом хуже K; `hyK` оставляет бумагу без условия абсолютного моментума;
квартальный пересмотр срабатывает каждый месяц; оборот считает текущую сессию; `lqM` берёт больше M бумаг; `eo` входит на баре сигнала; `eo` входит, когда состояние уже не длинное; `mhH` исполняет выход раньше
срока; `mhH` считает срок от неверного бара. Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
import shutil
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd16 as C16  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc16 as DOC16  # noqa: E402
import cel_doc16c as DC  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run16 as R16  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_svod3 as SV3  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel13 import ORDER, days_bd  # noqa: E402
from test_trend_cel14 import copy_dir, synth_wide  # noqa: E402

NT = 17
S4U, S4UX, S3F, S3X = G16.S4U, G16.S4UX, G16.S3F, G16.S3X
H4P = "S4-H4-p40-m3-L-f0"
S4_HY4 = f"{H4P}+mf100e50+uDN50+hy4+dm63a63top3wNu+dv"
S3_EO, S3_QR = "S3-H1-N50-MN-L-f0+eo+dm63a63top3wNu+dv", "S3-H1-N50-MN-L-f0+qr+dm63a63top3wNu+dv"


def pt_of(fam, base, **rule):
    return G16.make16(fam, base, **rule)


# ───────────── вход на первом баре следующей сессии: eo ─────────────
DAYS12 = np.repeat(np.datetime64("2020-01-06") + np.arange(3), 4)                               # три сессии по четыре бара; первые бары — 0, 4, 8
EO_CASES = [([0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]),       # сигнал на баре 2 — вход на баре 4 (первом баре следующей сессии), выход как у сигнала
            ([0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]),       # на первом баре следующей сессии состояние не длинное — вход отменён; следующий сигнал — вход на баре 8
            ([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])]       # сигнал на первом баре сессии — вход не на нём, а на первом баре следующей сессии


def check_eo():
    b = mkbars(np.full(12, 10.0), day=DAYS12)
    assert list(S16.first_bar_mask(b)) == [True, False, False, False] * 3
    for s, want in EO_CASES:
        assert list(S16.eo_state(b, np.array(s, float))) == want, s


def py_eo(s, first, at_signal=False, ignore_state=False):
    out, f, pend = np.zeros(len(s)), 0.0, False
    for t in range(len(s)):
        if f > 0:
            f, pend = (1.0 if s[t] > 0 else 0.0), False
        else:
            if first[t]:
                if pend and (s[t] > 0 or ignore_state):                                           # мутация (ignore_state): вход, когда состояние уже не длинное
                    f = 1.0
                pend = False
            if f == 0 and s[t] > 0:
                if at_signal:
                    f = 1.0                                                                       # мутация (at_signal): вход на баре сигнала
                else:
                    pend = True
        out[t] = f
    return out


def test_eo_known_answer_and_two_mutants_are_caught(monkeypatch):
    check_eo()
    monkeypatch.setattr(S16, "_eo_loop", lambda s, first: py_eo(s, first))
    check_eo()                                                                                    # чистая реализация на питоне совпадает с numba-версией
    for kw in ({"at_signal": True}, {"ignore_state": True}):
        monkeypatch.setattr(S16, "_eo_loop", lambda s, first, kw=kw: py_eo(s, first, **kw))
        assert caught(check_eo), kw


def band_market(monkeypatch, segs, n_days=160):
    """Рынок и полоса H4 бумаги 0: единицы на барах из segs ((с, по) включительно, номера баров H4; три бара на день); состояние полосы подставлено."""
    mk, _ = synth_market(n_days)
    nb = len(mk.bars["H4"][TK[0]].c)
    band = np.zeros(nb)
    for a, b in segs:
        band[a:b + 1] = 1.0
    monkeypatch.setattr(S16.R4, "states", lambda _mk, _pt, cache=None: {x: (band if x == TK[0] else np.zeros(nb)) for x in TK})
    return mk


def check_eo_pipeline(monkeypatch):
    mk = band_market(monkeypatch, [(151, 152), (181, 190)])                                       # день 50: сигнал на двух последних блоках; день 60: сигнал со второго блока до второго блока дня 63
    pt = replace(pt_of("KD", S4U, eo=True), dn=0, mf=(), e5=())
    s, _ = S16.bar_states16(mk, pt, {})[TK[0]]
    want = np.zeros(len(s), bool)
    want[183:191] = True                                                                          # день 61 (бары 183…) — первый бар следующей сессии; выход — на баре, где сигнал закончился (191)
    assert np.array_equal(s, want)                                                                # первый сигнал: на первом баре дня 51 (153) полоса не длинная — вход отменён


def test_eo_through_bar_states_enters_on_next_session_first_bar_and_mutants_are_caught(monkeypatch):
    check_eo_pipeline(monkeypatch)
    for kw in ({"at_signal": True}, {"ignore_state": True}):
        monkeypatch.setattr(S16, "_eo_loop", lambda s, first, kw=kw: py_eo(s, first, **kw))
        assert caught(lambda: check_eo_pipeline(monkeypatch)), kw


# ───────────── запрет выхода первые H сессий: mhH ─────────────
DAYS28 = np.repeat(np.datetime64("2020-01-06") + np.arange(7), 4)
S_MH = [0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0]
OUT_MH3 = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]


def check_mh():
    b = mkbars(np.full(28, 10.0), day=DAYS28)
    assert list(S16.mh_state(b, np.array(S_MH, float), 3)) == OUT_MH3                             # вход на баре 1 (сессия 0): выходы в сессиях 1 и 2 не исполняются, с сессии 3 — на первом баре без сигнала (12);
    #                                                                                               второй вход на баре 14 (сессия 3): срок — сессии 3…5, выход исполнен в сессии 6 (бар 24)
    assert list(S16.mh_state(b, np.array(S_MH, float), 1)) == [0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0]       # H = 1 — сигнал как есть (кроме выхода в сессии входа)


def py_mh(s, sess, h, early=False, stale=False):
    out, f, es, seen = np.zeros(len(s)), 0.0, 0, False
    for t in range(len(s)):
        if f > 0:
            if s[t] <= 0 and sess[t] - es >= (h - 1 if early else h):                             # мутация (early): выход раньше срока
                f = 0.0
        elif s[t] > 0:
            f = 1.0
            if not (stale and seen):                                                              # мутация (stale): срок считается от первого входа, а не от нынешнего
                es, seen = sess[t], True
        out[t] = f
    return out


def test_mh_known_answer_and_two_mutants_are_caught(monkeypatch):
    check_mh()
    sess = np.repeat(np.arange(7), 4)
    assert list(py_mh(np.array(S_MH, float), sess, 3)) == OUT_MH3                                  # чистая реализация на питоне совпадает
    for kw in ({"early": True}, {"stale": True}):
        monkeypatch.setattr(S16, "_mh_loop", lambda s, sess, h, kw=kw: py_mh(s, sess, h, **kw))
        assert caught(check_mh), kw


def check_mh_pipeline(monkeypatch):
    mk = band_market(monkeypatch, [(151, 152)])                                                   # вход на втором блоке дня 50
    pt = replace(pt_of("KE", S4U, mh=3), dn=0, mf=(), e5=())
    s, _ = S16.bar_states16(mk, pt, {})[TK[0]]
    want = np.zeros(len(s), bool)
    want[151:159] = True                                                                          # выход не исполняется в сессиях 50, 51, 52; на первом баре сессии 53 (159) — выход
    assert np.array_equal(s, want)


def test_mh_through_bar_states_counts_sessions_from_entry_and_mutant_is_caught(monkeypatch):
    check_mh_pipeline(monkeypatch)
    monkeypatch.setattr(S16, "_mh_loop", lambda s, sess, h: py_mh(s, sess, h, early=True))
    assert caught(lambda: check_mh_pipeline(monkeypatch))


# ───────────── отбор: память hyK, квартал qr, ликвидность lqM ─────────────
def vec(x):
    return np.r_[np.asarray(x, float), np.full(NT - len(x), -np.inf)]


def sel_market(n=300, v=(1, 1, 1, 1, 1, 1)):
    """Рынок отбора: шесть бумаг, закрытие 100, объём v[j] в день (оборот v[j] × 100); дни — рабочие с 06.01.2020."""
    days = days_bd(n)
    mk = types.SimpleNamespace(bars={"D": {t: types.SimpleNamespace(days=days, c=np.full(n, 100.0), v=np.full(n, float(v[j]))) for j, t in enumerate(D.TICKERS[:6])}}, cal={"D": days})
    return mk, days


def month_index(f):
    return int(np.asarray(f).astype("datetime64[M]").astype(np.int64))


def patch_scores(monkeypatch, table, ok=None, default=None):
    """Счёт ранга по месяцу первой сессии (table: {номер месяца от первого: вектор из шести}); условие абсолютного моментума — ok {номер месяца: булев вектор из шести} (по умолчанию — все проходят)."""
    first = {}

    def idx(f):
        m = month_index(f)
        first.setdefault("m0", m)
        return m - first["m0"]

    monkeypatch.setattr(SEL4, "mom_scores", lambda _mk, f, win: vec(table[max(k for k in table if k <= idx(f))]))              # счёт действует с месяца ключа до следующего ключа
    monkeypatch.setattr(SEL4, "abs_flags", lambda _mk, win: {})
    monkeypatch.setattr(SEL4, "abs_pass", lambda _mk, f, flags: np.r_[np.asarray((ok or {}).get(idx(f), [True] * 6), bool), np.zeros(NT - 6, bool)])


# месяц 0: ранги T0 > T1 > T2 > …; месяц 1 и далее: T3 (ранг 0), T0, T4, T2 (ранг 3), T1 (ранг 4), T5
HY_TABLE = {0: [6, 5, 4, 3, 2, 1], 1: [5, 2, 3, 6, 4, 1]}


def check_hy(monkeypatch, strat="S4", k=4, ok2=True):
    mk, days = sel_market()
    patch_scores(monkeypatch, HY_TABLE, ok={1: [True, True, ok2, True, True, True]})
    pt = pt_of("KA", S4U if strat == "S4" else S3F, hy=k)
    keys, firsts, order, ok = S16.review16(mk, pt)
    if strat == "S3":
        got = [set(np.flatnonzero(m)) for m in (S16.select_s3(mk, pt)[int(x)] for x in keys[:3])]
    else:
        got = [set(order[i, :3][order[i, :3] >= 0]) & set(np.flatnonzero(ok[i])) for i in range(3)]
    assert got[0] == {0, 1, 2}                                                                     # месяц 0: три сильнейших
    if k == 4 and ok2:
        assert set(order[1, :3]) == {0, 2, 3} and set(order[2, :3]) == {0, 2, 3}                    # память: T2 (ранг 3 < 4) остаётся, T4 (ранг 2) не заходит; T1 (ранг 4) уходит; T3 занимает свободное место
        assert got[1] == got[2] == {0, 2, 3}
    elif k == 4:
        assert set(order[1, :3]) == {0, 3, 4} and got[1] == {0, 3, 4}                               # T2 не проходит условие — не остаётся; места — лучшие по рангу
    else:
        assert set(order[1, :3]) == {0, 3, 4}                                                       # K = 3 — основа: три сильнейших


def py_hy(order, ok, prev, n, k, no_limit=False, no_ok=False):
    rank = {j: r for r, j in enumerate(order)}
    kept = [j for j in sorted(prev, key=lambda x: rank.get(x, len(order))) if j in rank and (no_limit or rank[j] < k) and (no_ok or ok[j])][:n]        # мутации: ранг хуже K / без условия
    places = kept + [j for j in order if j not in kept][:n - len(kept)]
    return places, [j for j in places if ok[j]]


@pytest.mark.parametrize("strat", ["S4", "S3"])
def test_hy_known_answer_k3_equals_base_and_mutants_are_caught(monkeypatch, strat):
    check_hy(monkeypatch, strat)
    monkeypatch.undo()
    check_hy(monkeypatch, strat, ok2=False)
    monkeypatch.undo()
    check_hy(monkeypatch, strat, k=3)
    monkeypatch.undo()
    monkeypatch.setattr(S16, "hy_pick", py_hy)
    check_hy(monkeypatch, strat)                                                                   # чистая реализация на питоне совпадает
    monkeypatch.undo()
    for kw, ok2 in (({"no_limit": True}, True), ({"no_ok": True}, False)):
        monkeypatch.setattr(S16, "hy_pick", lambda o, ok, prev, n, k, kw=kw: py_hy(o, ok, prev, n, k, **kw))
        assert caught(lambda: check_hy(monkeypatch, strat, ok2=ok2)), kw
        monkeypatch.undo()


def test_hy_pick_pure_known_answers():
    order, ok = [5, 2, 7, 1, 3, 0], np.ones(8, bool)
    assert S16.hy_pick(order, ok, [2, 1, 3], 3, 4) == ([2, 1, 5], [2, 1, 5])                       # 3 — ранг 4, не хуже 4 не выполнено; места: 2, 1 и лучший из остальных (5)
    assert S16.hy_pick(order, ok, [2, 1, 3], 3, 5)[0] == [2, 1, 3]                                 # K = 5: бумага 3 (ранг 4) остаётся
    assert set(S16.hy_pick(order, ok, [2, 1, 3], 3, 3)[0]) == {5, 2, 7}                            # K = 3 — те же три бумаги, что у основы
    ok2 = ok.copy()
    ok2[1] = False
    assert S16.hy_pick(order, ok2, [2, 1, 3], 3, 4) == ([2, 5, 7], [2, 5, 7])                      # бумага 1 не проходит условие — не остаётся
    assert S16.hy_pick(order, ok, [], 3, 4)[0] == [5, 2, 7] and S16.hy_pick([], ok, [2], 3, 4) == ([], [])


CYCLE = {i: list(np.roll([6, 5, 4, 3, 2, 1], i)) for i in range(15)}                              # каждый месяц другая тройка сильнейших


def check_quarter():
    mk, days = sel_market()
    pt = pt_of("KB", S3F, qr=True)
    keys, firsts, order, ok = S16.review16(mk, pt)
    assert [str(x) for x in firsts] == ["2020-01-06", "2020-04-01", "2020-07-01", "2020-10-01", "2021-01-01"]         # первые сессии кварталов
    sel = S16.select_s3(mk, pt)
    assert len(sel) == 5 and set(np.flatnonzero(sel[int(keys[0])])) == {0, 1, 2} and set(np.flatnonzero(sel[int(keys[1])])) == {3, 4, 5}      # I квартал — счёт месяца 0, II — месяца 3
    b = types.SimpleNamespace(day=days[(days >= np.datetime64("2020-01-06")) & (days < np.datetime64("2020-04-01"))])
    assert S16.bar_mask16(b, sel, 0, "Q").all() and not S16.bar_mask16(b, sel, 3, "Q").any()        # внутри квартала отбор не меняется (хотя счёт меняется каждый месяц)


def test_quarter_review_known_answer_and_monthly_mutant_is_caught(monkeypatch):
    patch_scores(monkeypatch, CYCLE)
    check_quarter()
    monkeypatch.setattr(S16, "period_key16", lambda days, per: SEL4.period_key(days, "M"))        # мутация: квартальный пересмотр срабатывает каждый месяц
    assert caught(check_quarter)


def test_period_keys_quarter_and_month_and_monthly_review_has_fifteen_periods(monkeypatch):
    patch_scores(monkeypatch, CYCLE)
    mk, days = sel_market()
    assert len(S16.select_s3(mk, replace(pt_of("KA", S3F, hy=4), hy=0))) == len(np.unique(days.astype("datetime64[M]")))        # месячный пересмотр: по периоду на календарный месяц
    assert S16.period_key16(np.array(["2020-03-31", "2020-04-01", "2020-12-31", "2021-01-01"], "datetime64[D]"), "Q").tolist() == [200, 201, 203, 204]


def check_turnover(monkeypatch):
    n = 330
    days = days_bd(n)
    v = np.arange(1, n + 1, dtype=float)
    mk = types.SimpleNamespace(bars={"D": {D.TICKERS[0]: types.SimpleNamespace(days=days, c=np.full(n, 2.0), v=v)}}, cal={"D": days})
    assert S16.turnover_median(mk, days[300])[0] == np.median(v[48:300] * 2.0)                      # окно — 252 сессии по прошлую (индекс 299): 48 … 299; текущая сессия (300) не входит
    assert S16.turnover_median(mk, days[100])[0] == np.median(v[0:100] * 2.0)                       # история короче окна — окно усекается до имеющейся
    assert np.isneginf(S16.turnover_median(mk, days[0])[0]) and np.isneginf(S16.turnover_median(mk, days[300])[1])      # нет сессии / нет бумаги — минус бесконечность


def test_turnover_known_answer_and_current_session_mutant_is_caught(monkeypatch):
    check_turnover(monkeypatch)
    monkeypatch.setattr(SEL4, "before", lambda d, f: int(np.searchsorted(d, f, side="right")) - 1)    # мутация: оборот считает текущую сессию
    assert caught(lambda: check_turnover(monkeypatch))


def test_turnover_requires_volume_and_vtbr_units_follow_the_dividend_unit_fix(monkeypatch):
    n = 20
    days = days_bd(n, "2020-01-06")
    bars = lambda t, v: types.SimpleNamespace(days=days, c=np.full(n, 1.0), v=v)                 # noqa: E731
    mk = types.SimpleNamespace(bars={"D": {"AFLT": bars("AFLT", None)}}, cal={"D": days})
    with pytest.raises(ValueError):
        S16.turnover_median(mk, days[10])                                                         # нет объёма — ошибка, оборот не подменяется
    mk = types.SimpleNamespace(bars={"D": {"AFLT": bars("AFLT", np.full(n, 1e4)), "VTBR": bars("VTBR", np.full(n, 1e4))}}, cal={"D": days})
    t = S16.turnover_median(mk, days[10])
    assert t[D.TICKERS.index("AFLT")] == 1e4 and t[D.TICKERS.index("VTBR")] == 2.0                  # у VTBR до 15.07.2024 объём делится на 5000
    late = days_bd(n, "2024-08-01")
    mk2 = types.SimpleNamespace(bars={"D": {"VTBR": types.SimpleNamespace(days=late, c=np.full(n, 1.0), v=np.full(n, 1e4))}}, cal={"D": late})
    assert S16.turnover_median(mk2, late[10])[D.TICKERS.index("VTBR")] == 1e4                       # после даты события единицы те же
    monkeypatch.setattr(DIV, "UNIT_FIX", {})
    assert S16.turnover_median(mk, days[10])[D.TICKERS.index("VTBR")] == 1e4                        # без поправки — оборот завышен в 5000 раз (так считать нельзя)


def check_lq(monkeypatch):
    mk, days = sel_market(v=(5, 4, 3, 2, 1, 0.5))
    patch_scores(monkeypatch, {0: [3, 2, 1, 5, 4, 6]})                                              # без ограничения ранг: T5, T3, T4
    f = days[100]
    assert S16.liquid_mask(mk, f, 3).sum() == 3 and list(np.flatnonzero(S16.liquid_mask(mk, f, 3))) == [0, 1, 2]
    keys, firsts, order, ok = S16.review16(mk, pt_of("KC", S3F, lq=3))
    assert list(order[0, :3]) == [-1, -1, -1]                                                       # первая сессия: прошлых сессий нет — ликвидных нет
    assert list(order[8, :3]) == [0, 1, 2] and list(S16.review16(mk, replace(pt_of("KC", S3F, lq=3), lq=0))[2][8, :3]) == [5, 3, 4]       # ранг — только среди трёх самых ликвидных; без lq — по доходности


def test_lq_selects_only_among_m_most_liquid_and_mutant_with_more_than_m_is_caught(monkeypatch):
    check_lq(monkeypatch)
    monkeypatch.undo()
    real = SEL4.top_mask
    monkeypatch.setattr(SEL4, "top_mask", lambda score, n: real(score, n + 1))                      # мутация: lqM берёт больше M бумаг
    assert caught(lambda: check_lq(monkeypatch))


def test_selection_runs_count_entries_and_lengths(monkeypatch):
    patch_scores(monkeypatch, {0: [6, 5, 4, 3, 2, 1], 2: [1, 2, 3, 4, 5, 6], 4: [6, 5, 4, 3, 2, 1]})
    mk, days = sel_market()
    pt = replace(pt_of("KA", S3F, hy=4), hy=0)
    st = S16.selection_runs(mk, pt, start=pd.Timestamp("2020-01-01"))
    # месяцы 0–1: T0, T1, T2; месяцы 2–3: T3, T4, T5; месяцы 4…: T0, T1, T2 — у T0, T1, T2 по два захода (2 периода и все с четвёртого), у T3, T4, T5 по одному (2 периода): 9 заходов
    months = days.astype("datetime64[M]").astype(np.int64)
    cnt = np.bincount(months - months[0])                                                          # сессий в каждом месяце
    m = len(cnt)
    want_ses = 3 * (cnt[0] + cnt[1] + cnt[4:].sum()) + 3 * (cnt[2] + cnt[3])
    assert st["runs"] == 9 and st["per"] == pytest.approx(3 * m / 9) and st["ses"] == pytest.approx(want_ses / 9)
    late = S16.selection_runs(mk, pt, start=pd.Timestamp("2020-03-01"))                            # период оценки с марта: месяцы 0–1 не входят
    assert late["runs"] == 6 and late["per"] == pytest.approx((3 * (m - 4) + 3 * 2) / 6)


# ───────────── совпадение с основой без новых правил, плечо ─────────────
def test_plain_p16_equals_earlier_circles_code_and_leverage_is_checked_through_common_count():
    mk, _ = synth_market(320)
    for base, plain in ((S4U, replace(pt_of("KA", S4U, hy=4), hy=0)), (S3F, replace(pt_of("KA", S3F, hy=4), hy=0)), (S4U, pt_of("KA", S4U, hy=3)), (S3F, pt_of("KA", S3F, hy=3)),
                        (S4U, replace(pt_of("KC", S4U, lq=8), lq=17)), (S3X, replace(pt_of("KC", S3X, lq=8), lq=17))):
        ref = S15.positions15(mk, G16.base_point(base), {})
        new = S16.positions16(mk, plain, {})
        assert all(np.array_equal(new[t], ref[t]) for t in ref) and any((ref[t] > 0).any() for t in ref), (base, plain.name)       # без новых правил (или K = 3, M = 17) — прежний код круга 15
    for pt in (pt_of("KD", S4U, eo=True), pt_of("KE", S4U, mh=3), pt_of("KD", S3F, eo=True), pt_of("KE", S3F, mh=5), pt_of("KB", S4UX, qr=True), pt_of("KC", S3X, lq=8), pt_of("KA", S4UX, hy=5)):
        wc, _ = R13.wides_on(mk, pt, {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and (np.abs(wc.P) > 0).any(), pt.name                          # через общий счёт: плеча нет


def stub16(monkeypatch, seg):
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)

    def states(_mk, _pt, cache=None):
        out = {}
        for j, t in enumerate(TK):
            s = np.zeros(n, bool)
            for i, on in enumerate(seg):
                s[10 * i:10 * i + 10] = j in on
            out[t] = (s, np.ones(n))
        return out
    monkeypatch.setattr(S16, "bar_states16", states)
    monkeypatch.setattr(S16, "month_ranks16", lambda _mk, _pt, grid: (ORDER, np.zeros(len(grid), np.int64), np.ones((1, NT), bool), np.zeros((1, NT))))
    return mk


def test_positions16_three_places_and_leverage_assertion_with_mutant(monkeypatch):
    mk = stub16(monkeypatch, ([0, 1, 2],) * 3)
    pos = S16.positions16(mk, pt_of("KA", S4U, hy=4), {})
    assert np.allclose([pos[TK[j]][15] for j in range(3)], NT / 3) and all(pos[TK[j]][15] == 0 for j in (3, 4, 5))           # три места по рангу, вес 1/3, сумма весов 1
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: 1.5 * NT / np.maximum(k, 1))                                 # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S16.positions16(mk, pt_of("KA", S4U, hy=4), {})


# ───────────── сетка ─────────────
def test_grid16_counts_names_neighbours_and_rules():
    pts, allp = G16.krug16(), G16.all_by_name16()
    names, old = [p.name for p in pts], set(G15.all_by_name15())
    assert len(set(names)) == len(names) and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G16.family_nodes(f)) for f in G16.FAMILY_RU16} == {"KA": 12, "KB": 4, "KC": 12, "KD": 4, "KE": 4}
    dv = G16.dv_points()
    assert all(p.dv == "dv" and p.name.endswith("+dv") for p in dv) and len(dv) == 36 and len(pts) == 2 * len(dv)
    assert all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in allp for p in pts[len(dv):])
    nb = G16.neighbours_names
    hy = lambda b, k: b.replace("+dm63a63", f"+hy{k}+dm63a63")                                        # noqa: E731
    assert set(nb(S4_HY4)) == {S4U, hy(S4U, 5)} and set(nb(hy(S4U, 5))) == {S4_HY4, hy(S4U, 6)} and nb(hy(S4U, 6)) == [hy(S4U, 5)]          # K 3 (основа) — 4 — 5 — 6
    assert nb(S4U) == [] and nb(S3X) == []                                                            # основа — сосед узлов, но не узел круга 16
    assert nb(S3_QR) == [S3F] and nb(S3_EO) == [] and nb(hy(S3X, 4)) == [S3X, hy(S3X, 5)]
    lq = lambda b, m: b.replace("+dm63a63", f"+lq{m}+dm63a63")                                        # noqa: E731
    assert nb(lq(S4U, 8)) == [lq(S4U, 10)] and set(nb(lq(S4U, 12))) == {lq(S4U, 10), S4U} and set(nb(lq(S3F, 10))) == {lq(S3F, 8), lq(S3F, 12)}
    mh = lambda b, h: b.replace("+dm63a63", f"+mh{h}+dm63a63")                                        # noqa: E731
    assert nb(mh(S4U, 3)) == [mh(S4U, 5)] and nb(mh(S3F, 5)) == [mh(S3F, 3)] and mh(S3X, 3) not in allp and mh(S4UX, 3) not in allp          # KE — только S4u и S3f
    p = allp[S4_HY4]
    assert p.hy == 4 and p.bs == S4U and p.e5 == (100, 0.5) and p.dn == 50 and p.xe == "" and p.strat == "S4" and allp[S3_QR].qr and allp[S3_EO].eo and allp[mh(S3F, 5)].mh == 5 and allp[lq(S4UX, 10)].lq == 10
    assert allp[hy(S3X, 6)].xe == "xd" and allp[hy(S3X, 6)].strat == "S3" and G16.base_point(S4UX).xe == "xd" and G16.base_point(S3F).name == S3F
    t = G11.twin_name(S4_HY4)
    assert t.endswith("+exd") and allp[t].r9 == "exd" and t not in names


# ───────────── реестр ─────────────
OLD_LINES = 1888                                                              # заголовок и 1887 строк реестра в коммите 367183c4f
SHA_OLD = "7c31a2acc864dd687361af349acbfbd7108516d9a1c79c85e878f8aa66a4b080"       # sha256 заголовка и 1887 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_1887_rows_are_those_of_commit_367183c4f_and_circle16_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "367183c4f:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    df = R.read_reestr_all()
    d_prev, d16 = R16.split16(df)
    if not len(d16):
        pytest.skip("круг 16 не посчитан")
    assert list(d16["name"]) == [p.name for p in G16.krug16()] and list(d16["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d16) + 1))
    assert d16[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and set(d16["fam"]) >= set(G16.FAMILY_RU16) and (d16["krug"] == 16).all()
    assert set(d16["fam"]) - set(G16.FAMILY_RU16) == {f + "0" for f in G16.FAMILY_RU16}


def test_check16_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d16 = R16.split16(df)
    if not len(d16):
        pytest.skip("круг 16 не посчитан")
    assert C16.check16(df) == [] and C16.check_reestr16(d_prev, d16) == []
    k = d16.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C16.check_reestr16(d_prev, k)                                                            # мутант: K не по соседям
    assert C16.check_reestr16(d_prev, d16.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d16.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C16.check_reestr16(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d16.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C16.check_reestr16(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_are_without_leverage_and_selection_runs_are_stored_for_every_circle16_point():
    st = DOC16.load_json(R16.VOL16)
    if not st:
        pytest.skip("круг 16 не посчитан")
    assert set(p.name for p in G16.krug16()) <= set(st) and set(G16.BASES.values()) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["sel_runs"] > 0 for v in st.values())                    # проверка не пуста


def test_run_krug16_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 16).any():
        pytest.skip("круг 16 не посчитан")
    with pytest.raises(SystemExit):
        C16.cmd_run16()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и разбор доли прибыльных дней ─────────────
def test_select16_roles_are_admitted_better_than_base_not_opened_and_overlap_rule_replaces_candidate(monkeypatch, tmp_path):
    df = R.read_reestr_all()
    if not (df["krug"] == 16).any():
        pytest.skip("круг 16 не посчитан")
    opened = V.opened_pairs(16)
    assert V.OPENED_BEFORE[16] == len(opened)
    named, dropped, over, none = DOC16.select16(df, opened)
    by, allp = df.set_index("name"), G16.all_by_name16()
    assert set(named) <= {*(f"семейство {f}" for f in DOC16.FAMS), DOC16.S3_1, DOC16.S3_2} and len(set(named.values())) == len(named)
    assert all(by.loc[n, "admitted"] and by.loc[n, "wr_t"] > by.loc[allp[n].bs, "wr_t"] for n in named.values())            # допущена, доля прибыльных дней выше, чем у основы
    s4 = [v for k, v in named.items() if k.startswith("семейство")]
    assert not set(s4) & {p[1] for p in opened} and not set(named.get(DOC16.S3_1, ()) and [named[DOC16.S3_1]]) & {p[0] for p in opened}
    assert all(allp[n].strat == "S4" and allp[n].fam == k.split()[-1] for k, n in named.items() if k.startswith("семейство"))
    if DOC16.S3_1 in named and DOC16.S3_2 in named:
        assert allp[named[DOC16.S3_1]].fam != allp[named[DOC16.S3_2]].fam and allp[named[DOC16.S3_1]].strat == allp[named[DOC16.S3_2]].strat == "S3"      # две S3 — из разных семейств
    assert all(not (sh >= DOC14.OVERLAP and c >= DOC14.OVERLAP) for x, sh, c in filter(None, over.values()))
    role = next(r for r in named if r.startswith("семейство"))
    main = named[role]
    for n in set(df["name"]) | {x for p in opened for x in p}:                                                   # ряды-заглушки: сверка идёт по именам, а не по содержимому
        (tmp_path / n).mkdir()
        shutil.copy(R.CEL / S4U / "daily.parquet", tmp_path / n / "daily.parquet")
    name_of = lambda p: Path(p).parent.name                                                                      # noqa: E731
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    named2, dropped2, _, _ = DOC16.select16(df, opened, root=tmp_path)
    assert named2.get(role) != main and any(n == main and sh == 0.995 and c == 0.995 for n, _, _, sh, c in dropped2)        # доля ≥ 0,99 и корреляция ≥ 0,99 — следующий в семействе
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.5) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert DOC16.select16(df, opened, root=tmp_path)[0][role] == main                                            # одного показателя мало: нужны оба


def test_day_kinds_decompose_few_days_and_known_answer(tmp_path):
    g = np.where(np.arange(60) % 3 == 0, -0.01, 0.01)                                                           # дни 10…39 в позиции: индексы, кратные 3, убыточны
    p = synth_wide(tmp_path / "a.parquet", np.arange(10, 40), g)
    d = DC.decompose(p)
    assert d["n"] == 30 and d["cnt"] == [1, 1, 28] and d["tick"][0] == [30, int((g[10:40] > 0).sum())] and all(x == [0, 0] for x in d["tick"][1:])
    assert d["mean"] == pytest.approx(100 * (d["tick"][0][1] / 30) / NT)                                         # среднее по 17 бумагам: бумага без дней входит нулём
    assert DC.few_days(d) == (17, 16, d["tick"][0][1], 30)                                                        # все 17 бумаг с менее чем 50 днями; 16 — совсем без дней
    ids = {"x": "KA01"}
    days, prof, years, few, runs = DC.share_rows(ids, [("x", d, 49.9)], {"x": {"sel_runs": 7, "sel_ses": 61.0, "sel_per": 2.9}})
    assert few == [["KA01", 17, 16, DC.pct(d["tick"][0][1], 30)]] and runs == [["KA01", 7, "61", "2.9"]] and prof[0][-1] == "49.9" and days[0][:2] == ["KA01", 30]


def test_doc16_is_fresh_and_tables_are_not_wider_than_60_chars():
    df = R.read_reestr_all()
    if not (df["krug"] == 16).any():
        pytest.skip("круг 16 не посчитан")
    text, inside = DOC16.DOC16.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC16.build(df) and "Из чего складывается доля прибыльных дней" in text and "Заходы бумаг в отбор" in text and "с менее чем 50 днями" in text


# ───────────── `--vorota`: S4 круга 16 с S3f, S3 круга 16 с S4u и с S4 кругов 11–16, двойник exd ─────────────
S4_11 = f"{H4P}+mf100e+lm63top3wNu+dv"
S4_LQ = f"{H4P}+mf100e50+uDN50+xd+lq10+dm63a63top3wNu+dv"
S4_MH = f"{H4P}+mf100e50+uDN50+mh3+dm63a63top3wNu+dv"
S3_HYX = "S3-H1-N50-MN-L-f0+xd+hy5+dm63a63top3wNu+dv"


@pytest.mark.parametrize("s3,s4", [(S3F, S4_HY4), (S3F, S4_LQ), (S3_EO, S4U), (S3_QR, S4_11), (S3_HYX, S4_MH), (G11.twin_name(S3_EO), G11.twin_name(S4U)), (G11.twin_name(S3F), G11.twin_name(S4_HY4))])
def test_gate_opens_circle16_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет
    if s3.endswith("+dv"):
        bd = pd.read_csv(tmp_path / "vorota_bd.csv")
        assert len(bd) == 3 and set(bd["S3_base"]) == {s3[:-3]} and set(bd["S4_base"]) == {s4[:-3]}


def test_open_pair_refuses_unknown_circle16_name(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    with pytest.raises(SystemExit):
        V.open_pair(S3F, f"{S4_HY4}+x", **kw)
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+hy3+dm63a63top3wNu+dv", S4U, **kw)                          # K = 3 — не точка круга 16 (это основа)
    with pytest.raises(SystemExit):
        V.open_pair(S3_EO, "S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv", **kw)                           # пара S3 + S3 не открывается


# ───────────── лучшая пара dv при равной мере: меньше сумма мер двух стратегий ─────────────
def tie_pairs():
    names = [("a+exd", "b+exd", 0.10, 0.10, 0.10), ("c+dv", "d+dv", 0.30, 0.30, 0.20), ("e+dv", "f+dv", 0.30, 0.10, 0.30), ("g+dv", "h+dv", 0.30, 0.25, 0.30), ("i+dv", "j+dv", 0.31, 0.01, 0.31)]
    rows = [{"num": str(i + 1), "s3": a, "s4": b} for i, (a, b, *_) in enumerate(names)]
    kmap = {str(i + 1): {K.MAIN: {"mera_pair_k": str(m), "S3_mera_k": str(a3), "S4_mera_k": str(a4)}} for i, (_, _, m, a3, a4) in enumerate(names)}
    return rows, kmap


def check_tie(fn):
    rows, kmap = tie_pairs()
    assert fn(rows, kmap) == 3                                    # пары 2, 3, 4 равны по мере пары 0,30; сумма мер: 0,50 / 0,40 / 0,55 — берётся 3 (не первая по номеру)
    rows2, kmap2 = tie_pairs()
    kmap2["2"][K.MAIN].update(S3_mera_k="0.10", S4_mera_k="0.30")
    assert fn(rows2, kmap2) == 2                                  # при равной сумме мер (0,40 у пар 2 и 3) — раньше по номеру


def test_best_dv_pair_with_equal_pair_mera_takes_smaller_sum_of_two_meras_and_mutant_is_caught(monkeypatch):
    check_tie(SV3.best_dv_num)
    real = SV3.best_dv_num
    monkeypatch.setattr(SV3, "best_dv_num", lambda rows, kmap, period=K.MAIN: min((round(float(kmap[r["num"]][period]["mera_pair_k"]), 9), int(r["num"])) for r in rows if SV3.is_dv_pair(r))[1])
    assert caught(check_tie, SV3.best_dv_num)                     # мутация: равенство мер решается номером (как было) — выбрана пара 2, а не 3
    monkeypatch.setattr(SV3, "best_dv_num", real)


def test_best_dv_pair_among_first_80_openings_is_pair_79_not_77():
    rows = V.read_rows(CEL_DIR / "vorota.csv")[:V.OPENED_BEFORE[16]]
    kmap = SV3.SVODK.by_num(K.read_csv_rows(CEL_DIR / K.NAME)) if hasattr(SV3, "SVODK") else None
    if kmap is None:
        from cel_svodk import by_num
        kmap = by_num(K.read_csv_rows(CEL_DIR / K.NAME))
    dv = {int(r["num"]): round(float(kmap[r["num"]][K.MAIN]["mera_pair_k"]), 9) for r in rows if SV3.is_dv_pair(r)}
    low = min(dv.values())
    assert {n for n, m in dv.items() if m == low} >= {77, 79}                                       # пары 77 и 79 равны по мере пары
    assert SV3.best_dv_num(rows, kmap) == 79                                                        # у 79 меньше сумма мер двух стратегий


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
TPY_ROUND_BOUND = 0.1          # предел ошибки округления сверки `tpy_k`: до 0,05 на бумагу в `vorota.csv` и столько же в `vorota_k.csv` (в сумме на среднее по бумагам ≤ 0,1)


def trial_is_within_tolerance(tmp_path_factory, kr, s3, s4):
    """Пробное открытие пары (s3, s4) на свежей копии: True — сверка `vorota_k.csv` с `vorota.csv` (`cel_kalchk.check_vs_old`) в допуске `TPY_TOL_V`; False — расходится только `tpy_k`
    и не больше `TPY_ROUND_BOUND` (синтетика: у 17 бумаг число входов принимает несколько одинаковых значений, ошибки округления не усредняются; у настоящих рядов наблюдено ≤ 0,019, допуск подобран под них);
    любое другое расхождение — AssertionError (дефект кода сверки не прячется выбором точки)."""
    import cel_kalchk as KALCHK
    t = tmp_path_factory.mktemp("cel_trial")
    copy_dir(CEL_DIR, t)
    mp = pytest.MonkeyPatch()
    try:
        seen, kw = open_kw(t, mp, s3, s4, kr)
        kw.update(propusk=t / "propuska.csv", vorota=t / "vorota.csv", outroot=t / "vorota", loader3=gate_market17)
        V.open_pair(s3, s4, **kw)
    finally:
        mp.undo()
    rows, krows = K.read_csv_rows(t / "vorota.csv"), K.read_csv_rows(t / K.NAME)
    i, dop = len(rows) - 1, {d["num"]: d for d in V.read_dop(t / V.DOP_NAME)[1]}
    args = (krows[3 * i], rows[i], dop.get(rows[i]["num"]), t / "vorota" / rows[i]["num"])
    if not KALCHK.check_vs_old(*args):
        return True
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(KALCHK, "TPY_TOL_V", TPY_ROUND_BOUND)
        assert KALCHK.check_vs_old(*args) == [], f"{s4}: расхождение vorota_k не сводится к округлению tpy_k"
    finally:
        mp.undo()
    return False


def free_s4_points(tmp_path_factory, kr, s4_free, s3=S3F, need=2):
    """Первые `need` точек S4 из `s4_free` (порядок реестра), у которых синтетическая пара с `s3` проходит сверку `vorota_k.csv` (какие точки открыты в настоящих файлах, на выбор не влияет — берётся следующая)."""
    out = []
    for n in s4_free:
        if trial_is_within_tolerance(tmp_path_factory, kr, s3, n):
            out.append(n)
            if len(out) == need:
                return out
    raise AssertionError(f"в списке из {len(s4_free)} точек S4 нет {need} с рабочей сверкой: фикстуре нужна новая точка")


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 16 с S3f (две пары) и двойник `exd` второй пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии
    (явная проверка); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d16 = df[(df["krug"] == 16) & df["fam"].isin(G16.FAMILY_RU16)]
    if not len(d16):
        pytest.skip("круг 16 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    twin = G11.twin_name
    s4_free = [n for n in d16["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened]
    assert len(s4_free) >= 2, "в круге 16 не осталось точек S4 с dv, не открытых в копии: фикстуре нужна новая точка"
    s4_free = free_s4_points(tmp_path_factory, kr, s4_free)                                           # Л46: точки, чья синтетическая пара проходит допуск сверки `tpy_k`
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3F, s4_free[0]), (S3F, s4_free[1]), (twin(S3F), twin(s4_free[1]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle16_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    nums = SV.cmd_svod(path=tmp / "svod.md")                                                          # знак разработки у двойника exd круга 16 не считается, у точек с dv — считается
    assert nums["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")      # пара круга 16 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []


def test_cel_check_stays_green_on_copy_with_circle16_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
