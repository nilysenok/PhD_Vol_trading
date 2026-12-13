"""Т-009, Л42: круг 14 (семейства HA–HG) — известный ответ на синтетике для каждого нового правила (абсолютное условие и окно ранга `dmRaA`, пауза после убыточного выхода `cdC`, веса `wiv`, канал Дончиана как
второй сигнал `uDN`, число бумаг и пересмотр раз в неделю / раз в две недели, доля неполного входа `mfLeF`, плеча нет), сетка, реестр (прежние строки равны коммиту 339ddc7ce), кандидаты (правило У6, сверка
рядов: доля общих дней и корреляция), `--check`, `--vorota` для точек круга 14 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным синтетическим открытием, правки замечаний П26 к
`CEL_ITOG3.md`. Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; абсолютное условие, ранг и σ для весов `wiv` смотрят текущую сессию; пауза после
прибыльного выхода; пауза считает C от входа; `wiv` с суммой весов больше 1; `uDN` входит по каналу при закрытом фильтре; `uDN` берёт канал по незакрытому бару; пересмотр раз в две недели смотрит текущую
сессию; `mf100e25` даёт вес 0,5; порог равенства K_k не работает; сверка рядов кандидатов отключена. Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from trend_copy48 import prepare_copy48
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd14 as C14  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run14 as R14  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel13 import ORDER, days_bd, rank_mk  # noqa: E402

NT = 17
S4B, S4C, S3F = G14.S4B, G14.S4C, G14.S3_FIXED


# ───────────── пауза после убыточного выхода cdC ─────────────
UP_CD = np.array([0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1], bool)
C_CD = np.array([10, 10, 11, 10.5, 9, 9, 9.5, 9.8, 10, 10.5, 10.2, 10, 10.0])


def check_cd():
    s, blocked = S14.cd_state(mkbars(C_CD), UP_CD, 3)
    assert list(s) == [0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1]               # t4: выход с убытком (9 < 10); t5, t6 — пауза (3 сессии от выхода); t7 — вход; t10: выход с прибылью — паузы нет, t11 — вход
    assert list(np.flatnonzero(blocked)) == [5]                              # отменённый вход — бар переворота вверх в паузе (t6 — продолжение того же состояния)
    assert list(S14.cd_state(mkbars(C_CD), UP_CD, 1)[0]) == [0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1]    # пауза в 1 сессию = следующая сессия, вход без задержки


def py_cd(up, c, clock, cmax, profit_pause=False, from_entry=False):
    out, blocked = np.zeros(len(c)), np.zeros(len(c), bool)
    s, ec, ecl, xc, loss, prev = 0.0, 0.0, 0.0, 0.0, False, False
    for t in range(len(c)):
        if s > 0:
            if not up[t]:
                s = 0.0
                loss = (c[t] > ec) if profit_pause else (c[t] < ec)           # мутация 1: пауза после прибыльного выхода
                xc = ecl if from_entry else clock[t]                          # мутация 2: C считается от входа
        elif up[t]:
            if loss and clock[t] - xc < cmax:
                blocked[t] = not prev
            else:
                s, ec, ecl, loss = 1.0, c[t], clock[t], False
        prev = up[t]
        out[t] = s
    return out, blocked


def test_cd_pause_known_answer_and_both_mutants_are_caught(monkeypatch):
    check_cd()
    for kw in ({"profit_pause": True}, {"from_entry": True}):
        monkeypatch.setattr(S14, "_cd_loop", lambda up, c, clock, cmax, kw=kw: py_cd(up, c, clock, cmax, **kw))
        assert caught(check_cd), kw
        monkeypatch.undo()
    monkeypatch.setattr(S14, "_cd_loop", lambda up, c, clock, cmax: py_cd(up, c, clock, cmax))
    check_cd()                                                                # чистая реализация на питоне совпадает с numba-версией


# ───────────── ранг, абсолютное условие, веса wiv ─────────────
def rw_case():
    n = 200
    i = np.arange(n)
    c0 = 100 * 1.01 ** np.minimum(i, 100)                                    # растёт до сессии 100, затем стоит
    c1 = 100 * 1.003 ** np.maximum(0, i - 100)                               # стоит до сессии 100, затем медленно растёт
    mk, days = rank_mk({D.TICKERS[0]: c0, D.TICKERS[1]: c1})
    return mk, days


def flags_all(mk):
    return {t: np.ones(len(b.c), bool) for t, b in mk.bars["D"].items()}


def month_start(days, lo=110):
    """Индекс первой сессии календарного месяца не раньше lo."""
    return next(i for i in range(lo, len(days)) if days[i].astype("datetime64[M]") != days[i - 1].astype("datetime64[M]"))


def test_rank_window_r_is_used_for_the_rank(monkeypatch):
    mk, days = rw_case()
    monkeypatch.setattr(SEL4, "abs_flags", lambda _mk, win: flags_all(_mk))
    grid, ix = days.astype(np.int64) * 64, month_start(days, 150)
    res = {rw: S14.month_ranks14(mk, G14.make14("HA", mf=(100, "e"), rw=rw), grid) for rw in (63, 126)}
    mi = res[63][1]
    assert res[63][0][mi[ix], 0] == 1 and res[126][0][mi[ix], 0] == 0       # окно 63: растущая бумага 1 впереди; окно 126: бумага 0 (рост до сессии 100) впереди


def check_abs_condition(monkeypatch):
    """Условие A: флаг бумаги по сессии i — доходность за A сессий выше ставки; бумага 0 проходит с сессии ix (первая сессия месяца): на первой сессии периода виден флаг сессии ix − 1 (ложь)."""
    mk, days = rw_case()
    ix, seen, fl = month_start(days), [], flags_all(mk)
    fl[D.TICKERS[0]] = np.arange(len(days)) >= ix
    monkeypatch.setattr(SEL4, "abs_flags", lambda _mk, win: (seen.append(win), fl)[1])
    _, mi, ok, _ = S14.month_ranks14(mk, G14.make14("HA", mf=(100, "e"), la=21), days.astype(np.int64) * 64)
    assert seen[0] == 21 and not ok[mi[ix], 0] and ok[mi[ix], 1] and ok[mi[ix + 25], 0]          # A = 21 передано; условие бумаги 0 в следующем периоде — истинное


def test_abs_condition_uses_last_completed_session_and_mutant_is_caught(monkeypatch):
    check_abs_condition(monkeypatch)
    monkeypatch.setattr(SEL4, "before", lambda d, f: int(np.searchsorted(d, f, side="right")) - 1)
    assert caught(lambda: check_abs_condition(monkeypatch))                    # мутация: условие смотрит текущую сессию


def iv_case(n=200):
    r = np.random.default_rng(8)
    vols = (0.005, 0.01, 0.02, 0.04, 0.008)
    closes = {t: 100 * np.exp(np.cumsum(0.002 + v * r.normal(size=n))) for t, v in zip(D.TICKERS[:5], vols)}
    mk, days = rank_mk(closes)
    return mk, days, closes


def check_iv_weights(monkeypatch):
    mk, days, closes = iv_case()
    monkeypatch.setattr(SEL4, "abs_flags", lambda _mk, win: flags_all(_mk))
    pt = G14.make14("HC", e5=(100, 0.5), iv=63)
    grid = days.astype(np.int64) * 64
    order, mi, ok, w = S14.month_ranks14(mk, pt, grid)
    ix = month_start(days, 120)
    i = ix - 1
    sc = np.array([np.log(closes[t][i] / closes[t][i - 63]) for t in D.TICKERS[:5]])
    top = np.argsort(-sc, kind="stable")[:3]
    sig = np.array([np.std(np.diff(np.log(closes[D.TICKERS[j]][i - 63:i + 1])), ddof=1) for j in range(5)])
    want = np.zeros(NT)
    want[top] = (1 / sig[top]) / (1 / sig[top]).sum()
    assert np.allclose(w[mi[ix]], want) and w[mi[ix]].sum() == pytest.approx(1.0)       # вес ∝ 1/σ по трём бумагам ранга, сумма весов трёх мест равна 1


def test_wiv_weights_known_answer_sum_one_and_mutants_are_caught(monkeypatch):
    check_iv_weights(monkeypatch)
    monkeypatch.setattr(S11, "_last_done", lambda days, f: int(np.searchsorted(days, f, side="right")) - 1)       # мутация: σ считается с учётом текущей сессии
    assert caught(lambda: check_iv_weights(monkeypatch))
    monkeypatch.undo()
    monkeypatch.setattr(S11, "normalise", lambda x: 1.5 * x / x.sum())                                          # мутация: сумма весов трёх мест больше 1
    assert caught(lambda: check_iv_weights(monkeypatch))


# ───────────── канал Дончиана как второй сигнал uDN ─────────────
def brute_channel(h, l, c, n):
    s, out = 0, np.zeros(len(c))
    for i in range(len(c)):
        if i >= n:
            if s and c[i] < l[i - n:i].min():
                s = 0
            elif not s and c[i] > h[i - n:i].max():
                s = 1
        out[i] = s
    return out


def block_ends(day):
    """Последние часовые бары блоков H4 (блоки по 4 бара внутри дня), независимо от кода."""
    out, k, prev = [], 0, None
    for i, d in enumerate(day):
        k = 0 if d != prev else k + 1
        prev = d
        if k % 4 == 3 or i == len(day) - 1 or day[i + 1] != d:
            out.append(i)
    return np.array(out)


def check_donchian_on():
    mk, _ = synth_market(160)
    t = TK[0]
    h1, h4 = mk.bars["H1"][t], mk.bars["H4"][t]
    pt = G14.make14("HD", mf=(100, "e"), dn=5)
    got = S14.donchian_on(mk, pt, t, h4)
    ends = block_ends(h1.day)
    assert len(ends) == len(h4.c) and 0 < got.sum() < len(got) and np.any(np.diff(got) != 0)
    assert np.array_equal(got, brute_channel(h1.h, h1.l, h1.c, 5)[ends])     # состояние канала H1 — на последнем часовом баре блока H4


def test_donchian_second_signal_known_answer_and_unclosed_bar_mutant_is_caught(monkeypatch):
    check_donchian_on()
    real = S11.last_lo_of_hi
    monkeypatch.setattr(S11, "last_lo_of_hi", lambda lo, hi, tf: np.minimum(real(lo, hi, tf) + 1, len(lo.c) - 1))       # мутация: канал по бару, ещё не закрытому на закрытии блока H4
    assert caught(check_donchian_on)


def states_14(monkeypatch, band, flag, pt):
    """bar_states14 бумаги TK[0] при подставленных состоянии полосы и флаге рынка (бумага 0 — состояние band, остальные — нули)."""
    mk, _ = synth_market(160)
    n = len(mk.bars["H4"][TK[0]].c)
    monkeypatch.setattr(S14.R4, "states", lambda _mk, _pt, cache=None: {t: (band(n) if t == TK[0] else np.zeros(n)) for t in TK})
    monkeypatch.setattr(S12, "flag_of", lambda _mk, _pt, length, t: flag(n))
    return mk, S14.bar_states14(mk, pt, {})[TK[0]]


def check_udn_filter(monkeypatch):
    pt = G14.make14("HD", mf=(100, "e"), dn=5)
    mk, (s_closed, _) = states_14(monkeypatch, lambda n: np.zeros(n), lambda n: np.full(n, -1), pt)
    assert not s_closed.any()                                                # индекс ниже средней: вход по каналу закрыт фильтром
    mk, (s_open, _) = states_14(monkeypatch, lambda n: np.zeros(n), lambda n: np.full(n, 1), pt)
    ch = S14.donchian_on(mk, pt, TK[0], mk.bars["H4"][TK[0]])
    assert s_open.any() and np.array_equal(s_open, ch > 0)                   # индекс выше средней: сигнал — состояние канала
    pt50 = G14.make14("HD", e5=(100, 0.5), dn=5)
    _, (s50, m50) = states_14(monkeypatch, lambda n: np.zeros(n), lambda n: np.full(n, -1), pt50)
    assert np.array_equal(s50, ch > 0) and set(np.round(m50[s50], 6)) == {0.5}          # mf100e50: вход по каналу при индексе ниже средней — с весом 0,5


def test_udn_channel_entry_is_closed_by_market_filter_and_mutant_is_caught(monkeypatch):
    check_udn_filter(monkeypatch)
    monkeypatch.undo()
    monkeypatch.setattr(S14.S11, "mf_apply", lambda s, f, mode: np.asarray(s, float))     # мутация: канал входит при закрытом фильтре рынка
    assert caught(lambda: check_udn_filter(monkeypatch))


def test_udn_union_keeps_band_signal_when_channel_is_off(monkeypatch):
    pt = G14.make14("HD", mf=(100, "e"), dn=5)
    band = lambda n: (np.arange(n) % 40 < 20).astype(float)                    # noqa: E731
    mk, (s, _) = states_14(monkeypatch, band, lambda n: np.full(n, 1), pt)
    ch = S14.donchian_on(mk, pt, TK[0], mk.bars["H4"][TK[0]]) > 0
    assert np.array_equal(s, (band(len(s)) > 0) | ch) and (s & ~ch).any() and (ch & ~(band(len(s)) > 0)).any()       # сигнал — полоса ЛИБО канал; оба вклада непусты


# ───────────── доля неполного входа, число бумаг, пересмотр ─────────────
def check_partial_entry(monkeypatch):
    pt = G14.make14("HF", e5=(100, 0.25))
    band = lambda n: np.r_[np.zeros(10), np.ones(40), np.zeros(n - 50)]       # noqa: E731
    flag = lambda n: np.where(np.arange(n) < 20, -1, 1)                       # noqa: E731
    _, (s, m) = states_14(monkeypatch, band, flag, pt)
    assert s[10:50].all() and np.allclose(m[10:50], 0.25) and pt.name.endswith("+mf100e25+dm63a63top3wNu+dv")   # вход при индексе ниже средней — вес 0,25, без доращивания
    flag_up = lambda n: np.full(n, 1)                                          # noqa: E731
    _, (s, m) = states_14(monkeypatch, band, flag_up, pt)
    assert np.allclose(m[10:50], 1.0)


def test_mf100e25_gives_quarter_weight_and_mutant_with_half_is_caught(monkeypatch):
    check_partial_entry(monkeypatch)
    monkeypatch.undo()
    real = S12.entry_mult
    monkeypatch.setattr(S14.S12, "entry_mult", lambda s, flag, part: real(s, flag, 0.5))         # мутация: mf100e25 даёт вес 0,5
    assert caught(lambda: check_partial_entry(monkeypatch))


def biweekly_case():
    n = 220
    days = days_bd(n)
    first = S14.first_sessions14(days, "B")
    starts = sorted(int(np.searchsorted(days, d)) for d in first.values())
    j = next(x for x in starts if x >= 110)
    j2 = starts[starts.index(j) + 1]
    c0 = 100 * 1.01 ** np.minimum(np.arange(n), 99)
    c1 = np.where(np.arange(n) >= j, 200.0, 100.0)                            # скачок бумаги 1 — в первую сессию периода
    mk, _ = rank_mk({D.TICKERS[0]: c0, D.TICKERS[1]: c1})
    return mk, days, j, j2


def check_biweekly(monkeypatch):
    mk, days, j, j2 = biweekly_case()
    monkeypatch.setattr(SEL4, "abs_flags", lambda _mk, win: flags_all(_mk))
    pt = G14.make14("HE", e5=(100, 0.5), per="B")
    assert pt.per == "B" and pt.name.endswith("+dm63a63bwtop3wNu+dv") and j2 - j == 10
    order, mi, ok, _ = S14.month_ranks14(mk, pt, days.astype(np.int64) * 64)
    assert len(set(mi[j:j2])) == 1 and mi[j2] != mi[j2 - 1]                    # период — две календарные недели (10 сессий)
    assert order[mi[j], 0] == 0 and order[mi[j2], 0] == 1                      # первая сессия периода: скачка ещё не видно (данные до прошлой сессии); следующий пересмотр — после скачка


def test_biweekly_revision_uses_data_before_first_session_and_mutant_is_caught(monkeypatch):
    check_biweekly(monkeypatch)
    monkeypatch.setattr(SEL4, "before", lambda d, f: int(np.searchsorted(d, f, side="right")) - 1)           # мутация: пересмотр раз в две недели использует данные текущей сессии
    assert caught(lambda: check_biweekly(monkeypatch))


# ───────────── места, плечо ─────────────
def stub(monkeypatch, seg, w=None, ok=None):
    """Состояния бумаг подставлены: сегмент i (10 баров) — сигнал у бумаг seg[i]; ранг — по номеру бумаги; w — веса wiv по бумагам."""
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
    monkeypatch.setattr(S14, "bar_states14", states)
    okm = np.ones((1, NT), bool) if ok is None else ok
    wm = np.zeros((1, NT)) if w is None else w
    monkeypatch.setattr(S14, "month_ranks14", lambda _mk, _pt, grid: (ORDER, np.zeros(len(grid), np.int64), okm, wm))
    return mk


def test_positions14_places_weights_and_leverage_assertion_with_mutants(monkeypatch):
    mk = stub(monkeypatch, ([0, 1, 2],) * 3)
    pt = G14.make14("HA", e5=(100, 0.5))
    pos = S14.positions14(mk, pt, {})
    assert np.allclose([pos[TK[j]][15] for j in range(3)], NT / 3) and all(pos[TK[j]][15] == 0 for j in (3, 4, 5))           # три места по рангу, вес 1/3
    pt2 = G14.make14("HE", e5=(100, 0.5), n=2)
    pos2 = S14.positions14(mk, pt2, {})
    assert np.allclose([pos2[TK[j]][15] for j in range(2)], NT / 2) and pos2[TK[2]][15] == 0                                   # две бумаги — вес 1/2
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: 1.5 * NT / np.maximum(k, 1))                                 # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S14.positions14(mk, pt, {})
    monkeypatch.undo()
    w = np.zeros((1, NT))
    w[0, :3] = [0.5, 0.3, 0.2]
    mk = stub(monkeypatch, ([0, 1, 2],) * 3, w=w)
    pt3 = G14.make14("HC", e5=(100, 0.5), iv=63)
    pos3 = S14.positions14(mk, pt3, {})
    assert np.allclose([pos3[TK[j]][15] for j in range(3)], np.array([0.5, 0.3, 0.2]) * NT)                                    # вес места ∝ 1/σ (подставлен), сумма 1
    w[0, :3] = [0.6, 0.5, 0.4]                                                                                                  # мутация: сумма весов трёх мест больше 1
    with pytest.raises(AssertionError):
        S14.positions14(mk, pt3, {})


def test_free_place_is_cash_when_paper_has_no_signal_or_failed_condition(monkeypatch):
    ok = np.ones((1, NT), bool)
    ok[0, 1] = False                                                          # бумага 1 не прошла абсолютное условие: место в деньгах, 3-я не заменяет
    mk = stub(monkeypatch, ([0, 1, 3],) * 3, ok=ok)
    pos = S14.positions14(mk, G14.make14("HA", e5=(100, 0.5)), {})
    assert pos[TK[0]][15] > 0 and pos[TK[1]][15] == 0 and pos[TK[3]][15] == 0 and pos[TK[2]][15] == 0


def test_p14_plain_equals_circle_13_code_on_synthetic_market():
    mk, _ = synth_market(320)
    new = S14.positions14(mk, G14.make14("HA", mf=(50, "e")), {})
    ref = S13.positions13(mk, G13.make13(G13.B4X, "GD", mf=(50, "e"), rk="dm63a63"), {})
    assert all(np.array_equal(new[t], ref[t]) for t in ref) and any((ref[t] > 0).any() for t in ref)         # dm63a63 при R = A = 63 — прежнее правило круга 13
    new = S14.positions14(mk, G14.make14("HF", e5=(50, 0.5)), {})
    ref = S13.positions13(mk, G13.make13(G13.B4X, "GD", e5=(50, 0.5), rk="dm63a63"), {})
    assert all(np.array_equal(new[t], ref[t]) for t in ref)
    wc, _ = R13.wides_on(mk, G14.make14("HE", e5=(50, 0.5), n=2), {})
    assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9               # через общий счёт: плеча нет


# ───────────── сетка ─────────────
def test_grid14_counts_names_neighbours_and_rules():
    pts, allp = G14.krug14(), G14.all_by_name14()
    names, old = [p.name for p in pts], set(G13.all_by_name13())
    assert len(set(names)) == len(names) and not set(names) & old
    assert {f: len(G14.family_nodes(f)) for f in G14.FAMILY_RU14} == {"HA": 16, "HB": 6, "HC": 4, "HD": 4, "HE": 8, "HF": 4, "HG": 9}
    dv = G14.dv_points()
    assert all(p.dv == "dv" and p.name.endswith("+dv") for p in dv) and len(dv) + len([n for f in G14.FAMILY_RU14 for n in G14.family_nodes(f) if n in old]) == 51
    assert len(pts) == 2 * len(dv) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in allp for p in pts[len(dv):])
    h4, nb = "S4-H4-p40-m3-L-f0", G14.neighbours_names
    assert nb(f"{h4}+mf100e50+dm63a21top3wNu+dv") == [S4B] and {f"{h4}+mf100e50+dm63a21top3wNu+dv", f"{h4}+mf100e50+dm63a126top3wNu+dv"} <= set(nb(S4B))
    assert set(nb(f"{h4}+mf100e50+dm126a63top3wNu+dv")) == {f"{h4}+mf100e50+dm126a21top3wNu+dv", f"{h4}+mf100e50+dm126a126top3wNu+dv"}
    assert nb(f"{h4}+mf100e50+cd5+dm63a63top3wNu+dv") == [f"{h4}+mf100e50+cd10+dm63a63top3wNu+dv"] and set(nb(f"{h4}+mf100e50+cd10+dm63a63top3wNu+dv")) == {f"{h4}+mf100e50+cd5+dm63a63top3wNu+dv", f"{h4}+mf100e50+cd20+dm63a63top3wNu+dv"}
    assert nb(f"{h4}+mf100e+dm63a63top3wiv63+dv") == [f"{h4}+mf100e+dm63a63top3wiv126+dv"] and nb(f"{h4}+mf100e50+uDN50+dm63a63top3wNu+dv") == [f"{h4}+mf100e50+uDN100+dm63a63top3wNu+dv"]
    assert nb(f"{h4}+mf100e50+dm63a63top2wNu+dv") == [S4B] and set(nb(f"{h4}+mf100e+dm63a63top4wNu+dv")) == {S4C, f"{h4}+mf100e+dm63a63top5wNu+dv"}
    assert nb(f"{h4}+mf100e50+dm63a63wktop3wNu+dv") == [f"{h4}+mf100e50+dm63a63bwtop3wNu+dv"] and nb(f"{h4}+mf100e25+dm63a63top3wNu+dv") == [S4B]
    s3 = "S3-H1-N50-MN-L-f0+nt{}g{}+dm63a63top3wNu+dv"
    assert set(nb(s3.format(10, 2))) == {s3.format(5, 2), s3.format(15, 2)} and nb(s3.format(5, 5)) == [s3.format(10, 5)]
    p = allp[f"{h4}+mf100e50+dm126a252top3wNu+dv"]
    assert p.e5 == (100, 0.5) and p.dn == 0 and p.rw == 126 and p.la == 252 and p.wts == "1/N" and p.o("top") == 3 and allp[f"{h4}+mf100e50+uDN100+dm63a63top3wNu+dv"].dn == 100
    assert allp[f"{h4}+mf100e50+cd20+dm63a63top3wNu+dv"].cd == 20 and allp[f"{h4}+mf100e+dm63a63top3wNu+dv"].mf == (100, "e")
    q = allp[f"{h4}+mf100e50+dm63a63top3wiv63+dv"]
    assert q.iv == 63 and q.wts == "1/σ63" and allp[f"{h4}+mf100e50+dm63a63bwtop3wNu+dv"].per == "B" and allp[f"{h4}+mf100e50+dm63a63top5wNu+dv"].o("top") == 5
    t = G11.twin_name(f"{h4}+mf100e50+cd10+dm63a63top3wNu+dv")
    assert t.endswith("+cd10+dm63a63top3wNu+exd") and allp[t].r9 == "exd" and t not in names and S3F in allp and allp[S4B].fam == "GD"


# ───────────── реестр ─────────────
OLD_LINES = 1732                                                              # заголовок и 1731 строка реестра в коммите 339ddc7ce
SHA_OLD = "ba981bf4f5ca47786cc40867d63d9ca28c2fb3483cad3d50fddcac46a8f97747"       # sha256 заголовка и 1731 прежней строки; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_1731_rows_are_those_of_commit_339ddc7ce_and_circle14_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "339ddc7ce:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    df = R.read_reestr_all()
    d_prev, d14 = R14.split14(df)
    if not len(d14):
        pytest.skip("круг 14 не посчитан")
    assert list(d14["name"]) == [p.name for p in G14.krug14()] and list(d14["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d14) + 1))
    assert d14[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and set(d14["fam"]) >= set(G14.FAMILY_RU14) and (d14["krug"] == 14).all()
    assert set(d14["fam"]) - set(G14.FAMILY_RU14) == {f + "0" for f in G14.FAMILY_RU14}


def test_check14_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d14 = R14.split14(df)
    if not len(d14):
        pytest.skip("круг 14 не посчитан")
    assert C14.check14(df) == [] and C14.check_reestr14(d_prev, d14) == []
    k = d14.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C14.check_reestr14(d_prev, k)                                                            # мутант: K не по соседям
    assert C14.check_reestr14(d_prev, d14.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d14.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C14.check_reestr14(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d14.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C14.check_reestr14(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_are_without_leverage_for_every_circle14_point():
    st = DOC14.load_json(R14.VOL14)
    if not st:
        pytest.skip("круг 14 не посчитан")
    assert set(p.name for p in G14.krug14()) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values())                                                 # проверка не пуста
    pz = DOC14.load_json(R14.PAUSE14)
    assert set(pz) == set(G14.family_nodes("HB")) and all(sum(v.values()) > 0 for v in pz.values())     # число входов, отменённых паузой, есть у каждой точки HB


def test_run_krug14_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 14).any():
        pytest.skip("круг 14 не посчитан")
    with pytest.raises(SystemExit):
        C14.cmd_run14()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты: правило У6 и сверка рядов ─────────────
def frame_u6():
    rows = [("a", 0.0300, 1.00), ("b", 0.0340, 1.20), ("c", 0.0360, 1.40), ("d", 0.0270, 0.80), ("e", 0.0100, 9.0)]
    return pd.DataFrame([{"name": n, "fam": "HA", "kk": k, "K_k": k, "cx": 3, "sharpe": s, "wr_t": 50.0, "num": i, "admitted": n != "e"} for i, (n, k, s) in enumerate(rows, 1)]
                        ).pipe(lambda f: f[f["admitted"]]).assign(nsh=lambda x: -x["sharpe"])


def test_order14_treats_k_within_half_point_as_equal_and_prefers_higher_sharpe_and_mutant_is_caught(monkeypatch):
    def check():
        assert DOC14.order14(frame_u6()) == ["a", "d", "c", "b"]
    assert list(frame_u6()["name"]) == ["a", "b", "c", "d"]
    check()                                                                                                       # a (K 3,0 %, Шарп 1,00) равна d (2,7 %, Шарп 0,80): выше Шарп — a; затем d; из b (3,4 %) и c (3,6 %), равных друг другу, — c (Шарп выше)
    monkeypatch.setattr(DOC14, "TOL_K", 0.0)                                                                      # мутация: равенства нет — порядок по K_k
    assert caught(check)


def test_select14_roles_are_admitted_not_opened_and_overlap_rule_replaces_candidate(monkeypatch, tmp_path):
    df = R.read_reestr_all()
    if not (df["krug"] == 14).any():
        pytest.skip("круг 14 не посчитан")
    opened = V.opened_pairs(14)
    assert V.OPENED_BEFORE[14] == len(opened)
    named, dropped, over, none = DOC14.select14(df, opened)
    by = df.set_index("name")
    assert set(named) <= {DOC14.MAIN, DOC14.S3ROLE, *(f"семейство {f}" for f in DOC14.S4_FAMS)} and len(set(named.values())) == len(named) and not none
    s4 = [v for k, v in named.items() if k != DOC14.S3ROLE]
    assert not set(s4) & {p[1] for p in opened} and named[DOC14.S3ROLE] not in {p[0] for p in opened}
    assert by.loc[named[DOC14.S3ROLE], "wr_t"] > by.loc[S3F, "wr_t"] and by.loc[named[DOC14.S3ROLE], "strat"] == "S3" and by.loc[list(named.values()), "admitted"].all()
    assert all(not (sh >= DOC14.OVERLAP and c >= DOC14.OVERLAP) for x, sh, c in filter(None, over.values()))          # у названного кандидата доля и корреляция не достигают 0,99 вместе
    main = named[DOC14.MAIN]
    for n in set(df["name"]) | {x for p in opened for x in p}:                                                   # ряды-заглушки: сверка идёт по именам, а не по содержимому
        (tmp_path / n).mkdir()
        shutil.copy(R.CEL / S4B / "daily.parquet", tmp_path / n / "daily.parquet")
    name_of = lambda p: Path(p).parent.name                                                                      # noqa: E731
    sel = lambda: DOC14.select14(df, opened, root=tmp_path)                                                      # noqa: E731
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    named2, dropped2, _, _ = sel()
    assert named2[DOC14.MAIN] != main and any(n == main and sh == 0.995 and c == 0.995 for n, _, _, sh, c in dropped2)      # доля ≥ 0,99 и корреляция ≥ 0,99 — следующий в семействе
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.5) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert sel()[0][DOC14.MAIN] == main                                                                          # одного показателя мало: нужны оба
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.5, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert sel()[0][DOC14.MAIN] == main
    monkeypatch.setattr(DOC14, "OVERLAP", 0.0)
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995))                                           # мутация: порог равен нулю — отпадают все кандидаты
    assert caught(lambda: _all_named(sel()))


def _all_named(res):
    assert len(res[0]) == 8 and not res[3]


def synth_wide(path, pos_days, g):
    """Сохранённый ряд: бумага 0 в позиции в дни pos_days (индексы), доходность g по дням (2016, окно разработки)."""
    n = len(g)
    P, G = np.zeros((n, NT)), np.zeros((n, NT))
    P[pos_days, 0], G[:, 0] = 1.0, g
    Mk = np.zeros((n, NT), bool)
    Mk[:, 0] = True
    dates = pd.bdate_range("2016-01-04", periods=n).values.astype("datetime64[D]")
    wc = M.Wide(dates, P, G, np.zeros((n, NT)), np.zeros((n, NT)), np.zeros((n, NT)), Mk)
    R.save_series(path, wc, wc)
    return path


def test_overlap_known_answer(tmp_path):
    g = np.random.default_rng(1).normal(size=60)
    a = synth_wide(tmp_path / "a.parquet", np.arange(10, 40), g)
    same = synth_wide(tmp_path / "b.parquet", np.arange(10, 40), g)
    shifted = synth_wide(tmp_path / "c.parquet", np.arange(40, 60), g)
    other = synth_wide(tmp_path / "d.parquet", np.arange(10, 40), np.random.default_rng(2).normal(size=60))
    half = synth_wide(tmp_path / "e.parquet", np.arange(10, 25), g)
    assert DOC14.overlap(a, same) == pytest.approx((1.0, 1.0))
    assert DOC14.overlap(a, shifted)[0] == 0.0                                                                 # дни в позиции не пересекаются
    sh, c = DOC14.overlap(a, other)
    assert sh == 1.0 and abs(c) < 0.5                                                                          # те же дни, разные ряды
    assert DOC14.overlap(a, half)[0] == pytest.approx(15 / 30)                                                  # доля = общих дней / дней хотя бы у одной


def test_doc14_is_fresh_and_tables_are_not_wider_than_60_chars():
    df = R.read_reestr_all()
    if not (df["krug"] == 14).any():
        pytest.skip("круг 14 не посчитан")
    text, inside = DOC14.DOC14.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC14.build(df)


# ───────────── `--vorota`: S4 круга 14 с S3f, новая S3 с S4b и двойник exd ─────────────
H4P = "S4-H4-p40-m3-L-f0"
S3_NT = "S3-H1-N50-MN-L-f0+nt15g2+dm63a63top3wNu+dv"


@pytest.mark.parametrize("s3,s4", [(S3F, f"{H4P}+mf100e50+cd10+dm63a63top3wNu+dv"), (S3F, f"{H4P}+mf100e50+uDN50+dm63a63top3wNu+dv"),
                                    (S3_NT, S4B), (S3_NT[:-2] + "exd", G11.twin_name(S4B))])
def test_gate_opens_circle14_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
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


def test_open_pair_refuses_unknown_circle14_name(tmp_path):
    with pytest.raises(SystemExit):
        V.open_pair(S3F, f"{H4P}+mf100e50+cd10+dm63a63top3wNu+dv+x", propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+nt16g2+dm63a63top3wNu+dv", S4B, propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
def copy_dir(src, dst):
    for p in src.iterdir():
        if p.name == "vorota":
            shutil.copytree(p, dst / p.name)
        elif p.is_dir():
            (dst / p.name).symlink_to(p)
        elif p.suffix in (".csv", ".json", ".md", ".jsonl"):
            shutil.copy(p, dst / p.name)
    prepare_copy48(src, dst)

@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 14 с S3f, S3 круга 14 с S4b и двойник `exd` второй пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии
    (явная проверка); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d14 = df[(df["krug"] == 14) & df["fam"].isin(G14.FAMILY_RU14)]
    if not len(d14):
        pytest.skip("круг 14 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    twin = G11.twin_name
    s4_free = [n for n in d14["name"] if n.startswith("S4-") and (S3F, n) not in opened]
    s3_free = [n for n in d14["name"] if n.startswith("S3-") and n.endswith("+dv") and (n, S4B) not in opened and (twin(n), twin(S4B)) not in opened]
    assert s4_free and s3_free, "в круге 14 не осталось точек с dv, не открытых в копии: фикстуре нужна новая точка"
    assert s3_free and len(s4_free) >= 2                                                               # новая S3 открывается в тесте ворот выше; здесь допуск сверки сделок `cel_kalchk.TPY_TOL_V` настроен на настоящие данные, на синтетике у дробных входов новой S3 он превышается (0,03–0,12)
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


def s4_pair(fx):
    """S4 предпоследнего открытия копии (пара, у которой двойник — последнее открытие)."""
    return fx[1][-2]["s4"]


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle14_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    nums = SV.cmd_svod(path=tmp / "svod.md")                                                          # знак разработки у двойника exd круга 14 не считается, у точек с dv — считается
    assert nums["open"] == n
    assert "считаются строки открытий, у которых обе точки есть в реестре" in (tmp / "svod.md").read_text(encoding="utf-8")
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")      # пара с новой S3
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == s4_pair(copy_with_opening)
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []


def test_itog3_text_says_which_pairs_are_counted_and_shows_both_variance_counts(copy_with_opening, monkeypatch):
    """Замечания П26: строка совпадения знака по парам называет, что считаются строки открытий с обеими точками в реестре; основная таблица DSR показывает оба счёта дисперсии рядом."""
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    ITOG3.cmd_itog3(int(rows[1]["num"]), path=tmp / "itog3b.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")
    text = (tmp / "itog3b.md").read_text(encoding="utf-8")
    assert "«Пары (обе)» считаются по строкам открытий, у которых обе точки есть в реестре" in text
    assert "дисп.о SR0.о  DSR.о  дисп.т SR0.т  DSR.т" in text and "по строкам открытий" in text and "по разным точкам" in text
    assert ITOG3.wide_lines(text) == []                                                                # таблицы не шире 60 знаков


def test_cel_check_stays_green_on_copy_with_circle14_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
