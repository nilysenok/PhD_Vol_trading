"""Т-009, Л43: круг 15 (семейства JA–JE) — известный ответ на синтетике для каждого нового правила (решение о выходе / входе раз в день `xd`, `ed`; доля растущих дней, ранг `puW` и условие `pQ`; фильтр рынка
`mf50e`; канал выхода M у S3; плеча нет), сетка, реестр (прежние 1827 строк равны коммиту 1187ea992), кандидаты (правило У6, сверка рядов), «из чего складывается доля прибыльных дней», `--check`, `--vorota` для
точек круга 15 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным синтетическим открытием, правка замечания П28 к `CEL_ITOG3.md`. Мутации (`caught`: проверка обязана упасть на мутанте и
проходить на настоящем коде): сумма весов больше 1; доля растущих дней считает текущую сессию; `pQ` пропускает бумагу с долей ниже Q; `xd` выходит внутри дня; `xd` не выходит на последнем баре при закрытом
состоянии; `ed` входит внутри дня; последний бар сессии определён по следующей сессии; канал выхода M берёт незакрытый бар; `mf50e` смотрит среднюю за 100 сессий. Тест в сеть и к барам позже 30.12.2021 не
ходит (синтетика; файлы репозитория читаются)."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd15 as C15  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc15 as DOC15  # noqa: E402
import cel_doc15c as DC  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run15 as R15  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_strat2 as S2  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel13 import ORDER, rank_mk  # noqa: E402
from test_trend_cel14 import copy_dir, flags_all, month_start, synth_wide  # noqa: E402

NT = 17
S4U, S3F = G15.S4U, G15.S3_FIXED
H4P = "S4-H4-p40-m3-L-f0"
S3_XD = "S3-H1-N50-MN-L-f0+xd+dm63a63top3wNu+dv"


# ───────────── решение раз в день: xd, ed ─────────────
DAYS12 = np.repeat(np.datetime64("2020-01-06") + np.arange(3), 4)                                # три сессии по четыре бара; последние бары — 3, 7, 11
S_XD = np.array([0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1], float)
S_ED = np.array([0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0], float)


def bars12():
    return mkbars(np.full(12, 10.0), day=DAYS12)


def check_xe():
    b = bars12()
    assert list(S15.xe_state(b, S_XD, "xd")) == [0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1]      # xd: вход на любом баре; выход — только на последнем баре сессии (бары 3 и 7), внутри дня позиция держится
    assert list(S15.xe_state(b, S_ED, "ed")) == [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0]      # ed: вход только на последнем баре сессии (бар 3), внутри дня ничего не меняется, выход — на последнем (бар 11)
    assert list(S15.xe_state(b, S_ED, "xd")) == [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]      # у xd вход тем же сигналом — на баре 2, а не на последнем
    assert list(S15.last_bar_mask(b)) == [False, False, False, True] * 2 + [False, False, False, True]


def py_xe(s, last, any_entry, exit_inside=False, never_exit=False, enter_inside=False):
    out, f = np.zeros(len(s)), 0.0
    for t in range(len(s)):
        if last[t]:
            f = 1.0 if (s[t] > 0 or (never_exit and f > 0)) else 0.0                    # мутация: на последнем баре при закрытом состоянии позиция не закрывается
        elif exit_inside and f > 0 and s[t] <= 0:
            f = 0.0                                                                       # мутация: выход внутри дня
        elif f > 0 or ((any_entry or enter_inside) and s[t] > 0):
            f = 1.0                                                                       # мутация (enter_inside): ed входит внутри дня
        out[t] = f
    return out


def test_xd_ed_known_answer_and_four_mutants_are_caught(monkeypatch):
    check_xe()
    for kw in ({"exit_inside": True}, {"never_exit": True}, {"enter_inside": True}):
        monkeypatch.setattr(S15, "_xe_loop", lambda s, last, any_entry, kw=kw: py_xe(s, last, any_entry, **kw))
        assert caught(check_xe), kw
        monkeypatch.undo()
    monkeypatch.setattr(S15, "_xe_loop", lambda s, last, any_entry: py_xe(s, last, any_entry))
    check_xe()                                                                            # чистая реализация на питоне совпадает с numba-версией
    monkeypatch.undo()
    monkeypatch.setattr(S15, "last_bar_mask", lambda b: np.r_[True, b.day[1:] != b.day[:-1]])           # мутация: последний бар определён по следующей сессии (решение — на первом баре следующего дня)
    assert caught(check_xe)


def test_last_bar_mask_uses_only_the_day_of_the_bar_not_values_of_next_session():
    b = bars12()
    b2 = mkbars(np.r_[np.full(11, 10.0), 777.0], day=DAYS12)                              # значения следующих баров на маску не влияют
    assert np.array_equal(S15.last_bar_mask(b), S15.last_bar_mask(b2))


# ───────────── доля растущих дней, ранг puW, условие pQ ─────────────
def up_market(ups, i0=130):
    """Рынок рангов: бумага j движется по булевым рядам ups[j] (рост × 1,01, падение × 0,99); i0 — индекс первой сессии проверяемого периода."""
    closes = {}
    for t, u in zip(D.TICKERS, ups):
        c = [100.0]
        for x in u[1:]:
            c.append(c[-1] * (1.01 if x else 0.99))
        closes[t] = np.array(c)
    return rank_mk(closes)


def known_up_case():
    n, w, i0 = 200, 10, 130
    u = np.random.default_rng(4).random(n) < 0.5
    u[i0], u[i0 - w] = True, False                                                       # текущая сессия — рост, сессия за окном — падение: счёт с текущей сессией и без неё различается
    mk, days = up_market([u])
    return mk, days, u, w, i0


def check_up_count():
    mk, days, u, w, i0 = known_up_case()
    got = S15.up_count(mk, days[i0], w)
    assert got[0] == u[i0 - w:i0].sum() and not np.isfinite(got[1:]).any()                # окно — w сессий по прошлую сессию включительно: i0 − w … i0 − 1
    assert not np.isfinite(S15.up_count(mk, days[w - 1], w)[0])                           # меньше w + 1 закрытий — бумага не участвует


def test_up_share_known_answer_and_current_session_mutant_is_caught(monkeypatch):
    check_up_count()
    monkeypatch.setattr(SEL4, "before", lambda d, f: int(np.searchsorted(d, f, side="right")) - 1)          # мутация: доля растущих дней считает текущую сессию
    assert caught(check_up_count)


def test_share_pass_known_answer():
    assert list(S15.share_pass(np.array([30.0, 33.0, 34.0, -np.inf]), 63, 53)) == [False, False, True, False]      # 53 % от 63 = 33,39: нужно не меньше 34
    assert list(S15.share_pass(np.array([30.0, 31.0, 32.0]), 63, 50)) == [False, False, True]                      # 50 % от 63 = 31,5
    assert S15.share_pass(np.array([21.0]), 63, 33)[0] and not S15.share_pass(np.array([20.0]), 63, 33)[0]


def pq_case(monkeypatch):
    """Две бумаги: 0 — доля растущих дней ≈ 80 %, 1 — 50 %; обе проходят условие ставки (подставлено)."""
    n = 220
    i = np.arange(n)
    mk, days = up_market([i % 5 != 0, i % 2 == 0])
    monkeypatch.setattr(SEL4, "abs_flags", lambda _mk, win: flags_all(_mk))
    return mk, days, month_start(days, 150)


def check_pq(monkeypatch):
    mk, days, ix = pq_case(monkeypatch)
    grid = days.astype(np.int64) * 64
    _, mi, ok0, _ = S15.month_ranks15(mk, G15.make15("JD", e5=(100, 0.5)), grid)
    _, mi, ok, _ = S15.month_ranks15(mk, G15.make15("JD", e5=(100, 0.5), pq=53), grid)
    assert ok0[mi[ix], 0] and ok0[mi[ix], 1] and ok[mi[ix], 0] and not ok[mi[ix], 1]       # Q = 53 %: бумага с долей 50 % не проходит, с долей 80 % проходит
    sel = S15.select_s3(mk, G15.make15_s3("JE", pq=53))
    assert not sel[days[ix].astype("datetime64[M]").astype(np.int64)][1] and sel[days[ix].astype("datetime64[M]").astype(np.int64)][0]       # то же у S3


def test_pq_condition_known_answer_and_mutant_passing_low_share_is_caught(monkeypatch):
    check_pq(monkeypatch)
    monkeypatch.setattr(S15, "share_pass", lambda cnt, w, q: np.ones(len(cnt), bool))                           # мутация: pQ пропускает бумагу с долей ниже Q
    assert caught(lambda: check_pq(monkeypatch))


def test_pu_rank_orders_by_share_of_rising_days_not_by_return(monkeypatch):
    i = np.arange(220)
    c0 = 100 * np.cumprod(np.where(i % 5 != 0, 1.002, 0.9995))                           # бумага 0: часто и понемногу (80 % растущих дней), доходность за 63 сессии ≈ 9 %
    c1 = 100 * np.cumprod(np.where(i % 5 == 0, 1.03, 0.998))                             # бумага 1: редко, но сильно (20 % растущих дней), доходность за 63 сессии ≈ 28 %
    mk, days = rank_mk({D.TICKERS[0]: c0, D.TICKERS[1]: c1})
    monkeypatch.setattr(SEL4, "abs_flags", lambda _mk, win: flags_all(_mk))
    ix, grid = month_start(days, 150), days.astype(np.int64) * 64
    o_mom, mi, _, _ = S15.month_ranks15(mk, G15.make15("JD", e5=(100, 0.5)), grid)
    o_pu, mi, _, _ = S15.month_ranks15(mk, G15.make15("JD", e5=(100, 0.5), pu=63), grid)
    sh = S15.up_count(mk, days[ix], 63)
    assert sh[0] > sh[1] and o_pu[mi[ix], 0] == 0 and o_mom[mi[ix], 0] == 1                # ранг по доле — бумага 0; ранг по доходности — бумага 1


# ───────────── фильтр mf50e: средняя за 50 сессий ─────────────
def idx_case():
    n = 320
    idx = np.r_[np.linspace(100, 200, 150), 160 + 0.01 * np.arange(n - 150)]              # на сессии 200 индекс выше средней за 50 сессий и ниже средней за 100
    return synth_market(n, idx=idx)


def check_mf_length(monkeypatch):
    mk, _ = idx_case()
    t = TK[0]
    nb = len(mk.bars["H4"][t].c)
    first = int(np.searchsorted(mk.bars["H4"][t].day, mk.bars["D"][t].days[200]))
    band = np.zeros(nb)
    band[first:first + 60] = 1.0
    monkeypatch.setattr(S15.R4, "states", lambda _mk, _pt, cache=None: {x: (band if x == t else np.zeros(nb)) for x in TK})
    pt50 = G15.make15("JA", mf=(50, "e"), dn=0)
    f50, f100 = (S12.flag_of(mk, pt50, L, t)[first] for L in (50, 100))
    assert f50 > 0 and f100 <= 0                                                          # условие опыта: на сессии входа флаги средних 50 и 100 различаются
    s, _ = S15.bar_states15(mk, pt50, {})[t]
    assert s[first:first + 60].all() and not s[:first].any()                              # mf50e: средняя за 50 сессий — вход принят
    s100, _ = S15.bar_states15(mk, G15.make15("JA", mf=(100, "e"), dn=0), {})[t]
    assert not s100.any()                                                                  # mf100e: на той же сессии индекс ниже средней за 100 — вход закрыт


def test_mf50e_uses_sma_of_50_sessions_and_mutant_with_100_is_caught(monkeypatch):
    check_mf_length(monkeypatch)
    monkeypatch.undo()
    real = S12.flag_of
    monkeypatch.setattr(S15.S12, "flag_of", lambda mk, pt, length, t: real(mk, pt, 100, t))               # мутация: mf50e смотрит среднюю за 100 сессий
    assert caught(lambda: check_mf_length(monkeypatch))


def test_xd_and_ed_come_after_the_union_and_before_the_partial_entry_multiplier(monkeypatch):
    mk, _ = synth_market(160)
    t, nb = TK[0], len(mk.bars["H4"][TK[0]].c)
    band = (np.arange(nb) % 7 < 3).astype(float)
    monkeypatch.setattr(S15.R4, "states", lambda _mk, _pt, cache=None: {x: (band if x == t else np.zeros(nb)) for x in TK})
    monkeypatch.setattr(S12, "flag_of", lambda _mk, _pt, length, x: np.where(np.arange(nb) < 30, -1, 1))
    pt = G15.make15("JC", e5=(100, 0.5), dn=0, xe="xd")
    s, m = S15.bar_states15(mk, pt, {})[t]
    plain, _ = S15.bar_states15(mk, G15.make15("JC", e5=(100, 0.5), dn=0), {})[t]
    assert (s & ~plain).any() and not (plain & ~s).any() and set(np.round(m[s], 6)) <= {0.5, 1.0}      # xd держит позицию дольше сигнала, не короче; множитель — по состоянию после правила


# ───────────── канал выхода M у S3 ─────────────
def brute_donchian(h, l, c, n, m):
    s, out = 0, np.zeros(len(c), bool)
    for i in range(len(c)):
        if i >= max(n, m):
            if s and c[i] < l[i - m:i].min():
                s = 0
            elif not s and c[i] > h[i - n:i].max():
                s = 1
        out[i] = s
    return out


def check_channel_m():
    r = np.random.default_rng(2)
    c = 100 * np.exp(np.cumsum(0.004 * r.normal(size=400)))
    b = mkbars(c, h=c * 1.002, l=c * 0.998)
    ent, hold = S2.s3_arrays(b, 5, 9)
    got = S2.run_engine(ent, hold, b.c) > 0
    want = brute_donchian(b.h, b.l, b.c, 5, 9)
    assert want.any() and (~want).any() and np.array_equal(got[9:], want[9:])             # выход — закрытие ниже минимума M ПРЕДЫДУЩИХ баров (текущий бар не входит)


def test_channel_exit_m_uses_closed_bars_and_mutant_with_current_bar_is_caught(monkeypatch):
    check_channel_m()
    assert G13.make13(G13.B3X, "JE", mx=75).m_exit == 75 and G13.make13(G13.B3X, "JE", mx=100).m_exit == 100
    monkeypatch.setattr(S, "prev_min", lambda x, w: pd.Series(x).rolling(w).min().values)           # мутация: канал выхода M берёт незакрытый (текущий) бар
    assert caught(check_channel_m)


# ───────────── места, плечо ─────────────
def stub15(monkeypatch, seg):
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
    monkeypatch.setattr(S15, "bar_states15", states)
    monkeypatch.setattr(S15, "month_ranks15", lambda _mk, _pt, grid: (ORDER, np.zeros(len(grid), np.int64), np.ones((1, NT), bool), np.zeros((1, NT))))
    return mk


def test_positions15_three_places_and_leverage_assertion_with_mutant(monkeypatch):
    mk = stub15(monkeypatch, ([0, 1, 2],) * 3)
    pos = S15.positions15(mk, G15.make15("JA", e5=(100, 0.5)), {})
    assert np.allclose([pos[TK[j]][15] for j in range(3)], NT / 3) and all(pos[TK[j]][15] == 0 for j in (3, 4, 5))           # три места по рангу, вес 1/3, сумма весов 1
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: 1.5 * NT / np.maximum(k, 1))                                 # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S15.positions15(mk, G15.make15("JA", e5=(100, 0.5)), {})


def test_p15_plain_equals_earlier_circles_code_and_leverage_is_checked_through_common_count():
    mk, _ = synth_market(320)
    new = S15.positions15(mk, G15.make15("JA", e5=(50, 0.5)), {})
    ref = S14.positions14(mk, G14.make14("HD", e5=(50, 0.5), dn=50), {})
    assert all(np.array_equal(new[t], ref[t]) for t in ref) and any((ref[t] > 0).any() for t in ref)         # без новых правил — прежний код круга 14
    new = S15.positions15(mk, G15.make15_s3("JE"), {})
    ref = S13.positions13(mk, G13.make13(G13.B3X, "JE"), {})
    assert all(np.array_equal(new[t], ref[t]) for t in ref) and any((ref[t] > 0).any() for t in ref)         # S3f без новых правил — прежний код круга 13
    for pt in (G15.make15("JC", e5=(50, 0.5), xe="ed"), G15.make15("JD", e5=(50, 0.5), pu=63), G15.make15_s3("JE", xe="xd"), G15.make15_s3("JE", pq=50)):
        wc, _ = R13.wides_on(mk, pt, {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and (np.abs(wc.P) > 0).any()                 # через общий счёт: плеча нет


# ───────────── сетка ─────────────
def test_grid15_counts_names_neighbours_and_rules():
    pts, allp = G15.krug15(), G15.all_by_name15()
    names, old = [p.name for p in pts], set(G14.all_by_name14())
    assert len(set(names)) == len(names) and not set(names) & old
    assert {f: len(G15.family_nodes(f)) for f in G15.FAMILY_RU15} == {"JA": 6, "JB": 9, "JC": 4, "JD": 8, "JE": 6}
    dv = G15.dv_points()
    assert all(p.dv == "dv" and p.name.endswith("+dv") for p in dv) and len(dv) + len([n for f in G15.FAMILY_RU15 for n in G15.family_nodes(f) if n in old]) == 33
    assert len(pts) == 2 * len(dv) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in allp for p in pts[len(dv):])
    assert G15.make15("JA", e5=(100, 0.5)).name == S4U == G14.make14("HD", e5=(100, 0.5), dn=50).name and G15.make15_s3("JE").name == S3F
    nb = G15.neighbours_names
    assert set(nb(f"{H4P}+mf100e+uDN50+dm63a63top3wNu+dv")) == {f"{H4P}+mf50e+uDN50+dm63a63top3wNu+dv", f"{H4P}+mf200e+uDN50+dm63a63top3wNu+dv", f"{H4P}+mf100e25+uDN50+dm63a63top3wNu+dv"}
    assert set(nb(f"{H4P}+mf100e25+uDN50+dm63a63top3wNu+dv")) == {f"{H4P}+mf100e+uDN50+dm63a63top3wNu+dv", S4U} and nb(f"{H4P}+mf50e50+uDN50+dm63a63top3wNu+dv") == [S4U]
    assert set(nb(S4U)) == {f"{H4P}+mf100e50+uDN100+dm63a63top3wNu+dv", "S4-H4-p40-m4-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv"}                 # соседи S4u как узла JB — только по решётке JB
    assert len(nb("S4-H4-p40-m4-L-f0+mf100e50+uDN100+dm63a63top3wNu+dv")) == 4 and len(nb("S4-H4-p40-m5-L-f0+mf100e50+uDN200+dm63a63top3wNu+dv")) == 2
    assert nb(f"{H4P}+mf100e50+uDN50+xd+dm63a63top3wNu+dv") == [f"{H4P}+mf100e50+uDN50+ed+dm63a63top3wNu+dv"]
    assert nb(f"{H4P}+mf100e+uDN50+pu63a63top3wNu+dv") == [f"{H4P}+mf100e+uDN50+pu126a63top3wNu+dv"] and nb(f"{H4P}+mf100e50+uDN50+dm63a63p50top3wNu+dv") == [f"{H4P}+mf100e50+uDN50+dm63a63p53top3wNu+dv"]
    s3 = "S3-H1-N50-{}-L-f0+dm63a63top3wNu+dv"
    assert set(nb(s3.format("M75"))) == {S3F, s3.format("M100")} and nb(s3.format("M100")) == [s3.format("M75")]
    assert nb("S3-H1-N50-MN-L-f0+pu63a63top3wNu+dv") == [] and nb(S3_XD) == []
    p, q = allp[f"{H4P}+mf100e+uDN50+dm63a63p53top3wNu+dv"], allp["S3-H1-N50-MN-L-f0+pu63a63top3wNu+dv"]
    assert p.pq == 53 and p.mf == (100, "e") and p.dn == 50 and p.xe == "" and q.pu == 63 and q.strat == "S3" and allp[S3_XD].xe == "xd" and allp[S3_XD].strat == "S3"
    assert allp[f"{H4P}+mf100e50+uDN50+ed+dm63a63top3wNu+dv"].xe == "ed" and allp[s3.format("M75")].m_exit == 75 and allp[f"{H4P}+mf100e50+uDN50+pu126a63top3wNu+dv"].pu == 126
    t = G11.twin_name(S3_XD)
    assert t.endswith("+xd+dm63a63top3wNu+exd") and allp[t].r9 == "exd" and t not in names


# ───────────── реестр ─────────────
OLD_LINES = 1828                                                              # заголовок и 1827 строк реестра в коммите 1187ea992
SHA_OLD = "8a7613b18125e8c7842a52a9716c40dcdff4e3e43327ba8786f44a4e2b8d772c"       # sha256 заголовка и 1827 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_1827_rows_are_those_of_commit_1187ea992_and_circle15_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "1187ea992:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    df = R.read_reestr_all()
    d_prev, d15 = R15.split15(df)
    if not len(d15):
        pytest.skip("круг 15 не посчитан")
    assert list(d15["name"]) == [p.name for p in G15.krug15()] and list(d15["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d15) + 1))
    assert d15[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and set(d15["fam"]) >= set(G15.FAMILY_RU15) and (d15["krug"] == 15).all()
    assert set(d15["fam"]) - set(G15.FAMILY_RU15) == {f + "0" for f in G15.FAMILY_RU15}


def test_check15_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d15 = R15.split15(df)
    if not len(d15):
        pytest.skip("круг 15 не посчитан")
    assert C15.check15(df) == [] and C15.check_reestr15(d_prev, d15) == []
    k = d15.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C15.check_reestr15(d_prev, k)                                                            # мутант: K не по соседям
    assert C15.check_reestr15(d_prev, d15.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d15.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C15.check_reestr15(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d15.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C15.check_reestr15(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_are_without_leverage_for_every_circle15_point():
    st = DOC15.load_json(R15.VOL15)
    if not st:
        pytest.skip("круг 15 не посчитан")
    assert set(p.name for p in G15.krug15()) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values())                                                 # проверка не пуста


def test_run_krug15_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 15).any():
        pytest.skip("круг 15 не посчитан")
    with pytest.raises(SystemExit):
        C15.cmd_run15()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и разбор доли прибыльных дней ─────────────
def test_select15_roles_are_admitted_not_opened_and_overlap_rule_replaces_candidate(monkeypatch, tmp_path):
    df = R.read_reestr_all()
    if not (df["krug"] == 15).any():
        pytest.skip("круг 15 не посчитан")
    opened = V.opened_pairs(15)
    assert V.OPENED_BEFORE[15] == len(opened)
    named, dropped, over, none, rep = DOC15.select15(df, opened)
    by = df.set_index("name")
    assert set(named) <= {DOC15.MAIN, DOC15.S3ROLE, *(f"семейство {f}" for f in DOC15.S4_FAMS)} and len(set(named.values())) == len(named) and not none
    s4 = [v for k, v in named.items() if k != DOC15.S3ROLE]
    assert not set(s4) & {p[1] for p in opened} and named[DOC15.S3ROLE] not in {p[0] for p in opened}
    assert by.loc[named[DOC15.S3ROLE], "wr_t"] > by.loc[S3F, "wr_t"] and by.loc[named[DOC15.S3ROLE], "strat"] == "S3" and by.loc[list(named.values()), "admitted"].all()
    assert all(not (sh >= DOC14.OVERLAP and c >= DOC14.OVERLAP) for x, sh, c in filter(None, over.values()))          # у названного кандидата доля и корреляция не достигают 0,99 вместе
    main_fam = by.loc[named[DOC15.MAIN], "fam"]
    assert set(rep) <= {main_fam} and not (set(rep) & {r.split()[-1] for r in named if r.startswith("семейство")})        # семейство, представленное главным, второй точки не даёт
    main = named[DOC15.MAIN]
    for n in set(df["name"]) | {x for p in opened for x in p}:                                                   # ряды-заглушки: сверка идёт по именам, а не по содержимому
        (tmp_path / n).mkdir()
        shutil.copy(R.CEL / S4U / "daily.parquet", tmp_path / n / "daily.parquet")
    name_of = lambda p: Path(p).parent.name                                                                      # noqa: E731
    sel = lambda: DOC15.select15(df, opened, root=tmp_path)                                                      # noqa: E731
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    named2, dropped2, _, _, _ = sel()
    assert named2[DOC15.MAIN] != main and any(n == main and sh == 0.995 and c == 0.995 for n, _, _, sh, c in dropped2)      # доля ≥ 0,99 и корреляция ≥ 0,99 — следующий в семействе
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.5) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert sel()[0][DOC15.MAIN] == main                                                                          # одного показателя мало: нужны оба


def test_day_kinds_and_decompose_known_answer(tmp_path):
    assert list(DC.day_kinds(np.array([0, 1, 1, 1, 0, 1, 0, 1, 1.0]))) == [0, 1, 3, 2, 0, 1, 0, 1, 3]            # однодневная позиция — вход; последний день окна в позиции — не выход
    g = np.where(np.arange(60) % 3 == 0, -0.01, 0.01)                                                           # дни 10…39 в позиции: индексы, кратные 3, убыточны
    p = synth_wide(tmp_path / "a.parquet", np.arange(10, 40), g)
    d = DC.decompose(p)
    assert d["n"] == 30 and d["cnt"] == [1, 1, 28] and d["win"] == [0 if g[10] < 0 else 1, 1 if g[39] > 0 else 0, int((g[11:39] > 0).sum())]
    assert d["year"][2016] == [30, int((g[10:40] > 0).sum())] and sum(v[0] for v in d["year"].values()) == 30
    assert DC.pct(1, 4) == "25.0" and DC.pct(0, 0) == "—"


def test_doc15_is_fresh_and_tables_are_not_wider_than_60_chars():
    df = R.read_reestr_all()
    if not (df["krug"] == 15).any():
        pytest.skip("круг 15 не посчитан")
    text, inside = DOC15.DOC15.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC15.build(df) and "Из чего складывается доля прибыльных дней" in text


# ───────────── `--vorota`: S4 круга 15 с S3f, S3 круга 15 с S4u и с S4 кругов 11–15, двойник exd ─────────────
S4_11 = f"{H4P}+mf100e+lm63top3wNu+dv"


@pytest.mark.parametrize("s3,s4", [(S3F, f"{H4P}+mf200e50+uDN50+dm63a63top3wNu+dv"), (S3F, f"{H4P}+mf100e50+uDN50+xd+dm63a63top3wNu+dv"), (S3F, f"{H4P}+mf100e+uDN50+dm63a63p50top3wNu+dv"),
                                    (S3_XD, S4U), (S3_XD, S4_11), (S3_XD, f"{H4P}+mf50e50+uDN50+dm63a63top3wNu+dv"), (G11.twin_name(S3_XD), G11.twin_name(S4U))])
def test_gate_opens_circle15_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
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


def test_open_pair_refuses_unknown_circle15_name(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    with pytest.raises(SystemExit):
        V.open_pair(S3F, f"{H4P}+mf200e50+uDN50+dm63a63top3wNu+dv+x", **kw)
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+xe+dm63a63top3wNu+dv", S4U, **kw)
    with pytest.raises(SystemExit):
        V.open_pair(S3_XD, "S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv", **kw)                           # пара S3 + S3 не открывается


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 15 с S3f (две пары) и двойник `exd` второй пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии
    (явная проверка); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d15 = df[(df["krug"] == 15) & df["fam"].isin(G15.FAMILY_RU15)]
    if not len(d15):
        pytest.skip("круг 15 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    twin = G11.twin_name
    s4_free = [n for n in d15["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened]
    assert len(s4_free) >= 2, "в круге 15 не осталось точек S4 с dv, не открытых в копии: фикстуре нужна новая точка"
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle15_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    nums = SV.cmd_svod(path=tmp / "svod.md")                                                          # знак разработки у двойника exd круга 15 не считается, у точек с dv — считается
    assert nums["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")      # пара круга 15 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []


def test_itog3_text_says_dividend_gap_is_not_credited_in_the_no_dividend_section(copy_with_opening, monkeypatch):
    """Замечание П28: в разделе «без дивидендов» сказано, что ряды считаются на сырых ценах, где дивидендный разрыв не зачислен, оценка занижена, ближайший ценовой аналог — двойник `exd`."""
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    ITOG3.cmd_itog3(int(rows[1]["num"]), path=tmp / "itog3b.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")
    text = (tmp / "itog3b.md").read_text(encoding="utf-8")
    assert "Ряды считаются на сырых ценах, где дивидендный разрыв не зачислен, — оценка занижена; ближайший ценовой аналог — двойник `exd`" in text
    assert ITOG3.wide_lines(text) == []                                                                # таблицы не шире 60 знаков
    cur = (ROOT / "docs" / "plany" / "trend" / "CEL_ITOG3.md")
    assert not cur.exists() or "ближайший ценовой аналог — двойник `exd`" in cur.read_text(encoding="utf-8")       # текущий документ перегенерирован


def test_cel_check_stays_green_on_copy_with_circle15_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
