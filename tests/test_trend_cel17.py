"""Т-009, Л45: круг 17 (семейства LA–LE) — известный ответ на синтетике для каждого нового правила (выход по цели прибыли `tpG`, веса `wS50`, фильтр `mf50e`, длина канала N; плеча нет), сетка, реестр (прежние
1959 строк равны коммиту 69158bfdc), кандидаты (правило У6, условие на долю, сверка рядов), `--check`, `--vorota` для точек круга 17 и двойника `exd`, сводка / итоги / `--check` на копии файлов с дописанным
синтетическим открытием, лучшая пара в `--svod` по тому же правилу, что в `--itog3` (при равной мере — меньшая сумма мер двух стратегий).
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; `wS50` даёт бумаге больше 50 %; `wS50` делит капитал по всем местам, а не по бумагам с сигналом;
`tpG` выходит раньше достижения G; `tpG` после выхода входит обратно без нового сигнала; `tpG` смотрит максимум бара вместо закрытия; `mf50e` смотрит среднюю за 100 сессий; длина канала N берёт незакрытый бар;
выбор лучшей пары в сводке — по одной мере (прежнее правило). Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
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
import cel_cmd17 as C17  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc17 as DOC17  # noqa: E402
import cel_doc17c as DC  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid17 as G17  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run17 as R17  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel17 as S17  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_svod3 as SV3  # noqa: E402
import cel_svodk as SVK  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel13 import ORDER  # noqa: E402
from test_trend_cel14 import copy_dir, synth_wide  # noqa: E402
from test_trend_cel16 import S4_HY4, S4_11, S3_EO, free_s4_points  # noqa: E402

NT = 17
S4U, S4UX, S3F, S3X = G17.S4U, G17.S4UX, G17.S3F, G17.S3X
ALLP = G17.all_by_name17()


def node(fam, key, strat=None):
    """Узел семейства по подстроке имени (имя без `+dv` и единственное)."""
    got = [n for n in G17.family_nodes(fam) if key in n and (strat is None or ALLP[n].strat == strat)]
    assert len(got) == 1, (fam, key, got)
    return got[0]


LD_NODE = node("LD", "mf100e50+uDN50+dm63a63top3wS50")
LB_NEW = node("LB", "mf50e+uDN50+xd")
LB_OLD = node("LB", "mf100e+uDN50+dm63a63top3wNu")
LA_55 = node("LA", "N55")
S4_TP40, S3_TP15 = node("LC", "tp40", "S4"), node("LC", "tp15", "S3")
S4_LE40X = node("LE", "uDN40+xd")


# ───────────── выход по цели прибыли: tpG ─────────────
TP_C = np.array([10.0, 10.0, 10.9, 11.6, 11.0, 12.0, 12.0, 12.0, 12.0])
TP_S = np.array([0, 1, 1, 1, 1, 1, 0, 1, 1.0])
TP_H = np.array([10.0, 10.0, 11.5, 11.6, 11.0, 12.0, 12.0, 12.0, 12.0])                  # максимум бара 2 (11,5) выше цели 11,0, закрытие (10,9) — нет


def py_tp(c, s, g, chk=None, early=1.0, reenter=False):
    """Эталон на питоне (цель — по `chk`, по умолчанию закрытие); мутации: цель раньше (`early` < 1), вход обратно без нового сигнала (`reenter`)."""
    chk = c if chk is None else chk
    out, f, ent, blk = np.zeros(len(s)), 0.0, 0.0, False
    for t in range(len(s)):
        if f > 0:
            if chk[t] >= ent * (1 + g * early):
                f, blk = 0.0, s[t] > 0 and not reenter
            elif s[t] <= 0:
                f = 0.0
        elif s[t] <= 0:
            blk = False
        elif not blk:
            f, ent = 1.0, c[t]
        out[t] = f
    return out


def check_tp(fn):
    assert list(fn(TP_C, TP_S, 0.1)) == [0, 1, 1, 0, 0, 0, 0, 1, 1]                         # вход на баре 1 (10,0); цель 11,0 — закрытие 11,6 на баре 3; бары 4–5 — сигнал держится, входа нет; новый сигнал на баре 7
    assert list(fn(TP_C, TP_S, 0.25)) == list(TP_S)                                         # цели 12,5 нет: состояние как у сигнала
    assert list(fn(TP_C, np.array([0, 1, 1, 0, 1, 1, 1, 1, 1.0]), 0.1)) == [0, 1, 1, 0, 1, 1, 1, 1, 1]   # сигнал снят на баре 3, где цель тоже достигнута: выход один; новый сигнал на баре 4 — вход по 11,0 (цель 12,1 не достигнута)


def test_tp_known_answer_python_reference_matches_numba_and_mutants_are_caught():
    check_tp(S17.tp_state)
    check_tp(py_tp)                                                                         # чистая реализация на питоне совпадает с numba-версией
    assert caught(check_tp, lambda c, s, g: py_tp(c, s, g, early=0.5))                      # мутация: выходит раньше достижения G (цель 10,5 — выход на баре 2)
    assert caught(check_tp, lambda c, s, g: py_tp(c, s, g, reenter=True))                   # мутация: после выхода входит обратно без нового сигнала
    assert list(S17.tp_exit_flags(TP_C, TP_S, 0.1)) == [False, False, False, True, False, False, False, False, False]


def check_tp_rule(rule):
    b = mkbars(TP_C, h=TP_H)
    pt = types.SimpleNamespace(tp=0.1, eo=False, mh=0)
    assert list(rule(b, TP_S, pt)) == [0, 1, 1, 0, 0, 0, 0, 1, 1]                           # максимум бара 2 (11,5) цель 11,0 не даёт: выход только по закрытию (бар 3)


def test_tp_rule_state_uses_close_not_bar_high_and_is_off_for_other_points(monkeypatch):
    check_tp_rule(S16.rule_state)
    assert caught(check_tp_rule, lambda b, s, pt: py_tp(b.c, s, pt.tp, chk=b.h))            # мутация: цель по максимуму бара
    b = mkbars(TP_C)
    assert list(S16.rule_state(b, TP_S, types.SimpleNamespace(tp=0.0, eo=False, mh=0))) == list(TP_S)           # правило выключено — состояние как есть
    assert S16.rule_state(b, TP_S, ALLP[S4_TP40]).tolist() == S17.tp_state(b.c, TP_S, 0.40).tolist() and ALLP[S4_TP40].tp == 0.40


# ───────────── веса wS50 ─────────────
def stub17(monkeypatch, seg, mul0=1.0):
    """Рынок, состояния (бумага j в позиции на блоке i по seg; множитель бумаги 0 — mul0) и ранг (порядок бумаг по номеру) подставлены; бары блока — 10 баров H4."""
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)

    def states(_mk, _pt, cache=None):
        out = {}
        for j, t in enumerate(TK):
            s = np.zeros(n, bool)
            for i, on in enumerate(seg):
                s[10 * i:10 * i + 10] = j in on
            out[t] = (s, np.full(n, mul0 if j == 0 else 1.0))
        return out
    monkeypatch.setattr(S16, "bar_states16", states)
    monkeypatch.setattr(S16, "month_ranks16", lambda _mk, _pt, grid: (ORDER, np.zeros(len(grid), np.int64), np.ones((1, NT), bool), np.zeros((1, NT))))
    return mk


SEG_S50 = ([0], [0, 1], [0, 1, 2])


def check_s50(monkeypatch, mul0=1.0):
    mk = stub17(monkeypatch, SEG_S50, mul0)
    pos = S16.positions16(mk, ALLP[LD_NODE], {})
    w = lambda bar: [pos[TK[j]][bar] / NT for j in range(4)]                                 # noqa: E731
    assert np.allclose(w(5), [0.5 * mul0, 0, 0, 0])                                          # одна бумага с сигналом: капитал делит она одна, но не больше 50 %
    assert np.allclose(w(15), [0.5 * mul0, 0.5, 0, 0])                                       # две: по 50 %
    assert np.allclose(w(25), [1 / 3 * mul0, 1 / 3, 1 / 3, 0])                               # три: по 1/3; четвёртая бумага вне мест
    assert max(max(np.abs(pos[t]) / NT) for t in pos) <= 0.5 + 1e-9


def test_ws50_known_answer_caps_at_half_divides_among_signal_papers_and_mutants_are_caught(monkeypatch):
    check_s50(monkeypatch)
    check_s50(monkeypatch, mul0=0.5)                                                         # неполный вход: вес бумаги = доля (0,5) × 0,5
    real = S12.hold_weight
    for fake in (lambda k, wm, places: NT / np.maximum(k, 1),                                # мутация: бумаге больше 50 %
                 lambda k, wm, places: np.full(len(k), NT / places)):                       # мутация: капитал делится по всем местам, а не по бумагам с сигналом
        monkeypatch.setattr(S12, "hold_weight", fake)
        assert caught(check_s50, monkeypatch)
    monkeypatch.setattr(S12, "hold_weight", real)
    check_s50(monkeypatch)


def test_ws50_sum_of_weights_above_one_is_refused_and_commission_follows_weight_changes(monkeypatch):
    mk = stub17(monkeypatch, ([0, 1, 2], [0, 1]))
    pt = ALLP[LD_NODE]
    pos = S16.positions16(mk, pt, {})
    sr = M.bar_series(mk.bars["H4"][TK[0]], pos[TK[0]])
    assert pos[TK[0]][5] / NT == pytest.approx(1 / 3) and pos[TK[0]][15] / NT == pytest.approx(0.5)
    d = mk.bars["H4"][TK[0]].didx[11]                                                                       # позиция бара 11 — состояние бара 10, где вес сменился с 1/3 на 1/2
    assert sr["entries"][d] == 0 and sr["cost"][d] == pytest.approx(M.COMM * abs(0.5 - 1 / 3) * NT)       # комиссия — с изменения веса бумаги (пересчёт wS50), не только за вход и выход
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: 1.5 * NT / np.maximum(k, 1))            # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S16.positions16(mk, pt, {})


def test_all_circle17_points_have_no_leverage_through_common_count_and_ws50_weight_stays_below_half():
    mk, _ = synth_market(320)
    for n in (S4_TP40, S3_TP15, LD_NODE, LB_NEW, LA_55, S4_LE40X, node("LD", "mf100e+uDN50+xd")):
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and (np.abs(wc.P) > 0).any(), n
        if "wS50" in n:
            assert np.abs(wc.P).max() / NT <= 0.5 + 1e-9, n


# ───────────── mf50e и длина канала N ─────────────
def mf_market(monkeypatch):
    """Рынок с индексом «рост — падение — отскок» (флаги средних 50 и 100 расходятся) и подставленной полосой H4 бумаги 0."""
    d = np.arange(320, dtype=float)
    idx = 100 + np.where(d < 120, d, np.where(d < 200, 120 - (d - 120) * 1.2, 24 + (d - 200) * 0.6))
    mk, _ = synth_market(320, idx=idx)
    pt = replace(G17.to17(ALLP[node("LB", "mf50e+uDN50+dm63a63top3wNu")]), dn=0)                    # узел JA (точка круга 15) как P17: правила состояния — `cel_sel16`
    f50, f100 = (S12.flag_of(mk, pt, length, TK[0]) for length in (50, 100))
    on = np.flatnonzero((f50 > 0) & (f100 <= 0))
    i0 = int(on[np.flatnonzero(np.diff(on, prepend=-9) > 1)[0]]) if len(on) else None
    assert i0 is not None and (f50[i0:i0 + 5] > 0).all() and (f100[i0:i0 + 5] <= 0).all()
    band = np.zeros(len(f50))
    band[i0:i0 + 5] = 1.0
    monkeypatch.setattr(S16.R4, "states", lambda _mk, _pt, cache=None: {x: (band if x == TK[0] else np.zeros(len(f50))) for x in TK})
    return mk, pt, i0


def check_mf50(monkeypatch):
    mk, pt, i0 = mf_market(monkeypatch)
    s, _ = S16.bar_states16(mk, pt, {})[TK[0]]
    assert s[i0:i0 + 5].all() and s.sum() == 5                                               # индекс выше средней за 50 сессий (ниже средней за 100): вход принят, держится до выхода полосы


def test_mf50e_enters_by_sma50_and_mutant_with_sma100_is_caught(monkeypatch):
    check_mf50(monkeypatch)
    real = S12.flag_of
    monkeypatch.setattr(S12, "flag_of", lambda mk, pt, length, t: real(mk, pt, 100 if length == 50 else length, t))    # мутация: фильтр `mf50e` смотрит среднюю за 100 сессий
    assert caught(check_mf50, monkeypatch)
    monkeypatch.setattr(S12, "flag_of", real)


CH_H = np.full(70, 100.0)
CH_H[17:22] = 105.0                                                                          # старые максимумы: за 45 баров до бара 62, но не за 40
CH_H[62] = 101.0                                                                             # максимум бара 62 — его закрытие (бар 62 «не закрыт» для самого себя)
CH_C = np.full(70, 100.0)
CH_C[62] = 101.0


def check_channel(sig):
    b = mkbars(CH_C, h=CH_H, l=np.full(70, 99.0))
    n40, n45 = (sig(b, ALLP[node("LA", f"N{n}")]) for n in (40, 45))
    assert n40[62] == 1 and n40[61] == 0                                                     # N = 40: окно 22…61 — максимум 100, закрытие 101 — вход
    assert n45[62] == 0 and n45.sum() == 0                                                   # N = 45: окно 17…61 содержит 105 — входа нет


def test_channel_length_n_uses_closed_bars_only_and_mutants_are_caught(monkeypatch):
    check_channel(S.signal)
    monkeypatch.setattr(S, "prev_max", lambda x, w: pd.Series(x).rolling(w).max().values)      # мутация: окно включает незакрытый (текущий) бар
    assert caught(check_channel, S.signal)
    monkeypatch.undo()
    real = S.donchian_state
    monkeypatch.setattr(S, "donchian_state", lambda h, l, c, n, m, shorts: real(h, l, c, 45, 45, shorts))             # мутация: длина канала не берётся из точки
    assert caught(check_channel, S.signal)


# ───────────── сетка ─────────────
def test_grid17_counts_names_neighbours_and_rules():
    pts, old = G17.krug17(), set(G16.all_by_name16())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G17.family_nodes(f)) for f in G17.FAMILY_RU17} == {"LA": 5, "LB": 6, "LC": 6, "LD": 4, "LE": 10}
    nodes = [n for f in G17.FAMILY_RU17 for n in G17.family_nodes(f)]
    assert len(nodes) == 31 and len(G17.dv_points()) == 27 and len(pts) == 54 and len([n for n in nodes if n in old]) == 4          # карточка: 31 сочетание; четыре из шести узлов LB уже в реестре
    assert all(p.dv == "dv" and p.name.endswith("+dv") for p in G17.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[27:])
    nb = G17.neighbours_names
    n = lambda k: node("LA", f"N{k}")                                                          # noqa: E731
    assert nb(n(40)) == [n(45)] and set(nb(n(45))) == {n(40), S3X} and set(nb(n(55))) == {S3X, n(60)} and nb(n(75)) == [n(60)] and nb(S3X) == []          # N 40 — 45 — 50 (основа) — 55 — 60 — 75
    assert ALLP[n(45)].a == 45 and ALLP[n(45)].m_exit == 45 and ALLP[n(45)].xe == "xd" and G17.base_of(n(45)) == S3X
    lb = lambda L, x="": node("LB", f"mf{L}e+uDN50{x}+dm63a63top3wNu")                         # noqa: E731
    assert set(nb(lb(100))) == {lb(50), lb(200)} and set(nb(lb(100, "+xd"))) == {lb(50, "+xd"), lb(200, "+xd")} and ALLP[LB_NEW].mf == (50, "e") and G17.base_of(LB_NEW) == S4UX
    tp = lambda g: node("LC", f"tp{g}", "S4")                                                  # noqa: E731
    assert set(nb(tp(25))) == {tp(15), tp(40)} and nb(tp(15)) == [tp(25)] and ALLP[tp(15)].tp == 0.15 and ALLP[S3_TP15].tp == 0.15 and ALLP[S3_TP15].xe == "xd"
    ld = [n for n in G17.family_nodes("LD")]
    assert all(ALLP[x].wm == "S50" and ALLP[x].wts == "1/k ≤ 50 %" and ALLP[x].dn == 50 and len(nb(x)) == 1 for x in ld) and ALLP[LD_NODE].e5 == (100, 0.5) and ALLP[ld[0]].mf == (100, "e")
    assert set(nb(node("LD", "mf100e+uDN50+dm63a63top3wS50"))) == {LD_NODE}
    le = lambda k, x="": node("LE", f"uDN{k}{x}+dm63a63top3wNu")                               # noqa: E731
    assert set(nb(le(60))) == {S4U, le(75)} and nb(le(40)) == [S4U] and nb(le(75)) == [le(60)] and set(nb(le(40, "+xd"))) == {S4UX}          # канал N: 40 — 50 (основа) — 60 — 75; у `xd` — своя основа
    assert {ALLP[x].a for x in G17.family_nodes("LE")} == {30, 40, 50} and {ALLP[x].dn for x in G17.family_nodes("LE")} == {40, 50, 60, 75}
    assert all(ALLP[x].bs in (S4U, S4UX, S3X) for x in nodes if x not in old) and all(G17.base_of(x) in (S4U, S4UX, S3X) for x in nodes)
    assert G11.twin_name(LD_NODE).endswith("+exd") and ALLP[G11.twin_name(LD_NODE)].r9 == "exd" and G11.twin_name(LD_NODE) not in names


# ───────────── реестр ─────────────
OLD_LINES = 1960                                                              # заголовок и 1959 строк реестра в коммите 69158bfdc
SHA_OLD = "cb9e79879c88e46b2e7fa89ddb74b5c63b31ff4aa7aa17e96c7259254d25e5ec"       # sha256 заголовка и 1959 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_1959_rows_are_those_of_commit_69158bfdc_and_circle17_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "69158bfdc:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    df = R.read_reestr_all()
    d_prev, d17 = R17.split17(df)
    if not len(d17):
        pytest.skip("круг 17 не посчитан")
    assert list(d17["name"]) == [p.name for p in G17.krug17()] and list(d17["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d17) + 1))
    assert d17[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d17["krug"] == 17).all()
    assert set(d17["fam"]) == set(G17.FAMILY_RU17) | {f + "0" for f in G17.FAMILY_RU17}


def test_check17_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d17 = R17.split17(df)
    if not len(d17):
        pytest.skip("круг 17 не посчитан")
    assert C17.check17(df) == [] and C17.check_reestr17(d_prev, d17) == []
    k = d17.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C17.check_reestr17(d_prev, k)                                                            # мутант: K не по соседям
    assert C17.check_reestr17(d_prev, d17.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d17.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C17.check_reestr17(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d17.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C17.check_reestr17(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_are_without_leverage_ld_cap_and_tp_days_are_stored():
    st = DOC17.load_json(R17.VOL17)
    if not st:
        pytest.skip("круг 17 не посчитан")
    assert set(p.name for p in G17.krug17()) <= set(st) and set(G17.BASES.values()) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["sel_runs"] > 0 for v in st.values())                    # проверка не пуста
    ld = [st[x] for x in G17.family_nodes("LD")]
    assert all(v["wmax"] <= 0.5 + 1e-9 for v in ld) and any(v["wmax"] > 0.49 for v in ld)                                 # потолок wS50 — 50 % на бумагу, и он достигается
    assert all("tp_days" in st[x] and any(st[x]["tp_days"].values()) for x in G17.family_nodes("LC"))                    # выходы по цели были у всех шести точек


def test_run_krug17_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 17).any():
        pytest.skip("круг 17 не посчитан")
    with pytest.raises(SystemExit):
        C17.cmd_run17()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и выходы по цели ─────────────
def test_select17_roles_follow_the_card_condition_and_overlap_rule_replaces_candidate(monkeypatch, tmp_path):
    df = R.read_reestr_all()
    if not (df["krug"] == 17).any():
        pytest.skip("круг 17 не посчитан")
    opened = V.opened_pairs(17)
    assert V.OPENED_BEFORE[17] == len(opened)
    named, dropped, over, none = DOC17.select17(df, opened)
    by, allp, roles = df.set_index("name"), ALLP, {r: (s, f, need) for r, s, f, need in DOC17.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam, need = roles[role]
        gain = by.loc[n, "wr_t"] - by.loc[G17.base_of(n), "wr_t"]
        assert allp[n].strat == strat and n in G17.family_nodes(fam) and by.loc[n, "admitted"]            # узел LB, бывший в реестре, носит прежнее семейство (HD, JA…) — членство по сетке круга 17 and n not in {x for p in opened for x in p}
        assert (gain >= DOC17.MIN_GAIN - 1e-9) if need else True                                # LB — без условия на долю, остальные — не меньше 0,1 п. п.
    assert all(not (sh >= DOC14.OVERLAP and c >= DOC14.OVERLAP) for x, sh, c in filter(None, over.values()))
    role = next(r for r in named if roles[r][0] == "S4")
    main = named[role]
    for n in set(df["name"]) | {x for p in opened for x in p}:                                                   # ряды-заглушки: сверка идёт по именам, а не по содержимому
        (tmp_path / n).mkdir()
        shutil.copy(R.CEL / S4U / "daily.parquet", tmp_path / n / "daily.parquet")
    name_of = lambda p: Path(p).parent.name                                                                      # noqa: E731
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    named2, dropped2, _, _ = DOC17.select17(df, opened, root=tmp_path)
    assert named2.get(role) != main and any(n == main and sh == 0.995 and c == 0.995 for n, _, _, sh, c in dropped2)        # доля ≥ 0,99 и корреляция ≥ 0,99 — следующий в семействе
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.5) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert DOC17.select17(df, opened, root=tmp_path)[0][role] == main                                            # одного показателя мало: нужны оба


def test_gains_condition_is_not_less_than_a_tenth_of_a_point_and_lb_has_no_condition():
    nr = pd.DataFrame({"name": list("abcd"), "wr_t": [50.10, 50.09, 49.0, 52.0], "wr_base": [50.0, 50.0, 50.0, 50.0]})
    assert list(DOC17.gains(nr)["name"]) == ["a", "d"]                                                          # ровно +0,1 — проходит, +0,09 и отрицательная разность — нет
    assert [(r, need) for r, _, f, need in DOC17.ROLES if f == "LB"] == [("семейство LB", False)] and all(need for r, _, f, need in DOC17.ROLES if f != "LB")


def test_tp_hits_and_rows_known_answer(tmp_path):
    g = np.where(np.arange(60) % 3 == 0, -0.01, 0.01)
    p = synth_wide(tmp_path / "a.parquet", np.arange(10, 40), g)
    dates = pd.bdate_range("2016-01-04", periods=60).strftime("%Y-%m-%d")
    days = {D.TICKERS[0]: [dates[11], dates[12], dates[45]], D.TICKERS[1]: [dates[11]]}                        # дни 11, 12 — в позиции (индекс 12 кратен 3 — убыточный); 45 — вне позиции; бумага 1 без позиции
    n, w = DC.tp_hits(p, days)
    assert (n, w) == (2, 1) and g[11] > 0 > g[12]                                                              # два дня цели в позиции, из них прибыльный один
    assert DC.tp_rows({"x": "LC01"}, [("x", {"cnt": [3, 10, 50], "win": [1, 2, 30]}, (n, w))]) == [["LC01", 10, 2, DC.pct(w, n), "20.0"]]


def test_doc17_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 17).any():
        pytest.skip("круг 17 не посчитан")
    text, inside = DOC17.DOC17.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC17.build(df)
    for part in ("Из чего складывается доля прибыльных дней", "Выходы по цели прибыли", "LD: четыре сочетания", "Σвес%", "Шарп по годам", "15-21", "Δприб", "Шnext"):
        assert part in text, part
    assert all(f"LD0{i}:" in text for i in (1, 2, 3, 4)) and "Сочетаний по перечню 31" in text


# ───────────── `--vorota`: S4 круга 17 с S3f и S3 кругов 15–17; S3 круга 17 с S4u и S4 кругов 11–17; двойник exd ─────────────
@pytest.mark.parametrize("s3,s4", [(S3F, LD_NODE), (S3F, LB_NEW), (S3F, S4_TP40), (S3F, S4_LE40X), (S3_EO, S4_TP40), (S3_TP15, S4_LE40X), (LA_55, S4U), (S3_TP15, S4U), (LA_55, S4_11),
                                   (S3_TP15, S4_HY4), (G11.twin_name(LA_55), G11.twin_name(S4U)), (G11.twin_name(S3F), G11.twin_name(LD_NODE))])
def test_gate_opens_circle17_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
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


def test_open_pair_refuses_unknown_circle17_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    with pytest.raises(SystemExit):
        V.open_pair(S3F, f"{LD_NODE}+x", **kw)
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N77-MN-L-f0+xd+dm63a63top3wNu+dv", S4U, **kw)                          # N 77 — не точка сетки
    with pytest.raises(SystemExit):
        V.open_pair(LA_55, S3F, **kw)                                                             # пара S3 + S3 не открывается
    with pytest.raises(SystemExit):
        V.open_pair(LD_NODE, S4U, **kw)                                                           # S4 на месте S3


# ───────────── лучшая пара в сводке — по тому же правилу, что в `--itog3` ─────────────
def tie_kmap(sums=(0.50, 0.40, 0.55)):
    """Три пары `dv` с равной мерой пары 0,30 и разной суммой мер стратегий (первая пара — sums[0]) и четвёртая с мерой 0,31."""
    row = lambda m, a3, a4: {K.MAIN: {"mera_pair_k": str(m), "S3_mera_k": str(a3), "S4_mera_k": str(a4)}}      # noqa: E731
    km = {"1": row(0.30, sums[0] / 2, sums[0] / 2), "2": row(0.30, sums[1] / 2, sums[1] / 2), "3": row(0.30, sums[2] / 2, sums[2] / 2), "4": row(0.31, 0.0, 0.31)}
    return [{"num": n, "s3": f"a{n}+dv", "s4": f"b{n}+dv"} for n in km], km


def check_svod_best(fn):
    rows, km = tie_kmap()
    assert fn(km) == 2                                            # равная мера пары у 1, 2, 3; сумма мер 0,50 / 0,40 / 0,55 — берётся 2 (не первая по номеру)
    assert fn(km) == SV3.best_dv_num(rows, km)                    # то же правило, что у `--itog3`
    rows2, km2 = tie_kmap((0.40, 0.40, 0.55))
    assert fn(km2) == 1                                           # равная сумма мер — раньше по номеру


def test_svod_best_pair_uses_the_itog3_rule_with_smaller_sum_of_meras_and_mutant_is_caught():
    check_svod_best(SVK.best_num_k)
    assert caught(check_svod_best, lambda km: min((round(float(d[K.MAIN]["mera_pair_k"]), 9), int(n)) for n, d in km.items())[1])        # мутация: прежнее правило — равная мера решается номером
    assert caught(check_svod_best, lambda km: max((-round(float(d[K.MAIN]["mera_pair_k"]), 9), int(n)) for n, d in km.items())[1])        # мутация: равенство решается последним номером


def test_svod_best_pair_equals_itog3_best_pair_on_real_dv_openings():
    rows = [r for r in V.read_rows(CEL_DIR / "vorota.csv") if SV3.is_dv_pair(r)]
    kmap = SVK.by_num(K.read_csv_rows(CEL_DIR / K.NAME))
    dv = {r["num"]: kmap[r["num"]] for r in rows}
    assert SVK.best_num_k(dv) == SV3.best_dv_num(rows, kmap)


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 17 с S3f (две пары) и двойник `exd` второй пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии
    (явная проверка); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d17 = df[(df["krug"] == 17) & df["fam"].isin(G17.FAMILY_RU17)]
    if not len(d17):
        pytest.skip("круг 17 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    twin = G11.twin_name
    s4_free = [n for n in d17["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened]
    s4_free = free_s4_points(tmp_path_factory, kr, s4_free)                                          # Л46: точки, чья синтетическая пара проходит допуск сверки `tpy_k`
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle17_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    nums = SV.cmd_svod(path=tmp / "svod.md")                                                          # знак разработки у двойника exd круга 17 не считается, у точек с dv — считается
    assert nums["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")      # пара круга 17 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    nums_k = SVK.cmd_svod_k(path=tmp / "svod_k.md")                                                   # `--svod` (календарная шкала): лучшая пара по правилу `--itog3`
    kmap, vr = SVK.by_num(K.read_csv_rows(tmp / K.NAME)), V.read_rows(tmp / "vorota.csv")
    assert nums_k["open"] == n and nums_k["best"] == SVK.best_num_k(kmap) and nums_k["best_dv"] == SV3.best_dv_num(vr, kmap)


def test_cel_check_stays_green_on_copy_with_circle17_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
