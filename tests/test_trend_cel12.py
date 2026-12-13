"""Т-008, Л38: круг 12 (S4, правило `dv`; семейства FA–FE) — известный ответ на синтетике для каждого правила (замещение zr и zs, веса wS и wS50, мягкий фильтр mfLsF, неполный вход mfLe50, комиссия с
изменения веса, плеча нет), сетка, реестр (прежние строки равны коммиту 4a4705e57), кандидаты и сверка рядов, `--check`, `--vorota` для точки круга 12 и двойника `exd`, сводка / итоги / `--check` на копии
файлов с дописанным синтетическим открытием. Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; wS делит капитал по всем местам; wS50 даёт бумаге
больше 50 %; замещение берёт бумагу без сигнала или за пределами M; zr не уступает место бумаге рангом выше; zs снимает замещающую до её выхода; мягкий фильтр закрывает позицию вместо умножения на F;
множитель мягкого фильтра смотрит индекс текущей сессии; комиссия не берётся с изменения веса; mfLe50 доращивает вес без нового входа; сверка рядов кандидатов не замечает побитного совпадения.
Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd; import pytest
from trend_copy48 import prepare_copy48
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd12 as C12  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_doc12 as DOC12  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid12 as G12  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel9 import synth_gate_market  # noqa: E402
from test_trend_cel11 import TK, idx_drop, synth_market  # noqa: E402

H4 = ("S4", "H4", 40, 3, "f0")
NT = 17


# ───────────── замещение: места получают первые по рангу из пула, у которых есть сигнал ─────────────
ORDER = np.arange(NT, dtype=np.int64)[None, :]                               # ранг = номер бумаги
SIG = np.zeros((4, NT), bool)
for row, on in enumerate(([2, 3, 4], [0, 2, 3, 4], [0, 3, 4], [4])):
    SIG[row, on] = True


def held(alloc, places, pool, sticky):
    h = alloc(SIG, np.zeros(len(SIG), np.int64), ORDER, places, pool, sticky)
    return [sorted(np.flatnonzero(x)) for x in h]


def check_alloc():
    assert held(S12._alloc, 2, 4, False) == [[2, 3], [0, 2], [0, 3], []]    # zr: на каждом баре — первые два с сигналом из первых четырёх; бумага 4 (за пределами M) места не берёт
    assert held(S12._alloc, 2, 4, True) == [[2, 3], [2, 3], [0, 3], []]     # zs: держит место до собственного выхода; освободившееся — первому по рангу с сигналом
    assert held(S12._alloc, 3, 3, False) == [[2], [0, 2], [0], []]          # без замещения (M = числу мест): бумага ниже третьей по рангу места не получает


def test_alloc_known_answer_and_mutants_are_caught(monkeypatch):
    check_alloc()
    real = S12._alloc
    monkeypatch.setattr(S12, "_alloc", lambda sig, mi, o, pl, po, st: real(np.ones_like(sig), mi, o, pl, po, st))   # мутация: место получает бумага без сигнала
    assert caught(check_alloc)
    monkeypatch.setattr(S12, "_alloc", lambda sig, mi, o, pl, po, st: real(sig, mi, o, pl, NT, st))                  # мутация: пул не ограничен первыми M
    assert caught(check_alloc)
    monkeypatch.setattr(S12, "_alloc", lambda sig, mi, o, pl, po, st: real(sig, mi, o, pl, po, True))                # мутация: zr не уступает место бумаге рангом выше
    assert caught(check_alloc)
    monkeypatch.setattr(S12, "_alloc", lambda sig, mi, o, pl, po, st: real(sig, mi, o, pl, po, False))               # мутация: zs снимает замещающую до её выхода
    assert caught(check_alloc)


def test_zs_drops_holder_that_fell_out_of_first_m_at_revision():
    sig = np.zeros((2, NT), bool)
    sig[:, [1, 2]] = True
    order = np.array([[0, 1, 2] + [-1] * 14, [0, 2, 3] + [-1] * 14], dtype=np.int64)      # во второй месяц бумага 1 выпала из первых трёх
    h = S12._alloc(sig, np.array([0, 1]), order, 1, 3, True)
    assert list(np.flatnonzero(h[0])) == [1] and list(np.flatnonzero(h[1])) == [2]


# ───────────── веса ─────────────
def check_weights():
    k = np.array([0, 1, 2, 3])
    assert np.allclose(S12.hold_weight(k, "Nu", 3) / NT, 1 / 3)
    assert np.allclose(S12.hold_weight(k, "S", 3) / NT, [1, 1, 1 / 2, 1 / 3])        # 1/k по бумагам с сигналом, сумма 100 % пока есть хоть одна
    assert np.allclose(S12.hold_weight(k, "S50", 3) / NT, [0.5, 0.5, 0.5, 1 / 3])    # потолок 50 % на бумагу


def test_weights_known_answer_and_mutants_are_caught(monkeypatch):
    check_weights()
    real = S12.hold_weight
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: np.full(len(k), NT / places) if wm == "S" else real(k, wm, places))   # мутация: wS делит капитал по всем местам
    assert caught(check_weights)
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: real(k, "S" if wm == "S50" else wm, places))                          # мутация: wS50 без потолка 50 %
    assert caught(check_weights)


# ───────────── позиции от начала до конца на подставленных состояниях ─────────────
def stub(monkeypatch, seg, mult=None):
    """Состояния бумаг подставлены: сегмент i (10 баров) — сигнал у бумаг seg[i]; ранг — по номеру бумаги."""
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)

    def states(_mk, _pt, cache=None):
        out = {}
        for j, t in enumerate(TK):
            s = np.zeros(n, bool)
            for i, on in enumerate(seg):
                s[10 * i:10 * i + 10] = j in on
            out[t] = (s, np.ones(n) if mult is None else mult(j, n))
        return out
    monkeypatch.setattr(S12, "bar_states", states)
    monkeypatch.setattr(S12, "month_ranks", lambda _mk, _pt, grid: (ORDER, np.zeros(len(grid), np.int64)))
    return mk


SEG = ([2, 3, 4], [0, 2, 3, 4], [0, 3, 4])


def who(pos, i):
    return [j for j, t in enumerate(TK) if pos[t][10 * i + 5] > 0]


def check_positions(mk, pt, want, w):
    pos = S12.positions12(mk, pt, {})
    assert [who(pos, i) for i in range(3)] == want
    assert np.allclose([pos[TK[j]][10 * i + 5] for i, js in enumerate(want) for j in js], w)


def test_positions_zr_zs_and_no_replacement_on_substituted_states(monkeypatch):
    mk = stub(monkeypatch, SEG)
    check_positions(mk, G12.make12(H4, "FA", rep=("zr", 5)), [[2, 3, 4], [0, 2, 3], [0, 3, 4]], [NT / 3] * 9)
    check_positions(mk, G12.make12(H4, "FA", rep=("zs", 5)), [[2, 3, 4], [2, 3, 4], [0, 3, 4]], [NT / 3] * 9)
    check_positions(mk, G12.make12(H4, "FB", rep=()), [[2], [0, 2], [0]], [NT / 3] * 4)


def test_positions_weights_wS_and_wS50_use_only_instruments_with_signal_and_sum_to_one(monkeypatch):
    mk = stub(monkeypatch, SEG)
    check_positions(mk, G12.make12(H4, "FB", wm="S", rep=()), [[2], [0, 2], [0]], [NT, NT / 2, NT / 2, NT])
    check_positions(mk, G12.make12(H4, "FB", wm="S50", rep=()), [[2], [0, 2], [0]], [NT / 2, NT / 2, NT / 2, NT / 2])
    check_positions(mk, G12.make12(H4, "FB", wm="S", rep=("zr", 5)), [[2, 3, 4], [0, 2, 3], [0, 3, 4]], [NT / 3] * 9)


def test_leverage_assertion_fires_on_weights_above_one(monkeypatch):
    mk = stub(monkeypatch, SEG)
    pt = G12.make12(H4, "FB", wm="S", rep=())
    S12.positions12(mk, pt, {})
    monkeypatch.setattr(S12, "hold_weight", lambda k, wm, places: 1.5 * NT / np.maximum(k, 1))     # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S12.positions12(mk, pt, {})
    with pytest.raises(AssertionError):
        S12.check_leverage(np.full((2, NT), 1.01))
    S12.check_leverage(np.full((2, NT), 1.0))


# ───────────── мягкий фильтр и неполный вход ─────────────
def check_soft_mult():
    assert list(S12.soft_mult(np.array([1, -1, 0, 1]), 0.25)) == [1.0, 0.25, 0.25, 1.0]


def test_soft_multiplier_known_answer_and_mutant_that_closes_the_position_is_caught(monkeypatch):
    check_soft_mult()
    monkeypatch.setattr(S12, "soft_mult", lambda flag, f: (np.asarray(flag) > 0) * 1.0)              # мутация: мягкий фильтр закрывает позицию вместо умножения на F
    assert caught(check_soft_mult)


def check_soft_positions_are_half_of_base_below_the_average():
    """Индекс ниже средней: позиция не закрыта и ровно вдвое меньше позиции без фильтра; на баре первого дня падения ещё действует флаг прошлой сессии (полный вес)."""
    mk, _ = synth_market(150, idx=idx_drop())
    spec = ("S4", "H1", 20, 2, "f0")
    soft, base = S12.positions12(mk, G12.make12(spec, "FC", sf=(20, 0.5)), {}), S12.positions12(mk, G12.make12(spec, "FC"), {})
    b = mk.bars["H1"][TK[0]]
    d0 = int(np.flatnonzero(b.day == mk.cal["D"][100])[0])                                           # первый бар дня падения индекса
    for t in TK:
        assert soft[t][d0] == base[t][d0]
        lo, hi = d0 + 9, d0 + 9 * 10
        assert np.allclose(soft[t][lo:hi], 0.5 * base[t][lo:hi])
    assert any((base[t][d0 + 9:d0 + 9 * 10] > 0).any() for t in TK)                                  # проверка не пуста: позиции в окне есть


def test_soft_filter_halves_weight_and_uses_last_completed_session_and_mutants_are_caught(monkeypatch):
    check_soft_positions_are_half_of_base_below_the_average()
    real = D.asof_flag
    monkeypatch.setattr(D, "asof_flag", lambda rd, rf, bd, strict: real(rd, rf, bd, False))        # мутация: множитель смотрит индекс текущей сессии
    assert caught(check_soft_positions_are_half_of_base_below_the_average)
    monkeypatch.undo()
    monkeypatch.setattr(S12, "soft_mult", lambda flag, f: (np.asarray(flag) > 0) * 1.0)             # мутация: позиция закрывается
    assert caught(check_soft_positions_are_half_of_base_below_the_average)


S_E5 = np.array([0, 1, 1, 1, 0, 1, 1.0])
F_E5 = np.array([1, -1, 1, 1, 1, 1, -1])


def check_entry_mult():
    m = S12.entry_mult(S_E5, F_E5, 0.5)
    assert list(m[[1, 2, 3, 5, 6]]) == [0.5, 0.5, 0.5, 1.0, 1.0]     # вход при индексе ниже средней — с весом 0,5 и без доращивания; следующий вход при индексе выше — полный вес, ниже его потом не режет


def test_entry_mult_known_answer_and_mutant_that_tops_up_is_caught(monkeypatch):
    check_entry_mult()
    monkeypatch.setattr(S12, "entry_mult", lambda s, flag, part: np.where(np.asarray(flag) > 0, 1.0, part))   # мутация: вес доращивается, когда индекс вернулся выше средней
    assert caught(check_entry_mult)


def test_entry_mult_in_positions_never_exceeds_half_for_entry_below_average(monkeypatch):
    mk = stub(monkeypatch, ([0],) * 3, mult=lambda j, n: S12.entry_mult(np.ones(n), np.where(np.arange(n) < 5, -1, 1), 0.5))
    pos = S12.positions12(mk, G12.make12(H4, "FE", e5=(50, 0.5)), {})
    assert pos[TK[0]][3] == 0.5 * NT / 3 and pos[TK[0]][25] == 0.5 * NT / 3                      # вход при индексе ниже средней: вес держится на 0,5 до выхода (бар 25 — индекс давно выше)


# ───────────── комиссия берётся с изменения веса ─────────────
def check_commission_on_weight_change():
    mk, _ = synth_market()
    pt = G12.make12(H4, "FB", wm="S", mf=(), rep=("zr", 17), n=2)
    pos = S12.positions12(mk, pt, {})
    wc, _ = R12.wides_on(mk, pt, {})
    changed = 0
    for j, t in enumerate(TK):
        p = np.r_[0.0, pos[t][:-1]]
        changed += int(((np.abs(np.diff(p)) > 0) & (p[1:] > 0) & (p[:-1] > 0)).sum())            # смена веса при открытой позиции (не вход и не выход)
        assert wc.C[:, j].sum() == pytest.approx(M.COMM * np.abs(np.diff(p, prepend=0.0)).sum(), rel=1e-9)
    assert changed > 0


def test_commission_is_charged_on_every_weight_change_and_mutant_without_it_is_caught(monkeypatch):
    check_commission_on_weight_change()
    real = M.bar_series

    def no_weight_fee(b, s, comm=M.COMM):
        r = real(b, s, comm)
        r["cost"] = real(b, (np.asarray(s) > 0) * 1.0, comm)["cost"]                           # мутация: комиссия — только за вход и выход, без смены веса
        return r
    monkeypatch.setattr(M, "bar_series", no_weight_fee)
    assert caught(check_commission_on_weight_change)


# ───────────── сквозное: тот же результат, что у прежнего кода круга 11 ─────────────
def test_positions12_equal_the_circle_11_code_for_plain_filter_and_selection_and_ranks_come_from_the_month_start():
    mk, _ = synth_market()
    old = G11.make(H4, "EA", "+mf50e", 3, mf=(50, "e"))
    new = S12.positions12(mk, G12.make12(H4, "FA", mf=(50, "e")), {})
    ref = S11.positions11(mk, old, {})
    assert all(np.array_equal(new[t], ref[t]) for t in ref)
    plain = S12.positions12(mk, G12.make12(H4, "FA"), {})
    assert all(np.array_equal(plain[t], S11.positions11(mk, G11.make(H4, "EA", "", 3), {})[t]) for t in ref)


def test_wides12_run_every_family_on_synthetic_market_with_dividend_base_has_same_positions():
    mk, _ = synth_market()
    cal = mk.cal["D"]
    svod = pd.DataFrame([(TK[0], pd.Timestamp(cal[250]), 1.0, pd.Timestamp(cal[200]), 1, 1)], columns=DIV.COLS)
    b = R9.Bundle(mk, "razrabotka", svod)
    allp = G12.all_by_name12()
    for n in (f"S4-H4-p40-m3-L-f0+{x}+dv" for x in ("mf50e+zr8+lm63top3wNu", "mf50e+lm63top3wS50", "mf50s25+lm63top3wS", "mf50e50+lm63top3wNu", "mf100e+lm63top4wNu")):
        dv, base = R12.wides12(b, allp[n]), R12.wides12(b, allp[n[:-3]])
        assert np.array_equal(dv[0].P, base[0].P) and dv[0].scale == base[0].scale == NT / allp[n].o("top") and R12.point_stats(dv[0])["wsum"] <= 1 + 1e-9


# ───────────── сетка ─────────────
def test_grid12_counts_names_neighbours_and_rules():
    pts, allp = G12.krug12(), G12.all_by_name12()
    names = [p.name for p in pts]
    old = set(G11.all_by_name11())
    assert len(set(names)) == len(names) and not set(names) & old
    assert {f: len(G12.family_nodes(f)) for f in G12.FAMILY_RU12} == {"FA": 24, "FB": 12, "FC": 12, "FD": 8, "FE": 9} and sum(len(G12.family_nodes(f)) for f in G12.FAMILY_RU12) == 65
    dv = G12.dv_points()
    assert all(p.strat == "S4" and p.dv == "dv" and p.name.endswith("+dv") for p in dv) and len(dv) + len([n for f in G12.FAMILY_RU12 for n in G12.family_nodes(f) if n in old]) == 65
    assert len(pts) == 2 * len(dv) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in allp for p in pts[len(dv):])
    h4 = "S4-H4-p40-m3-L-f0"
    nb = G12.neighbours_names
    assert nb(f"{h4}+mf100e+zr8+lm63top3wNu+dv") == [f"{h4}+mf100e+zr5+lm63top3wNu+dv", f"{h4}+mf100e+zr17+lm63top3wNu+dv"]
    assert nb(f"{h4}+mf100e+zs5+lm63top3wNu+dv") == [f"{h4}+mf100e+zs8+lm63top3wNu+dv"]
    assert nb(f"{h4}+mf100e+lm63top3wS+dv") == [f"{h4}+mf50e+lm63top3wS+dv", f"{h4}+mf200e+lm63top3wS+dv"]
    assert set(nb(f"{h4}+mf100s50+lm63top3wNu+dv")) == {f"{h4}+mf100s25+lm63top3wNu+dv", f"{h4}+lm63top3wNu+dv"}                    # F = 1 — основа без фильтра (есть в реестре)
    assert set(nb(f"{h4}+mf100s25+lm63top3wNu+dv")) == {f"{h4}+mf100s50+lm63top3wNu+dv", f"{h4}+mf100h+lm63top3wNu+dv"}              # F = 0 — точка mf100h
    assert nb(f"{h4}+mf100s25+lm63top3wS+dv") == [f"{h4}+mf100s50+lm63top3wS+dv"] and nb(f"{h4}+mf50s25+lm63top3wNu+dv") == [f"{h4}+mf50s50+lm63top3wNu+dv"]
    assert nb(f"{h4}+mf50e+lm63top4wNu+dv") == [f"{h4}+mf50e+lm63top3wNu+dv", f"{h4}+mf50e+lm63top5wNu+dv"] and nb(f"{h4}+mf200e+lm63top4wNu+dv") == []
    assert nb("S4-H1-p200-m4-L-f0+mf50e+lm63top3wNu+dv") == ["S4-H1-p200-m4-L-f0+mf100e+lm63top3wNu+dv"]
    assert nb(f"{h4}+mf100e50+lm63top3wNu+dv") == [f"{h4}+mf50e50+lm63top3wNu+dv", f"{h4}+mf200e50+lm63top3wNu+dv"]
    assert nb(f"{h4}+mf100s50+zr8+lm63top3wS+dv") == [f"{h4}+mf50s50+zr8+lm63top3wS+dv", f"{h4}+mf200s50+zr8+lm63top3wS+dv"]
    p = allp[f"{h4}+mf100e50+lm63top3wS+dv"]
    assert p.e5 == (100, 0.5) and p.wm == "S" and p.wts == "1/k" and allp[f"{h4}+mf100e+lm63top3wS50+dv"].wts == "1/k ≤ 50 %" and allp[f"{h4}+mf100s25+lm63top3wNu+dv"].sf == (100, 0.25)
    t = G11.twin_name(f"{h4}+mf100s50+lm63top3wNu+dv")
    assert t.endswith("+mf100s50+lm63top3wNu+exd") and allp[t].r9 == "exd" and t not in names
    assert G12.REF12 in allp and G12.S3_FIXED in allp


# ───────────── реестр ─────────────
SHA_FIRST_1488_LINES = "144ad507c041e79e293bd580c29df2789ee436fa2399df5a06dde6e24df7c813"       # sha256 заголовка и 1487 строк реестра в коммите 4a4705e57


def test_reestr_first_1487_rows_are_those_of_commit_4a4705e57_and_circle12_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    assert hashlib.sha256(b"\n".join(raw[:1488]) + b"\n").hexdigest() == SHA_FIRST_1488_LINES
    git = subprocess.run(["git", "show", "4a4705e57:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:1488] == raw[:1488]
    df = R.read_reestr_all()
    d_prev, d12 = R12.split12(df)
    if not len(d12):
        pytest.skip("круг 12 не посчитан")
    assert list(d12["name"]) == [p.name for p in G12.krug12()] and list(d12["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d12) + 1))
    assert d12[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and set(d12["fam"]) >= set(G12.FAMILY_RU12) and (d12["krug"] == 12).all()


def test_check12_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d12 = R12.split12(df)
    if not len(d12):
        pytest.skip("круг 12 не посчитан")
    assert C12.check12(df) == [] and C12.check_reestr12(d_prev, d12) == []
    k = d12.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C12.check_reestr12(d_prev, k)                                                            # мутант: K не по соседям
    assert C12.check_reestr12(d_prev, d12.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d12.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C12.check_reestr12(d_prev, a)                                                            # мутант: допуск не по правилу
    w = d12.copy()
    w.loc[w["name"].str.contains("wS50"), "wts"] = "1/N"
    assert C12.check_reestr12(d_prev, w)                                                            # мутант: у точек с весами wS50 стоят равные веса


def test_registry_weights_are_without_leverage_and_wS50_never_above_half():
    st = DOC12.load_stats()
    if not st:
        pytest.skip("круг 12 не посчитан")
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 1 + 1e-9
    w50 = {n: v for n, v in st.items() if "wS50" in n}
    assert w50 and all(v["wmax"] <= 0.5 + 1e-9 for v in w50.values())
    assert any(v["wmax"] > 0.5 for n, v in st.items() if "wS+" in n or n.endswith("wS"))              # wS без потолка доходит до 100 %: проверка не пуста


def test_run_krug12_refuses_second_run_and_cel_py_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 12).any():
        pytest.skip("круг 12 не посчитан")
    with pytest.raises(SystemExit):
        C12.cmd_run12()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты и сверка рядов ─────────────
def test_select12_ranks_by_kk_skips_opened_and_series_equal_to_opened_or_named_and_doc_is_narrow(monkeypatch):
    df = R.read_reestr_all()
    if not (df["krug"] == 12).any():
        pytest.skip("круг 12 не посчитан")
    opened = [p[1] for p in V.opened_pairs(12)]
    assert V.OPENED_BEFORE[12] == len(opened)
    nm, dropped = DOC12.select12(df, opened)
    r = DOC12.ranked(df)
    assert nm[DOC12.MAIN] == r.iloc[0]["name"] and r["admitted"].all() and len(set(nm.values())) == len(nm) and not set(nm.values()) & set(opened)
    assert all(df.set_index("name").loc[v, "fam"] in G12.FAMILY_RU12 or v in G12.family_nodes("FD") for k, v in nm.items() if k != DOC12.MAIN)
    real = DOC12.fingerprint
    same = lambda p: real(p) if Path(p).exists() else str(p)                                        # noqa: E731  (ряда нет — отпечаток заведомо свой: гипотетические открытия ниже)
    monkeypatch.setattr(DOC12, "fingerprint", same)
    nm2, _ = DOC12.select12(df, opened + [nm[DOC12.MAIN]])
    assert nm2[DOC12.MAIN] != nm[DOC12.MAIN]                                                        # открытая точка не называется
    twin = nm["семейство FC"]
    other = [x for x in opened if x != twin][0]
    monkeypatch.setattr(DOC12, "fingerprint", lambda p: "X" if Path(p).parent.name in (twin, other) else same(p))        # ряд кандидата побитно равен ряду открытой точки
    nm3, dropped3 = DOC12.select12(df, opened + [other])
    assert nm3["семейство FC"] != twin and any(n == twin and x == other for n, _, x in dropped3)
    monkeypatch.setattr(DOC12, "fingerprint", lambda p: str(p))                                     # мутация: побитное совпадение рядов не замечается
    nm4, _ = DOC12.select12(df, opened + [other])
    assert nm4["семейство FC"] == twin
    monkeypatch.undo()
    text, inside = DOC12.DOC12.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков
    assert text == DOC12.build(df)


def test_series_fingerprint_is_bitwise():
    a = DOC12.fingerprint(R.CEL / G12.REF12 / "daily.parquet")
    assert a == DOC12.fingerprint(R.CEL / G12.REF12 / "daily.parquet") and a != DOC12.fingerprint(R.CEL / "S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu" / "daily.parquet")


# ───────────── `--vorota` для точки круга 12 и двойника exd ─────────────
def open_kw(tmp_path, monkeypatch, s3, s4, kr=None):
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n07.12.2026,{s3},{s4},P-1\n", encoding="utf-8")
    svod = tmp_path / "svod.csv"
    svod.write_text("ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\nAFLT,2023-05-10,8.0,2023-04-01,1,,1\nAFLT,2026-03-02,7.0,2026-01-01,1,,1\n", encoding="utf-8")
    monkeypatch.setattr(DIV, "SVOD", svod)
    seen = []
    real = DIV.read_svod
    monkeypatch.setattr(DIV, "read_svod", lambda mode, path=None: (seen.append((mode, D._GATE["open"])), real(mode, path))[1])
    return seen, {"propusk": tmp_path / "propuska.csv", "vorota": tmp_path / "vorota.csv", "outroot": tmp_path / "vorota", "loader": None, "loader3": synth_gate_market,
                  "kr": pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01")) if kr is None else kr}


@pytest.mark.parametrize("rule", ["dv", "exd"])
def test_gate_opens_circle12_pair_and_exd_twin_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, rule):
    s3, s4 = f"S3-H1-N50-MN-L-f0+lm63top2wNu+{rule}", f"S4-H4-p40-m3-L-f0+mf100e+zr8+lm63top3wNu+{rule}"
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out, base = tmp_path / "vorota" / "1", "S4-H4-p40-m3-L-f0+mf100e+zr8+lm63top3wNu"
    for n in (s3, s4, f"{s4}.zach", base):
        assert (out / f"{n}.parquet").exists(), n
    bd = pd.read_csv(tmp_path / "vorota_bd.csv")
    assert set(bd["S4_base"]) == {base} and len(bd) == 3
    if rule == "dv":
        dv, b0 = R.load_series(out / f"{s4}.parquet")[0], R.load_series(out / f"{base}.parquet")[0]
        assert np.array_equal(dv.P, b0.P) and abs(dv.G - b0.G).sum() > 0                          # `dv`: позиции основы, доходность — с зачислением


def test_open_pair_refuses_unknown_circle12_name(tmp_path):
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+lm63top2wNu+exd", "S4-H4-p40-m3-L-f0+mf100e+zr8+lm63top3wNu+dv+x", propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+lm63top2wNu+exd", "S4-H4-p40-m3-L-f0+mf100e+zr9+lm63top3wNu+dv", propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
CEL_DIR = R.CEL
S3_FIX, S3_TWIN = G12.S3_FIXED, G12.S3_FIXED[:-2] + "exd"


def gate_market17(mode):
    """Синтетический рынок ворот на всех 17 бумагах (проверки шкалы `--check` усредняют по 17 бумагам; на трёх они не сходятся по построению)."""
    from test_trend_cel3 import mk3_from
    assert D.last_day(mode) == pd.Timestamp("2026-02-03")
    r = np.random.default_rng(5)
    closes = {t: 100 * np.exp(np.cumsum(r.normal(0.002, 0.004, 1400))) for t in D.TICKERS}
    return mk3_from(closes, closes["AFLT"], rate=pd.Series(0.08, index=pd.date_range("2019-01-01", "2026-03-01")), start="2020-06-01")[0]


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов, в неё дописаны синтетическое открытие точки круга 12 (с `dv`) и двойник `exd`; остальные папки рядов — ссылки на настоящие."""
    df = R.read_reestr_all()
    d12 = df[(df["krug"] == 12) & df["fam"].isin(G12.FAMILY_RU12)]
    if not len(d12):
        pytest.skip("круг 12 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    for p in CEL_DIR.iterdir():
        if p.name == "vorota":
            shutil.copytree(p, tmp / p.name)
        elif p.is_dir():
            (tmp / p.name).symlink_to(p)
        elif p.suffix in (".csv", ".json", ".md", ".jsonl"):
            shutil.copy(p, tmp / p.name)
    prepare_copy48(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    cand = [n for n in d12["name"] if n.endswith("+dv") and "+mf" in n and "+zr" not in n and "+zs" not in n and n.endswith("wNu+dv")]          # равные веса, мягкий фильтр: оборот на синтетике невысок (допуск сверки сделок в год абсолютный)
    cand.sort(key=lambda n: "e50+" not in n)                                                         # сначала неполный вход (mfLe50), потом остальные — по порядку реестра
    free = [n for n in cand if (S3_FIX, n) not in opened and (S3_TWIN, n[:-2] + "exd") not in opened]
    assert free, "в круге 12 не осталось точки с dv и двойником exd, не открытых в копии: фикстуре нужна новая точка"
    s4 = free[0]                                                                               # не зависит от того, какие пары открыты сейчас: берётся первая неоткрытая
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for rule, s3 in (("dv", S3_FIX), ("exd", S3_TWIN)):
            s4n = s4[:-2] + rule
            seen, kw = open_kw(tmp, mp, s3, s4n, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4n, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_itog_of_earlier_rounds_do_not_fail_after_circle12_opening_and_its_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + 2 and rows[1]["num"] == n
    nums = SV.cmd_svod(path=tmp / "svod.md")                                                          # сводка: знак разработки у двойника exd круга 12 не считается, точка с dv — считается
    assert nums["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-07 12:00:00")
    assert ctx["twin"] == n and (tmp / "itog3.md").exists()                                           # итог Т-007: у пары dv найден двойник exd
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []                                      # итоги Т-004 и Т-005 — по первым открытиям (17 и 47), дописанные их не меняют


def test_cel_check_stays_green_on_copy_with_circle12_opening_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[1]['num']}" in out


def test_check_catches_a_broken_copy_of_opening_series(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    import cel_kalchk as KC
    vorota = tmp / "vorota.csv"
    assert KC.check_vorota_k(vorota, tmp / "vorota_k.csv", V.read_dop(tmp / "vorota_dop.csv")[1], kr) == []
    rows_k = (tmp / "vorota_k.csv").read_text(encoding="utf-8").splitlines()
    bad = tmp / "vorota_k_bad.csv"
    bad.write_text("\n".join(rows_k[:-1] + [rows_k[-1].replace(",", ",9", 3)]) + "\n", encoding="utf-8")                  # мутация: испорчены числа последней строки
    assert KC.check_vorota_k(vorota, bad, V.read_dop(tmp / "vorota_dop.csv")[1], kr)
