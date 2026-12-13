"""Т-009, Л47: круг 18 (семейства MA–MD) — известный ответ на синтетике для каждого нового правила (ансамбль по длине канала `eg` / `ea`, градация сигналов `ug`, удержание `ks`, одна и две бумаги; плеча нет),
сетка, реестр (прежние 2013 строк равны коммиту 080a3703b), кандидаты (правило У6, условие на долю, сверка рядов), `--check`, `--vorota` для точек круга 18 и двойника `exd`, сводка / итоги / `--check` на копии файлов
с дописанным синтетическим открытием.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): сумма весов больше 1; `eg` даёт полный вес при одном длинном участнике из трёх; `ea` требует всех участников; участник
ансамбля берёт канал по незакрытому бару; выход участника не раз в день при `xd`; `ug` считает долю без полосы; `ks` держит четыре бумаги одновременно; `ks` закрывает выпавшую бумагу при пересмотре; одна бумага
получает вес больше 50 %; комиссия не берётся с изменения доли участников. Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
import shutil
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
import cel_cmd18 as C18  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc18 as DOC18  # noqa: E402
import cel_doc18c as DC18  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid17 as G17  # noqa: E402
import cel_grid18 as G18  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run18 as R18  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel11 import TK, synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S4_HY4, S4_11, S3_EO, free_s4_points  # noqa: E402

NT = 17
S4U, S4UX, S3F, S3X = G18.S4U, G18.S4UX, G18.S3F, G18.S3X
ALLP = G18.all_by_name18()


def node(fam, key, strat=None):
    """Узел семейства по подстроке имени (имя без `+dv` и единственное)."""
    got = [n for n in G18.family_nodes(fam) if key in n and (strat is None or ALLP[n].strat == strat)]
    assert len(got) == 1, (fam, key, got)
    return got[0]


MA_G, MA_A = node("MA", "NE40.50.60-MN-L-f0+eg"), node("MA", "NE40.50.60-MN-L-f0+ea")
MB_1, MB_3X = node("MB", "ug50+dm63"), node("MB", "ug40.50.60+xd")
MC_S4, MC_S3 = node("MC", "uDN50+ks", "S4"), node("MC", "f0+ks", "S3")
MD_S4_1, MD_S4_2, MD_S3_2 = node("MD", "top1", "S4"), node("MD", "top2", "S4"), node("MD", "top2", "S3")
BASE4, BASE3 = G18.to18(G16.base_point(S4U), bs=S4U), G18.to18(G16.base_point(S3F), bs=S3F)


# ───────────── ансамбль по длине канала: eg, ea, xd у каждого участника, закрытый бар ─────────────
PARTS = [np.array(x, float) for x in ([1, 1, 1, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0])]               # число длинных участников по барам: 1, 2, 3, 1, 0


def check_ens(monkeypatch, pt, share, sig):
    monkeypatch.setattr(S18, "ens_parts", lambda mk, p, cache=None: {TK[0]: PARTS})
    s, w = S18.ens_states(None, pt)[TK[0]]
    assert np.allclose(w, share) and list(s) == sig


def test_eg_ea_known_answer_and_mutants_are_caught(monkeypatch):
    third = [1 / 3, 2 / 3, 1, 1 / 3, 0]
    check_ens(monkeypatch, ALLP[MA_G], third, [True, True, True, True, False])                       # eg: 1/3 × доля длинных участников (один из трёх — 1/3, не полный вес)
    check_ens(monkeypatch, ALLP[MA_A], [1, 1, 1, 1, 0], [True, True, True, True, False])             # ea: полный вес места, если длинный хоть один
    real = S18.ens_share
    monkeypatch.setattr(S18, "ens_share", lambda parts, mode: np.max(np.array(parts, float), axis=0))   # мутация: eg даёт полный вес при одном длинном из трёх
    assert caught(check_ens, monkeypatch, ALLP[MA_G], third, [True, True, True, True, False])
    monkeypatch.setattr(S18, "ens_share", lambda parts, mode: np.min(np.array(parts, float), axis=0))   # мутация: ea требует всех участников
    assert caught(check_ens, monkeypatch, ALLP[MA_A], [1, 1, 1, 1, 0], [True, True, True, True, False])
    monkeypatch.setattr(S18, "ens_share", real)
    check_ens(monkeypatch, ALLP[MA_G], third, [True, True, True, True, False])


def check_xd(monkeypatch):
    day = np.repeat(np.arange(2), 4)
    b = mkbars(np.arange(1.0, 9.0), day=np.datetime64("2020-01-01") + day)
    st = {40: np.array([1, 1, 0, 0, 1, 0, 1, 1.0]), 50: np.array([1, 0, 0, 0, 0, 0, 0, 0.0])}
    monkeypatch.setattr(S13, "s3_channel", lambda mk, p, cache=None: {TK[0]: st[p.a]})
    mk = type("MK", (), {"bars": {"H1": {TK[0]: b}}})()
    pt = replace(ALLP[node("MA", "NE40.50.60-MN-L-f0+xd+eg")], ens=(40, 50))
    p40, p50 = S18.ens_parts(mk, pt)[TK[0]]
    assert list(p40) == [True, True, True, False, True, True, True, True]                            # выход участника — только на последнем баре сессии (бар 3): внутри сессии позиция держится
    assert list(p50) == [True, True, True, False, False, False, False, False]                        # у каждого участника своё состояние


def test_xd_applies_to_every_participant_and_mutant_is_caught(monkeypatch):
    check_xd(monkeypatch)
    monkeypatch.setattr(S15, "xe_state", lambda b, s, mode: np.asarray(s, float))                    # мутация: выход участников не раз в день
    assert caught(check_xd, monkeypatch)


CH_H, CH_C = np.full(70, 100.0), np.full(70, 100.0)
CH_H[17:22], CH_H[62], CH_C[62] = 105.0, 101.0, 101.0                                                 # старые максимумы: за 45 баров до бара 62, но не за 40; максимум бара 62 — его закрытие


def check_channel(monkeypatch=None):
    mk = type("MK", (), {"bars": {"H1": {TK[0]: mkbars(CH_C, h=CH_H, l=np.full(70, 99.0))}}})()
    p40, p45 = S18.ens_parts(mk, replace(ALLP[MA_G], ens=(40, 45)))[TK[0]]
    assert p40[62] and not p40[61]                                                                   # N = 40: окно 22…61 — максимум 100, закрытие 101 — вход на баре 62
    assert not p45.any()                                                                             # N = 45: окно 17…61 содержит 105 — входа нет


def test_ensemble_participant_channel_uses_closed_bars_only_and_mutant_is_caught(monkeypatch):
    check_channel()
    monkeypatch.setattr(S, "prev_max", lambda x, w: pd.Series(x).rolling(w).max().values)           # мутация: окно участника включает незакрытый (текущий) бар
    assert caught(check_channel)


# ───────────── градация сигналов ug ─────────────
def check_ug(monkeypatch):
    band = np.array([0, 1, 1, 1, 0, 0, 0, 0.0])
    ch = np.array([0, 0, 1, 1, 1, 0, 0, 0.0])
    monkeypatch.setattr(S18.R4, "states", lambda mk, pt, cache=None: {TK[0]: band})
    monkeypatch.setattr(S18, "donchian_n", lambda mk, pt, t, b, n, cache=None: ch)
    monkeypatch.setattr(S12, "flag_of", lambda mk, pt, length, t: np.array([1, -1, 1, 1, 1, 1, 1, 1]))   # на баре входа полосы индекс ниже средней, на баре входа канала — выше
    mk = type("MK", (), {"bars": {"H4": {TK[0]: mkbars(np.arange(1.0, 9.0))}}})()
    sig, w = S18.ug_states(mk, ALLP[MB_1])[TK[0]]
    assert list(sig) == [False, True, True, True, True, False, False, False]
    assert np.allclose(w, [0, 0.25, 0.75, 0.75, 0.5, 0, 0, 0])                                      # (вклад полосы 0,5 при неполном входе + вклад канала 1) / 2 участника; без полосы доля была бы 0 / 1 / 1 / 1


def test_ug_share_counts_band_and_channels_with_own_partial_entry_and_mutant_is_caught(monkeypatch):
    check_ug(monkeypatch)
    monkeypatch.setattr(S18, "ug_parts", lambda band, chans: list(chans))                            # мутация: доля без полосы
    assert caught(check_ug, monkeypatch)


# ───────────── места и веса: ks, число бумаг, плеч нет, комиссия ─────────────
REST = list(range(6, NT))
ORD2 = np.array([[0, 1, 2, 3, 4, 5] + REST, [3, 4, 5, 0, 1, 2] + REST], dtype=np.int64)             # ранг: месяц 0 — бумаги 0, 1, 2; месяц 1 — 3, 4, 5
SEG_KS = ([0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2, 3, 4], [0, 2, 3, 4], [2, 3, 4])                # бумаги с сигналом по блокам (10 баров); пересмотр отбора — на баре 30


def stub18(monkeypatch, seg, orders, split=30):
    """Рынок, состояния (бумага j с сигналом на блоке i по seg, доля 1) и ранг подставлены; месяц 1 — с бара split."""
    mk, _ = synth_market(120)
    n = len(mk.bars["H4"][TK[0]].c)
    assert n >= 10 * len(seg)

    def states(_mk, _pt, cache=None):
        return {t: (np.array([j in seg[min(b // 10, len(seg) - 1)] for b in range(n)]), np.ones(n)) for j, t in enumerate(TK)}
    monkeypatch.setattr(S16, "bar_states16", states)
    monkeypatch.setattr(S16, "month_ranks16", lambda _mk, _pt, grid: (orders, (np.arange(len(grid)) >= split).astype(np.int64), np.ones((len(orders), NT), bool), np.zeros((len(orders), NT))))
    return mk


def held_at(pos, bar):
    return {j for j in range(len(TK)) if pos[TK[j]][bar] > 0}


def check_ks(monkeypatch):
    mk = stub18(monkeypatch, SEG_KS, ORD2)
    pos = S18.positions18(mk, ALLP[MC_S4], {})
    assert [held_at(pos, 10 * i + 5) for i in range(6)] == [{0, 1, 2}] * 4 + [{0, 2, 3}, {2, 3, 4}]    # выпавшие из отбора 0, 1, 2 держатся до своего выхода; новые 3, 4 ждут свободного места
    assert max(len(held_at(pos, b)) for b in range(60)) == 3                                         # больше трёх бумаг одновременно не бывает
    assert pos[TK[3]][35] == 0 and pos[TK[2]][55] / NT == pytest.approx(1 / 3)
    base = S18.positions18(mk, BASE4, {})                                                            # без `ks` выпавшие бумаги закрываются при пересмотре
    assert [held_at(base, 10 * i + 5) for i in range(6)] == [{0, 1, 2}] * 3 + [{3, 4}] * 3


def test_ks_keeps_dropped_paper_until_its_own_exit_with_three_places_and_mutants_are_caught(monkeypatch):
    check_ks(monkeypatch)
    real = S18.alloc_ks
    monkeypatch.setattr(S18, "alloc_ks", lambda sig, ent, mi, order, places, pool: real(sig, ent, mi, order, places + 1, pool + 1))    # мутация: четыре бумаги одновременно
    assert caught(check_ks, monkeypatch)
    monkeypatch.setattr(S18, "alloc_ks", lambda sig, ent, mi, order, places, pool: S12._alloc(ent, mi, order, places, pool, True))      # мутация: выпавшая из отбора бумага закрывается при пересмотре
    assert caught(check_ks, monkeypatch)
    monkeypatch.setattr(S18, "alloc_ks", real)
    check_ks(monkeypatch)


def test_ks_keeps_paper_failing_absolute_momentum_and_max_held_counts_places(monkeypatch):
    sig = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], bool)
    ent = sig & np.array([[1, 1, 1, 1], [0, 1, 1, 1]], bool)                                         # во втором ключе бумага 0 не проходит условие, но держится
    order = np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64)                                   # во втором месяце бумага 0 выпала из отбора по рангу
    got = S18.alloc_ks(sig, ent, np.array([0, 1], np.int64), order, 3, 3).tolist()
    assert got == [[True, True, True, False], [True, True, True, False]]                             # бумага 0 держится; бумага 3 ждёт свободного места
    mk = stub18(monkeypatch, SEG_KS, ORD2)
    assert S18.max_held(mk, ALLP[MC_S4], {}) == 3 and S18.max_held(mk, BASE4, {}) == 3


def weights(monkeypatch, pt, seg=([0, 1, 2],)):
    mk = stub18(monkeypatch, seg, ORD2[:1], split=10 ** 6)
    pos = S18.positions18(mk, pt, {})
    return [max(pos[t]) / NT for t in TK]


def check_md(monkeypatch):
    assert weights(monkeypatch, ALLP[MD_S4_1]) == pytest.approx([0.5, 0, 0, 0, 0, 0])                # одна бумага — 50 % капитала (остальное в деньгах)
    assert weights(monkeypatch, ALLP[MD_S4_2]) == pytest.approx([0.5, 0.5, 0, 0, 0, 0])              # две — по 50 %
    assert weights(monkeypatch, BASE4) == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0, 0, 0])              # три — по 1/3
    assert S18.scale18(ALLP[MD_S4_1]) == S18.scale18(ALLP[MD_S4_2]) == 8.5 and S18.scale18(BASE4) == pytest.approx(NT / 3)


def test_md_one_paper_gets_half_of_capital_not_more_and_mutants_are_caught(monkeypatch):
    check_md(monkeypatch)
    monkeypatch.setattr(S18, "place_weight", lambda n: NT / n)                                       # мутация: одна бумага получает 100 %
    assert caught(check_md, monkeypatch)
    monkeypatch.setattr(S18, "place_weight", lambda n: 1.5 * NT / n)                                 # мутация: сумма весов больше 1
    with pytest.raises(AssertionError):
        S18.positions18(stub18(monkeypatch, ([0, 1, 2],), ORD2[:1], split=10 ** 6), BASE4, {})
    monkeypatch.undo()


def check_cost(monkeypatch):
    mk = stub18(monkeypatch, SEG_KS, ORD2)
    bars = mk.bars[ALLP[MA_G].tf][TK[0]]
    n = len(bars.c)
    share = np.where(np.arange(n) < 10, 1 / 3, 2 / 3)                                                # доля участников 1/3 → 2/3 на баре 10 (позиция бумаги не закрывается)
    monkeypatch.setattr(S18, "states18", lambda _mk, _pt, cache=None: {TK[0]: (np.ones(n, bool), share)})
    pos = S18.positions18(mk, ALLP[MA_G], {})
    sr = M.bar_series(bars, pos[TK[0]])
    d = bars.didx[11]                                                                                # позиция бара 11 — состояние бара 10
    assert pos[TK[0]][5] / NT == pytest.approx(1 / 9) and pos[TK[0]][15] / NT == pytest.approx(2 / 9)
    assert sr["entries"][d] == 0 and sr["cost"][d] == pytest.approx(M.COMM * NT / 9)                 # комиссия — с изменения доли участников, не только за вход и выход


def test_commission_follows_share_change_and_mutant_is_caught(monkeypatch):
    check_cost(monkeypatch)
    real = M.bar_series
    monkeypatch.setattr(M, "bar_series", lambda b, s, comm=M.COMM: {**real(b, s, comm), "cost": comm * real(b, s, comm)["entries"]})        # мутация: комиссия только за вход
    assert caught(check_cost, monkeypatch)


# ───────────── прежние точки не меняются; плеча нет ─────────────
def test_positions18_reproduces_prior_points_and_single_participant_ensemble_equals_base():
    mk, _ = synth_market(320)
    for pt in (BASE3, BASE4):
        old, new = S16.positions16(mk, pt, {}), S18.positions18(mk, pt, {})
        assert old.keys() == new.keys() and all(np.array_equal(old[t], new[t]) for t in old)
    for ew in ("g", "a"):
        new = S18.positions18(mk, replace(BASE3, ens=(50,), ew=ew), {})                              # ансамбль из одного участника — S3f
        assert all(np.array_equal(S16.positions16(mk, BASE3, {})[t], new[t]) for t in new)


def test_all_circle18_kinds_have_no_leverage_weight_at_most_half_and_places_not_exceeded():
    mk, _ = synth_market(320)
    for n in (MA_G, MA_A, node("MA", "NE50.75.100-MN-L-f0+xd+ea"), MB_1, MB_3X, MC_S4, MC_S3, MD_S4_1, MD_S4_2, MD_S3_2, node("MD", "top1", "S3")):
        pt = ALLP[n]
        wc, _ = R13.wides_on(mk, pt, {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and (np.abs(wc.P) > 0).any() and np.abs(wc.P).max() / NT <= 0.5 + 1e-9, n
        assert wc.scale == S18.scale18(pt) and S18.max_held(mk, pt, {}) <= pt.o("top"), n


# ───────────── сетка ─────────────
def test_grid18_counts_names_neighbours_and_rules():
    pts, old = G18.krug18(), set(G17.all_by_name17())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 54 and not set(names) & old and max(len(n) for n in names) <= 58
    assert {f: len(G18.family_nodes(f)) for f in G18.FAMILY_RU18} == {"MA": 12, "MB": 4, "MC": 4, "MD": 4}
    assert len(G18.dv_points()) == 30 and all(p.dv == "dv" and p.name.endswith("+dv") for p in G18.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[30:])
    mau = G18.family_nodes(G18.MAU)
    assert len(mau) == 6 and {(ALLP[n].a, bool(ALLP[n].xe)) for n in mau} == {(40, False), (45, False), (55, False), (60, False), (75, False), (100, True)} and all(n not in old for n in mau)
    nb = G18.neighbours_names
    sets = [node("MA", f"NE{s}-MN-L-f0+xd+eg") for s in ("40.50.60", "45.50.55", "50.75.100")]
    assert all(set(nb(x)) == set(sets) - {x} for x in sets) and ALLP[MA_G].ens == (40, 50, 60) and ALLP[MA_G].ew == "g" and ALLP[MA_A].ew == "a" and not ALLP[MA_G].xe     # три набора друг для друга при том же весе и режиме
    assert ALLP[sets[0]].xe == "xd" and G18.base_of(MA_G) == S3F and G18.base_of(sets[0]) == S3X and {ALLP[n].bs for n in G18.family_nodes("MA")} == {S3F, S3X}
    assert nb(MB_1) == [node("MB", "ug40.50.60+dm63")] and ALLP[MB_1].ug == (50,) and ALLP[MB_3X].ug == (40, 50, 60) and ALLP[MB_1].dn == 0 and ALLP[MB_1].e5 == (100, 0.5) and G18.base_of(MB_3X) == S4UX
    assert all(nb(n) == [] and ALLP[n].ks for n in (MC_S4, MC_S3)) and [ALLP[n].bs for n in G18.family_nodes("MC")] == list(G18.BASES.values())
    assert nb(MD_S4_1) == [MD_S4_2] and set(nb(MD_S4_2)) == {MD_S4_1, S4U} and ALLP[MD_S4_1].o("top") == 1 and ALLP[MD_S3_2].o("top") == 2 and set(nb(MD_S3_2)) == {node("MD", "top1", "S3"), S3X}
    assert G18.base_of(S4U) is None and G11.twin_name(MA_G).endswith("+exd") and ALLP[G11.twin_name(MA_G)].r9 == "exd" and G11.twin_name(MA_G) not in names


# ───────────── реестр ─────────────
OLD_LINES = 2014                                                              # заголовок и 2013 строк реестра в коммите 080a3703b
SHA_OLD = "acb11a6b27d735bddede6ba953dcff6082d97914499812d5e33f68231ab96486"       # sha256 заголовка и 2013 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2013_rows_are_those_of_commit_080a3703b_and_circle18_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "080a3703b:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d18 = R18.split18(R.read_reestr_all())
    if not len(d18):
        pytest.skip("круг 18 не посчитан")
    assert list(d18["name"]) == [p.name for p in G18.krug18()] and list(d18["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d18) + 1))
    assert d18[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d18["krug"] == 18).all()
    assert set(d18["fam"]) == set(G18.FAMILY_RU18) | {f + "0" for f in G18.FAMILY_RU18} | {G18.MAU}


def test_check18_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d18 = R18.split18(df)
    if not len(d18):
        pytest.skip("круг 18 не посчитан")
    assert C18.check18(df) == [] and C18.check_reestr18(d_prev, d18) == []
    k = d18.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C18.check_reestr18(d_prev, k)                                                            # мутант: K не по соседям
    assert C18.check_reestr18(d_prev, d18.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d18.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C18.check_reestr18(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d18.copy()
    s.loc[s["name"].str.startswith("S3-") & s["name"].str.endswith("+dv"), "strat"] = "S4"
    assert C18.check_reestr18(d_prev, s)                                                            # мутант: S3 записана как S4


def test_registry_weights_have_no_leverage_cap_half_and_places_are_not_exceeded():
    st = DOC18.load_json(R18.VOL18)
    if not st:
        pytest.skip("круг 18 не посчитан")
    assert {p.name for p in G18.krug18()} <= set(st) and set(G18.BASES.values()) <= set(st)
    assert max(v["wsum"] for v in st.values()) <= 1 + 1e-9 and max(v["wmax"] for v in st.values()) <= 0.5 + 1e-9
    assert any(v["wsum"] > 0.3 for v in st.values()) and all(v["sel_runs"] > 0 for v in st.values())                    # проверка не пуста
    assert all(st[n]["wmax"] > 0.49 for n in (MD_S4_1, MD_S4_2, MD_S3_2)) and all(st[n]["maxn"] == 3 for n in G18.family_nodes("MC"))   # потолок 50 % на бумагу достигается; `ks` — три бумаги на барах
    bad = {n: {**v, "maxn": 4} for n, v in st.items() if n in G18.family_nodes("MC")}
    assert C18.check_stats18([ALLP[n] for n in bad]) == [] and not [x for x in bad if st[x]["maxn"] > ALLP[x].o("top")]


def test_run_krug18_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 18).any():
        pytest.skip("круг 18 не посчитан")
    with pytest.raises(SystemExit):
        C18.cmd_run18()
    for p in (ROOT / "scripts" / "trend").glob("cel*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


# ───────────── кандидаты ─────────────
def test_select18_roles_follow_the_card_condition_and_overlap_rule_replaces_candidate(monkeypatch, tmp_path):
    df = R.read_reestr_all()
    if not (df["krug"] == 18).any():
        pytest.skip("круг 18 не посчитан")
    opened = V.opened_pairs(18)
    assert V.OPENED_BEFORE[18] == len(opened) == 86
    named, dropped, over, none = DOC18.select18(df, opened)
    by, roles = df.set_index("name"), {r: (s, f, need) for r, s, f, need in DOC18.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named) and not none
    for role, n in named.items():
        strat, fam, need = roles[role]
        gain = by.loc[n, "wr_t"] - by.loc[G18.base_of(n), "wr_t"]
        assert ALLP[n].strat == strat and n in G18.family_nodes(fam) and by.loc[n, "admitted"] and n not in {x for p in opened for x in p}
        assert (gain >= DOC18.MIN_GAIN - 1e-9) if need else True                                # MA, MB — без условия на долю, MC, MD — не меньше 0,1 п. п.
    assert all(not (sh >= DOC14.OVERLAP and c >= DOC14.OVERLAP) for x, sh, c in filter(None, over.values()))
    role = next(r for r in named if roles[r][0] == "S4")
    main = named[role]
    for n in set(df["name"]) | {x for p in opened for x in p}:                                                   # ряды-заглушки: сверка идёт по именам, а не по содержимому
        (tmp_path / n).mkdir()
        shutil.copy(R.CEL / S4U / "daily.parquet", tmp_path / n / "daily.parquet")
    name_of = lambda p: Path(p).parent.name                                                                      # noqa: E731
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.995) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    named2, dropped2, _, _ = DOC18.select18(df, opened, root=tmp_path)
    assert named2.get(role) != main and any(n == main and sh == 0.995 and c == 0.995 for n, _, _, sh, c in dropped2)        # доля ≥ 0,99 и корреляция ≥ 0,99 — следующий в семействе
    monkeypatch.setattr(DOC14, "overlap", lambda a, b: (0.995, 0.5) if main in (name_of(a), name_of(b)) else (0.5, 0.5))
    assert DOC18.select18(df, opened, root=tmp_path)[0][role] == main                                            # одного показателя мало: нужны оба


def test_gains_condition_and_roles_of_circle18():
    nr = pd.DataFrame({"name": list("abcd"), "wr_t": [50.10, 50.09, 49.0, 52.0], "wr_base": [50.0, 50.0, 50.0, 50.0]})
    assert list(DOC18.gains(nr)["name"]) == ["a", "d"]                                                          # ровно +0,1 — проходит, +0,09 и отрицательная разность — нет
    assert [(f, need) for _, _, f, need in DOC18.ROLES] == [("MA", False), ("MC", True), ("MD", True), ("MB", False), ("MC", True), ("MD", True)]


def test_ma_participant_names_blocks_and_mc_position_stats(tmp_path):
    assert DC18.part_name(50, False) == S3F and DC18.part_name(50, True) == S3X and DC18.part_name(60, True) == "S3-H1-N60-MN-L-f0+xd+dm63a63top3wNu+dv"
    assert DC18.parts_of(ALLP[MA_G]) == [DC18.part_name(n, False) for n in (40, 50, 60)] and DC18.parts_of(ALLP[node("MA", "NE45.50.55-MN-L-f0+xd+ea")])[1] == S3X
    from test_trend_cel14 import synth_wide
    p = synth_wide(tmp_path / "a.parquet", np.array([3, 4, 5, 9, 10, 20]), np.full(40, 0.01))
    assert DC18.position_stats(p) == (1, 6 / 40, 2.0, 3)                                                       # три позиции (дни 3–5, 9–10, 20), шесть дней, одна бумага


def test_doc18_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 18).any():
        pytest.skip("круг 18 не посчитан")
    text, inside = DOC18.DOC18.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC18.build(df)
    for part in ("Участники ансамблей MA отдельно", "разброс Шарпа участников", "Дни полного выхода", "наибольшее число бумаг одновременно", "Σвес%", "Шарп по годам", "15-21", "Δприб", "Шnext", "Г26", "Г29"):
        assert part in text, part
    assert "Сочетаний по перечню 24" in text and all(f"{f}01" in text for f in G18.FAMILY_RU18)


# ───────────── `--vorota`: S4 круга 18 с S3f и S3 кругов 15–18; S3 круга 18 с S4u и S4 кругов 11–18; двойник exd ─────────────
S3_N60X = "S3-H1-N60-MN-L-f0+xd+dm63a63top3wNu+dv"
S4_LE40X = "S4-H4-p40-m3-L-f0+mf100e50+uDN40+xd+dm63a63top3wNu+dv"


@pytest.mark.parametrize("s3,s4", [(S3F, MB_3X), (S3F, MC_S4), (S3F, MD_S4_1), (S3F, MB_1), (S3_N60X, MD_S4_2), (S3_EO, MC_S4), (S3X, MB_3X), (MA_G, S4U), (MC_S3, S4U), (MD_S3_2, S4U), (MA_A, S4_11),
                                   (MA_G, S4_HY4), (MC_S3, S4_LE40X), (G11.twin_name(MA_G), G11.twin_name(S4U)), (G11.twin_name(S3F), G11.twin_name(MB_3X)), (G11.twin_name(MC_S3), G11.twin_name(MD_S4_1))])
def test_gate_opens_circle18_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle18_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3F, f"{MD_S4_1}+x"), ("S3-H1-NE40.50.77-MN-L-f0+eg+dm63a63top3wNu+dv", S4U), (MA_G, MC_S3), (MD_S4_1, S4U)):                    # неизвестное имя, набор вне сетки, S3 + S3, S4 на месте S3
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


# ───────────── сводка, итоги и `--check` на копии файлов с дописанным открытием ─────────────
@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 круга 18 с S3f (две пары) и двойник `exd` второй пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии
    (явная проверка); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d18 = df[(df["krug"] == 18) & df["fam"].isin(G18.FAMILY_RU18)]
    if not len(d18):
        pytest.skip("круг 18 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    twin = G11.twin_name
    s4_free = [n for n in d18["name"] if n.startswith("S4-") and (S3F, n) not in opened and (twin(S3F), twin(n)) not in opened]
    s4_free = free_s4_points(tmp_path_factory, kr, s4_free)                                          # точки, чья синтетическая пара проходит допуск сверки `tpy_k` (помощник теста круга 16)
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


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle18_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-08 12:00:00")      # пара круга 18 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle18_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
