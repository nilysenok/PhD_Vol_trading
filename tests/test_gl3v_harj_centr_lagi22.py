"""HARJ-CENTR, К4: допустимые лаги клетки — любые целые 1…22 (раньше — шесть из {1, 2, 3, 5, 10, 22}). (а) все лаги 1…22 принимаются, 0, 23, повторы, неупорядоченные и нецелые — отказ; (б) id вида `J2-5-7-10` разбирается и пишется туда и обратно;
(в) лаги 4, 7, 15 (и все 1…22) не смотрят вперёд и не идут через границу бумаг, движок восстанавливает цель точно; (г) окно дефектного дня — по наибольшему лагу клетки (22 → 23 строки, иначе 22); (д) пул соседей — отдельная константа, не равная пулу
допустимых лагов: добавляется лаг только из {1, 2, 3, 5, 10, 22}, удаляется любой свой; (е) пример сетки с лагами 4, 7, 15 разворачивается без счёта и без чтения реестра; (ж) клетка по умолчанию даёт ряды K11.Jl15 побитно.
Мутанты: пул допустимых лагов — прежние шесть; лаг 22 запрещён; лаг 0 разрешён; нецелый лаг; пул соседей = пул допустимых; удаление только из пула соседей."""
from __future__ import annotations

import csv
import io
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_setka as ST, ct_shagi as SH, ct_sosedi as N, ct_spec as S
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from tests.test_gl3v_harj_centr_kit import cell, check_exact, killed_assert, load_mutant, must_raise, synth
from tests.test_gl3v_harj_centr_lagi import check_pit, eq

SP, NM = "models_v2.gl3v.harj_centr.ct_spec", "models_v2.gl3v.harj_centr.ct_sosedi"
PRIMER = S.ROOT / "tmp/harj_centr_k4/SETKA_primer.json"
PRIMER_IDS = ["K12.L6250.J0.W66.U100", "K12.L6250.J4.W66.U100", "K12.L6250.J7.W66.U100", "K12.L6250.J15.W66.U100", "K12.L6250.J4-7.W66.U100", "K12.L6250.J4-15.W66.U100", "K12.L6250.J7-15.W66.U100",
              "K12.L6250.J4-7-15.W66.U100", "K12.L6250.J4-7-15.W60.U100", "K12.L6250.J4-7-15.W60.U105", "K12.L6250.J4-7-15.W66.U105"]


def check_allowed(Sm) -> None:
    """Допустимые лаги — целые 1…22 в возрастающем порядке без повторов."""
    for lagi in [(k,) for k in range(1, 23)] + [(4, 7, 15), (2, 5, 7, 10), tuple(range(1, 23)), ()]:
        try:
            Sm.check_cell(Sm.Kl("K99.T", 0.5, lagi, 66, 1.0))
        except SystemExit as e:
            raise AssertionError(f"допустимый набор лагов {lagi} отвергнут: {e}") from e
    for bad in ((0,), (23,), (-1,), (100,), (2, 1), (3, 3), (2.0,), (1, 22, 23)):
        must_raise(SystemExit, Sm.check_cell, Sm.Kl("K99.T", 0.5, bad, 66, 1.0))


def test_allowed_lags_are_1_to_22():
    check_allowed(S)
    assert S.LAGS == tuple(range(1, 23))


def test_cell_id_roundtrip_with_new_lags():
    cid = S.make_id(12, 0.625, (2, 5, 7, 10), 66, 1.0)
    assert cid == "K12.L6250.J2-5-7-10.W66.U100" and S.key_of_id(cid) == (0.625, (2, 5, 7, 10), 66, 1.0)
    c = S.check_cell(S.Kl(cid, 0.625, (2, 5, 7, 10), 66, 1.0))
    row = next(csv.DictReader(io.StringIO(S.kletki_text([c]))))
    assert S.parse_cell(row, 12) == c and c.jcols == ("jump", "jump_lag2", "jump_lag5", "jump_lag7", "jump_lag10") and c.param == 9


def test_primer_with_lags_4_7_15_expands_without_counting():
    reg = S.DOCS / "REESTR.csv"
    before = reg.read_bytes() if reg.exists() else None
    cells = ST.expand(json.loads(PRIMER.read_text(encoding="utf-8")))
    assert [c.id for c in cells] == PRIMER_IDS
    assert [c.lagi for c in cells[:8]] == [(), (4,), (7,), (15,), (4, 7), (4, 15), (7, 15), (4, 7, 15)]
    assert (reg.read_bytes() if reg.exists() else None) == before  # развёртка реестр не трогает


def test_lags_4_7_15_and_all_1_22_use_only_past_and_own_ticker():
    p = synth(0.5, (1,), end="2016-12-30", tickers=("AFLT", "ALRS", "HYDR"))
    check_pit(CD, p, lags=(4, 7, 15))
    check_pit(CD, p, lags=tuple(range(1, 23)))


def test_known_answer_lags_4_7_15():
    """Цель синтетики — точная функция признаков с этими лагами: движок восстанавливает её до 1e-6."""
    for lagi in ((4,), (7, 15), (4, 7, 15), (21,)):
        check_exact(CD, synth(0.5, lagi), cell(0.5, lagi))


def check_win_sets(p: pd.DataFrame, sets: tuple) -> None:
    t = "AFLT"
    ix = np.flatnonzero((p["ticker"] == t).to_numpy())
    j, h = 200, 5
    days = pd.DataFrame({"ticker": [t], "date": [p["date"].to_numpy()[ix[j]]]})
    for lagi in sets:
        c = cell(0.5, lagi)
        want = np.zeros(len(ix), bool)
        want[j:j + (23 if 22 in lagi else 22)] = True  # правило `pd_spec.py:58` по наибольшему лагу клетки
        want[j - h] = True
        assert eq(D.defect_flags(p, days, c, h)[ix], want), f"лаги {lagi}: окно дефектного дня не по наибольшему лагу"
        assert all(flag_row for flag_row in want[[j + k for k in lagi]]), f"лаги {lagi}: признак лага не покрыт окном"


def test_defect_window_follows_largest_lag_for_every_lag():
    assert all(cell(0.5, (k,)).win_rows == (23 if k == 22 else 22) for k in S.LAGS)
    assert cell(0.5, (4, 7, 15)).win_rows == 22 and cell(0.5, (4, 22)).win_rows == 23
    check_win_sets(synth(0.5, (1,), end="2015-12-31", tickers=("AFLT", "ALRS")), ((4,), (7, 15), (21,), (22,), (4, 7, 15, 22)))


def key_set(key: tuple) -> dict:
    return {ax: k for ax, k in N.neighbors(key)}


def check_pool(Nm, Sm) -> None:
    """Пул соседей — отдельная константа {1, 2, 3, 5, 10, 22}, не равная пулу допустимых; добавляется лаг только из него, удаляется любой свой."""
    assert tuple(Nm.LAGS_SOSEDI) == (1, 2, 3, 5, 10, 22) and tuple(Nm.LAGS_SOSEDI) != tuple(Sm.LAGS)
    ns = {ax: k for ax, k in Nm.neighbors((0.625, (4, 7, 15), 66, 1.0))}
    assert {a for a in ns if a.startswith("+л")} == {f"+л{x}" for x in (1, 2, 3, 5, 10, 22)}, "добавлять можно только лаги пула соседей"
    assert {a for a in ns if a.startswith("−л")} == {"−л4", "−л7", "−л15"}, "удалять можно любой свой лаг (в том числе вне пула)"
    assert ns["−л15"][1] == (4, 7) and ns["+л10"][1] == (4, 7, 10, 15) and ns["+л22"][1] == (4, 7, 15, 22)
    assert len(ns) == 2 + 2 + 2 + 6 + 3  # λ ±, окно ±, k_up ±, добавления, удаления; остальные оси — как было


def test_neighbor_pool_is_separate_from_allowed_lags():
    check_pool(N, S)
    assert len(N.neighbors(S.BASE_KEY)) == 12  # у K11.Jl15 по-прежнему 12 соседей
    assert key_set((0.625, (4,), 66, 1.0))["−л4"][1] == ()


def test_mutants_of_allowed_lags_caught():
    for old, new, tag in (("LAGS = tuple(range(1, 23))", "LAGS = (1, 2, 3, 5, 10, 22)", "six"), ("LAGS = tuple(range(1, 23))", "LAGS = tuple(range(1, 22))", "no22"),
                          ("LAGS = tuple(range(1, 23))", "LAGS = tuple(range(0, 23))", "zero"), ("type(k) is not int or k not in LAGS", "k not in LAGS", "float")):
        assert killed_assert(check_allowed, load_mutant(SP, old, new, tag)), f"мутант {tag} не пойман"


def test_mutants_of_neighbor_pool_caught():
    assert killed_assert(check_pool, load_mutant(NM, "LAGS_SOSEDI = (1, 2, 3, 5, 10, 22)", "LAGS_SOSEDI = S.LAGS", "poolall"), S)
    assert killed_assert(check_pool, load_mutant(NM, "k)) for x in lagi]", "k)) for x in lagi if x in LAGS_SOSEDI]", "rempool"), S)
    assert killed_assert(check_pool, load_mutant(NM, "LAGS_SOSEDI = (1, 2, 3, 5, 10, 22)", "LAGS_SOSEDI = (1, 2, 3, 5, 10)", "pool5"), S)


def test_default_cell_still_reproduces_k11_jl15_bitwise():
    SH.reset()
    res = SH.control(12)  # клетка по умолчанию, движок с новыми лагами: dev, full, тест 2019 × три горизонта = готовые ряды POD/K11
    SH.reset()
    assert len(res) == 9 and all(res.values()), f"не побитно: {[k for k, v in res.items() if not v]}"
