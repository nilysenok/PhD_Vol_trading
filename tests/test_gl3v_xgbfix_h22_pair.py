"""Лист H22, круг 2, П10: известные ответы для доли «не лучше» и дельты в парном бутстрапе, требуемой точки (`xgbfix/h22_pair`); мутанты — копии модуля во временном каталоге.

Мутанты: «не лучше» со знаком наоборот, (k+1)-е наибольшее значение заменено k-м, дельта с обратной базой. Замена обязана найтись (`mutant` падает, если фрагмента нет).
"""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.xgbfix import h22_boot as B
from models_v2.gl3v.xgbfix import h22_pair as PR
from tests.test_gl3v_xgbfix_h22_d1 import year_panel
from tests.test_gl3v_xgbfix_h22_mut import mutant


def assert_not_better_known(mod) -> None:
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 2.0, 1.0, 5.0])
    assert mod.not_better(a, b) == 0.5  # строки 2 (ничья) и 3 (a > b) — «не лучше»; 1 и 4 — лучше
    assert mod.not_better(b, a) == 0.75  # обратный порядок: ничья остаётся «не лучше»
    assert mod.not_better(a, a) == 1.0
    assert mod.not_better(np.array([1.0, np.nan]), np.array([2.0, 2.0])) == 0.0  # нечисловая выборка в числитель не входит, знаменатель — все


def test_not_better_known_answer() -> None:
    assert_not_better_known(PR)


def assert_needed_known(mod) -> None:
    x = np.arange(1.0, 101.0)  # B = 100, порог 10 % → k = 10 разрешённых выборок ≥ цели; (k+1)-е наибольшее = 90
    assert mod.needed_point(x, point=2.0, goal=1.0, max_share=0.10) == pytest.approx(2.0 / 90.0)
    # открытая граница: при s = goal / x_(k+1) выборок ≥ цели ровно k + 1 (одна равна цели) — на точке ниже их k
    s = 1.0 / 90.0
    assert np.count_nonzero(x * s * 1.0000001 >= 1.0) == 11 and np.count_nonzero(x * s * 0.9999999 >= 1.0) == 10
    y = np.full(10, np.nan)
    y[0] = 5.0  # B = 10, k = 1: конечное значение одно, не больше k — любая точка
    assert mod.needed_point(y, point=1.0, goal=1.0, max_share=0.10) == float("inf")


def test_needed_point_known_answer() -> None:
    assert_needed_known(PR)


def test_delta_pct_and_summary_known_answer() -> None:
    a, b = np.array([0.9, 1.0, 1.1, 1.2]), np.array([1.0, 1.0, 1.0, 1.0])
    assert np.allclose(PR.delta_pct(a, b), [-10.0, 0.0, 10.0, 20.0])
    s = PR.delta_summary(a, b)
    assert s["B"] == 4 and s["share_not_better"] == 0.75 and s["n_invalid"] == 0 and s["p50"] == pytest.approx(5.0)
    s2 = PR.delta_summary(np.array([1.0, np.nan, 2.0]), np.array([1.0, 1.0, 1.0]))
    assert s2["n_invalid"] == 1 and s2["B"] == 3


MUT = [
    ("ne_luchshe_naoborot", "np.count_nonzero(a >= b)", "np.count_nonzero(a <= b)"),
    ("delta_obratnaya_baza", "np.asarray(a, float) / np.asarray(b, float)", "np.asarray(b, float) / np.asarray(a, float)"),
    ("k_vmesto_k_plus_1", "point * goal / xs[k]", "point * goal / xs[k - 1]"),
]


def test_not_better_mutant_is_caught(tmp_path) -> None:
    assert_not_better_known(PR)
    with pytest.raises(AssertionError):
        assert_not_better_known(mutant(tmp_path, PR, *MUT[0][1:]))


def test_delta_mutant_is_caught(tmp_path) -> None:
    m = mutant(tmp_path, PR, *MUT[1][1:])
    a, b = np.array([0.9, 1.1]), np.array([1.0, 1.0])
    assert np.allclose(PR.delta_pct(a, b), [-10.0, 10.0])
    assert not np.allclose(m.delta_pct(a, b), [-10.0, 10.0])


def test_needed_point_mutant_is_caught(tmp_path) -> None:
    assert_needed_known(PR)
    with pytest.raises(AssertionError):
        assert_needed_known(mutant(tmp_path, PR, *MUT[2][1:]))


def test_stars_m17_of_a_equals_p4_stream_bitwise_and_pair_known() -> None:
    """Поток выборок пары тот же, что у П4: М17* ряда a — побитно `h22_boot.dates`; при b ≡ a доля «не лучше» равна 1, а дельта — нулю на каждой выборке."""
    Lp = year_panel((4, 5, 4)).assign(rv=1.0)
    ref = B.dates(Lp, 3, 700, B.SEED)
    st = PR.stars(Lp, block=3, n=700)
    assert all(len(v) == 700 for v in st.values())
    assert np.array_equal(st["m17_a"], st["m17_b"]) and np.array_equal(st["d1_a"], st["d1_b"])
    assert PR.not_better(st["m17_a"], st["m17_b"]) == 1.0 and np.all(PR.delta_pct(st["d1_a"], st["d1_b"]) == 0.0)
    assert np.array_equal(ref, st["m17_a"], equal_nan=True)
    worse = Lp.assign(b=Lp["a"] * 0.9)  # исходная на 10 % ниже: L6 не лучше на каждой выборке, Δ* = +11,11 %
    sw = PR.stars(worse, block=3, n=300)
    assert PR.not_better(sw["m17_a"], sw["m17_b"]) == 1.0 and np.allclose(PR.delta_pct(sw["m17_a"], sw["m17_b"]), 100.0 * (1 / 0.9 - 1))
    better = Lp.assign(b=Lp["a"] * 1.1)
    sb = PR.stars(better, block=3, n=300)
    assert PR.not_better(sb["d1_a"], sb["d1_b"]) == 0.0
