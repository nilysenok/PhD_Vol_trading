"""Круг 8 (Z12, К11): слои Эа и +Ар. Известные ответы: арифметическое среднее ≥ геометрического (равенство только при равных прогнозах), A1 — среднее трёх закрытых компонент в уровнях, P1а — среднее всего пула в уровнях,
двенадцать правил = десять правил Э+ круга 7 + два новых; Э⁰ — те же правила по рядам без g²; мутация (г): геометрическое среднее вместо арифметического; плохие входы."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from models_v2.gl3v.gibrid import krug5_g5 as G5, pravila_dv as DV, pravila_ea as EA, pravila_p as PP, pravila_v as V
from tests.gl3v_gibrid.test_krug5_g5 import sint_df


@lru_cache(maxsize=None)
def sint_ea():
    df, cols, _ = sint_df()
    return df, cols, EA.pravila(G5.dd_df(df, cols), df, cols, True), DV.pravila(G5.dd_df(df, cols), df, cols, True)


def test_srednee_arifm_izvestnyj_otvet_i_ne_nizhe_geometricheskogo():
    F = np.array([[1.0, 4.0], [2.0, 2.0], [1e-4, 3e-4]])
    np.testing.assert_allclose(EA.srednee_arifm(F), [2.5, 2.0, 2e-4], rtol=1e-15)
    g = V.ansambl(F)
    assert (EA.srednee_arifm(F) >= g - 1e-18).all() and EA.srednee_arifm(F)[0] > g[0] and EA.srednee_arifm(F)[1] == pytest.approx(g[1])  # строгое неравенство при расхождении правил, равенство при равных
    x = np.random.default_rng(3).lognormal(0, 0.5, (200, 12))
    assert (EA.srednee_arifm(x) >= V.ansambl(x)).all()  # неравенство о средних на случайных прогнозах


def test_mutaciya_g_geometricheskoe_vmesto_arifmeticheskogo_lovitsya(monkeypatch):
    F = np.array([[1.0, 4.0], [3.0, 3.0]])
    assert EA.ansambl(F, F, 1, 0)[0] == 2.5  # Эа
    assert EA.ansambl(F, F, 0, 0)[0] == pytest.approx(2.0)  # геометрическое — не Эа
    with monkeypatch.context() as mp:
        mp.setattr(EA, "srednee_arifm", V.ansambl)  # (г) в Эа стоит геометрическое среднее
        assert EA.ansambl(F, F, 1, 0)[0] != 2.5  # известный ответ 2,5 больше не выполняется
        r = sint_ea()[2]
        assert np.abs(EA.ansambli(r, 1, 0)[0] / EA.ansambli(r, 0, 0)[0] - 1).max() == 0.0  # Эа совпадает с Э+ — различие потеряно, тест обязан это видеть
    r = sint_ea()[2]
    assert np.abs(EA.ansambli(r, 1, 0)[0] / EA.ansambli(r, 0, 0)[0] - 1).max() > 1e-4  # настоящий Эа на синтетике отличается от Э+


def test_ansambl_otkaz_na_plohih_prognozah():
    for plohoj in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            EA.srednee_arifm(np.array([[1.0, plohoj]]))
        with pytest.raises(ValueError):
            EA.ansambl(np.array([[1.0, plohoj]]), np.array([[1.0, plohoj]]), 1, 1)


def test_pravila_desyat_sovpadayut_s_krugom_7_a_dvenadcat_dobavlyayut_a1_i_p1a():
    df, cols, r, r7 = sint_ea()
    assert r["F10"].shape[1] == 10 and r["F12"].shape[1] == 12 and r["F10_0"].shape == r["F10"].shape
    np.testing.assert_array_equal(EA.ansambli(r, 0, 0)[0], r7["Eplus"])  # ансамбль десяти правил (геометрическое) = Э+ круга 7 точно
    np.testing.assert_array_equal(EA.ansambli(r, 0, 0)[1], r7["Eplus0"])  # и Э⁰ (по рядам без g²)
    np.testing.assert_array_equal(r["F12"][:, :10], r["F10"])
    dd = G5.dd_df(df, cols)
    np.testing.assert_allclose(r["F12"][:, 10], dd[list(PP.BAZA)].to_numpy(float).mean(axis=1), rtol=1e-14)  # A1: равные веса в уровнях по трём закрытым компонентам (после слоя Д)
    np.testing.assert_allclose(r["F12"][:, 11], dd[list(cols)].to_numpy(float).mean(axis=1), rtol=1e-14)  # P1а: равные веса в уровнях по всему пулу
    np.testing.assert_allclose(r["F12_0"][:, 10], df[list(PP.BAZA)].to_numpy(float).mean(axis=1), rtol=1e-14)  # Э⁰: те же правила по рядам без g²
    np.testing.assert_allclose(r["F12_0"][:, 11], df[list(cols)].to_numpy(float).mean(axis=1), rtol=1e-14)


def test_a1_otlichaetsya_ot_p1a_i_ot_geometricheskih_p1_a2():
    _, cols, r, _ = sint_ea()
    assert len(cols) > 3 and np.abs(r["F12"][:, 10] / r["F12"][:, 11] - 1).max() > 1e-3  # три компоненты и весь пул — разные средние
    assert (r["F12"][:, 10] >= r["F10"][:, 0] - 1e-15).all() and (r["F12"][:, 11] >= r["F10"][:, 1] - 1e-15).all()  # уровни не ниже логарифмов (A2, P1)


def test_gejp_menyaet_e_no_ne_e0_na_stroke_bez_gejpa_e_ravno_e0():
    df, _, r, _ = sint_ea()
    bez = (df["div_s_gap_tp"] != 1).to_numpy()
    for ea, ar in ((0, 0), (1, 0), (0, 1), (1, 1)):
        E, E0 = EA.ansambli(r, ea, ar)
        np.testing.assert_array_equal(E[bez], E0[bez])  # вне гэпа g² не прибавлен: Э = Э⁰
        assert (E[~bez] > E0[~bez]).all()  # на гэпе Э выше (g² > 0)


def test_pravila_bez_gejpa_e0_ravno_e():
    df, cols, _ = sint_df()
    r = EA.pravila(G5.dd_df(df, cols), df, cols, False)
    np.testing.assert_array_equal(r["F10"], r["F10_0"])
    np.testing.assert_array_equal(r["F12"], r["F12_0"])
