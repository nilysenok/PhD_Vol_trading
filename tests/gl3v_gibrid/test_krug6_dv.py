"""Круг 6 (Z09, К09): слой ДВ — гэп в выходную сессию. Известные ответы (F = m·Э⁰ + g² на строках ДВ, m·Э на прочих), исключение строк гэпа из оценки множителей,
Э⁰ — те же правила с теми же весами по рядам без g², мутации (б) старый порядок (g² умножается на множитель) и (в) строки гэпа не исключены из оценки."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug5_g5 as G5, krug6_g6 as G6, pravila_dv as DV, pravila_p as PP, pravila_v as V, pravila_v3 as V3
from tests.gl3v_gibrid.test_krug5_g5 import sint_df
from tests.gl3v_gibrid.test_krug6_v3 import arr, sint_vyh, v_lob


# ---- формула и маска -------------------------------------------------------------------------------------------------------------------------
def test_maska_i_primenit_izvestnyj_otvet():
    gap, yach = [1, 1, 0, 1], [1, 0, 2, 3]
    assert DV.maska(gap, yach).tolist() == [True, False, False, True]  # гэп вне ячеек выходных — не строка ДВ (Д на нём не меняется)
    m, E, E0, g2 = np.full(4, 2.0), np.full(4, 1.0), np.full(4, 0.5), np.full(4, 0.1)
    F = DV.primenit(m, E, E0, g2, DV.maska(gap, yach))
    np.testing.assert_allclose(F, [2 * 0.5 + 0.1, 2.0, 2.0, 2 * 0.5 + 0.1], rtol=1e-15)  # m·Э⁰ + g² на строках ДВ; m·Э на прочих
    assert abs((2.0 * (0.5 + 0.1)) - F[0]) == pytest.approx(0.1)  # старый порядок m·(Э⁰ + g²) дал бы на 0,1 больше


def test_maska_strogo_i_tp_ocenki():
    assert DV.maska_strogo([1, 1, 0], [1, 0, 1]).tolist() == [True, False, False]
    tp = np.array(["2025-01-02", "2025-01-03", "2025-01-06"], "datetime64[ns]")
    t2 = DV.tp_ocenki(tp, [False, True, False])
    assert (t2[[0, 2]] == tp[[0, 2]]).all() and t2[1] == DV.NIKOGDA and tp[1] == np.datetime64("2025-01-03")  # исходный массив не тронут
    assert (DV.tp_ocenki(tp, None) == tp).all()


def test_formula_staryj_poryadok_otlichaetsya():
    m, E0, g2 = np.array([1.5, 2.0]), np.array([0.01, 0.02]), np.array([0.003, 0.0])
    np.testing.assert_allclose(DV.formula(m, E0, g2), m * E0 + g2, rtol=1e-15)
    assert abs(DV.formula(m, E0, g2)[0] - m[0] * (E0[0] + g2[0])) == pytest.approx((m[0] - 1) * g2[0])
    assert DV.formula(m, E0, g2)[1] == m[1] * E0[1]  # g² = 0 — порядок не важен


# ---- исключение строк гэпа из оценки множителей ----------------------------------------------------------------------------------------------
def test_mnozhitel_ne_uchityvaet_stroki_gepa_izvestnyj_otvet_i_mutaciya_v(monkeypatch):
    d = sint_vyh(nd=100)
    ti, date, tp, rv, f = arr(d)
    kod = d["kod"].to_numpy()
    i0 = int(np.flatnonzero(kod == 206)[3])
    rv = rv.copy()
    rv[i0] = f[i0] * 40.0  # строка гэпа: огромное отношение rv/f (старый порядок раздувает множитель)
    iskl = np.zeros(len(d), bool)
    iskl[i0] = True
    ok = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"], iskl)
    m, _, mo = v_lob(ti, date, tp, rv, f, kod, iskl)
    np.testing.assert_allclose(ok["m"], m, rtol=1e-12)  # множитель по строкам без гэпа
    np.testing.assert_allclose(ok["m_ob"], mo, rtol=1e-12)
    pozzhe = (tp[i0] <= date) & (kod == 206)  # строки ячейки на даты, когда цель строки гэпа уже наступила
    assert pozzhe.any()
    with monkeypatch.context() as mp:  # (в) строки гэпа не исключены из оценки
        mp.setattr(DV, "tp_ocenki", lambda tp_, iskl_: np.array(tp_, "datetime64[ns]"))
        bad = V3.mnozhiteli_v3(ti, date, tp, rv, f, d["vyh_d"], d["vyh_tp"], iskl)
    assert (bad["m_ob"][pozzhe] > ok["m_ob"][pozzhe]).all() and not np.allclose(bad["m"], m, rtol=1e-6)  # известный ответ эту мутацию не пропускает
    assert ok["m"][i0] == pytest.approx(m[i0]) and ok["nb"][i0] <= bad["nb"][i0]  # у самой строки гэпа множитель считается, но по другим строкам


# ---- Э⁰: те же правила, те же веса, ряды без g² -----------------------------------------------------------------------------------------------
def sint_gep():
    df, cols, cal = sint_df()
    return df, cols


def test_e0_ravno_e_na_strokah_bez_gepa_i_nizhe_na_gepe_i_vesa_ot_ryadov_s_g2():
    df, cols = sint_gep()
    gap = df["div_s_gap_tp"].to_numpy() == 1
    dd = G5.dd_df(df, cols)
    r = DV.pravila(dd, df, cols)
    assert gap.sum() > 10
    assert (r["Eplus0"][~gap] == r["Eplus"][~gap]).all()  # без g² ряды те же: Э⁰ = Э+ точно
    assert (r["Eplus0"][gap] < r["Eplus"][gap]).all()  # g² > 0 поднимает каждый ряд, веса неотрицательны
    r5 = G5.pravila(dd, cols)
    np.testing.assert_allclose(r["Eplus"], r5["Eplus"], rtol=1e-13)  # Э+ тот же, что в круге 5
    np.testing.assert_allclose(r["E"], r5["E"], rtol=1e-13)
    raw = DV.pravila(df, df, cols)["Eplus"]  # если бы веса оценивались по рядам без g² — Э+ на строках после первого гэпа был бы другим
    assert np.abs(r["Eplus0"] / raw - 1).max() > 1e-6
    assert DV.pravila(dd, df, cols, nuzhen_e0=False)["Eplus0"] is not None and (DV.pravila(dd, df, cols, nuzhen_e0=False)["Eplus0"] == r["Eplus"]).all()


def test_e0_polnoe_povtornoe_vychislenie_vesov_po_pravilu_p2():
    """Э⁰ вычисляется независимо по определению: веса правила P2 (расширяющееся, уровни) из Pul по рядам с g², применены к рядам без g² вручную."""
    df, cols = sint_gep()
    dd = G5.dd_df(df, cols)
    pul, p0 = PP.Pul(dd, cols), PP.Pul(df, cols)
    w = pul.vesa_pravila("P2_Wexp_ur")
    Wt = np.stack([w[int(j0)] for j0 in pul.R.m0])[pul.R.dj]
    ruchnoj = np.where(pul.R.nk[pul.R.m0[pul.R.dj]] < 126, np.exp(p0.LX.mean(axis=1)), np.einsum("ij,ij->i", Wt, p0.X))
    np.testing.assert_allclose(p0.prognoz(w, False), ruchnoj, rtol=1e-13)
    assert np.abs(p0.prognoz(w, False) / pul.prognoz(w, False) - 1).max() > 1e-6  # те же веса, другие ряды — другой прогноз на строках гэпа


# ---- цепочка ----------------------------------------------------------------------------------------------------------------------------------
def test_cepochka_dv_stroki_dv_po_formule_prochie_po_m_na_e():
    df, cols = sint_gep()
    r = G6.schitat_h(1, df, cols)
    c = G6.kontekst(df)
    dv = DV.maska(c["gap"], c["yach"])
    assert dv.sum() >= 3  # в синтетике строки гэпа в ячейках выходных есть
    E, E0 = r["F"]["Eplus"], r["F"]["Eplus0"]
    mm = V3.mnozhiteli_v3(*c["a"], E, c["vyh_d"], c["vyh_tp"], dv, podyach=False)["m"]
    np.testing.assert_allclose(r["F"]["G6_DV"][dv], mm[dv] * E0[dv] + c["g2"][dv], rtol=1e-13)
    np.testing.assert_allclose(r["F"]["G6_DV"][~dv], (mm * E)[~dv], rtol=1e-13)
    assert (r["F"]["G6_DV"][c["yach"] == 0] == r["F"]["G5p"][c["yach"] == 0]).all()  # ячейка (0,0) не меняется
    assert (r["F"]["G6_DV"][dv] < mm[dv] * E[dv]).all() or (mm[dv] < 1).any()  # новый порядок не умножает g²


def test_cepochka_bez_strok_dv_sloj_pust_i_g5p_kruga_5():
    df, cols = sint_gep()
    df = df.assign(vyh_d=np.where(df["div_s_gap_tp"] == 1, 0.0, df["vyh_d"]), vyh_tp=np.where(df["div_s_gap_tp"] == 1, 0.0, df["vyh_tp"]))  # гэпов в выходных нет
    r = G6.schitat_h(1, df, cols)
    assert not DV.maska(df["div_s_gap_tp"], V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"])).any()
    assert (r["F"]["G6_DV"] == r["F"]["G5p"]).all() and (r["F"]["Eplus0"] == r["F"]["Eplus"]).all()  # слой пуст: Г5п побитово
    r5 = G5.schitat_h(1, df, cols)
    assert (r["F"]["G5p"] == r5["F"]["G5_E"]).all()


def test_mutaciya_b_staryj_poryadok_menyaet_prognoz_na_strokah_dv(monkeypatch):
    df, cols = sint_gep()
    ok = G6.schitat_h(1, df, cols)["F"]
    dv = DV.maska(df["div_s_gap_tp"], V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"]))
    with monkeypatch.context() as mp:
        mp.setattr(DV, "formula", lambda m, E0, g2: np.asarray(m, float) * (np.asarray(E0, float) + np.asarray(g2, float)))  # (б) g² умножается на множитель выходной сессии
        bad = G6.schitat_h(1, df, cols)["F"]
    assert np.abs(bad["G6_DV"][dv] / ok["G6_DV"][dv] - 1).max() > 1e-6  # слой ДВ различает порядки
    assert (bad["G6_DV"][~dv] == ok["G6_DV"][~dv]).all() and (bad["G5p"] == ok["G5p"]).all()  # на прочих строках и в Г5п ничего не меняется


def test_mutaciya_v_na_urovne_cepochki(monkeypatch):
    df, cols = sint_gep()
    ok = G6.schitat_h(1, df, cols)["F"]
    with monkeypatch.context() as mp:
        mp.setattr(DV, "tp_ocenki", lambda tp_, iskl_: np.array(tp_, "datetime64[ns]"))  # (в) строки гэпа не исключены из оценки множителей В2
        bad = G6.schitat_h(1, df, cols)["F"]
    assert np.abs(bad["G6_DV"] / ok["G6_DV"] - 1).max() > 1e-9
