"""Пакет Z50: цепочки круга 21 (Г21, Г21р, С21р) на синтетике (быстрые тесты; настоящие ряды — `test_paket_k21_real*.py`). Известные ответы: слой Ог-ш стоит в Э и Э⁰ до ДК и В4 и срабатывает только при общерыночном хвосте
(хвост у всех бумаг даты — срабатывает, у одной из пяти — нет); слагаемое Др — после цепочки у Г21р и до Лп у С21р (Ог-ш — до Рс); «без Ог-ш» = цепочка основы (Г19д, Г19д + слагаемое); смеси слоя складываются в приращение;
таблица слоя по годам (`po_godam_og`) считает даты с широтой ≥ 0,5 и строки срабатывания. Мутации «Ог-ш после ДК», «без условия широты» (порог 0), «слагаемое Др после Лп», «смеси на маске наоборот» ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug7_g7 as G, metr, paket_g7p as P7, paket_k21 as K, paket_s as PS_, pravila_lp as LP, pravila_rs as PS, pravila_shir as SH
from tests.gl3v_gibrid.test_paket_k19 import dr_izvestnoe, lenta_sint, poteri, terms  # noqa: F401  (dr_izvestnoe — фикстура)
from tests.gl3v_gibrid.test_krug5_g5 import sint_df
from tests.gl3v_gibrid.test_paket_s import rs_gamma_1  # noqa: F401  (фикстура)

OBSHCHIE = (280, 287)  # номера дат с хвостом у всех бумаг (287 — день гэпа: j % 40 == 7); 270 — хвост только у первой бумаги


def lenta21(nt: int = 5):
    """Синтетическая лента `nt` бумаг (5 — как у кругов 18, 19; 17 — для М17, который считается только на 17 бумагах) с прежними датами Дс (нули) и c слоя Др (единицы)."""
    if nt == 5:
        df, cols = lenta_sint()
    else:
        df, cols, _ = sint_df(nt=nt)
        df = df.assign(div_o_gap_tp=0.0, div_o_g2=0.0, dr_c=1.0, dr_c_o=1.0)
    return df.assign(dr_c19=1.0), cols


def ln_s_hvost(df, cols, h):
    """ln S = ln Э⁰ + шум; на датах OBSHCHIE — +1,0 у всех бумаг; на дате 270 — только у первой бумаги."""
    r, _ = K.ansambl(df, cols)
    dates = np.sort(df["date"].unique())
    k = df["date"].map({d: i for i, d in enumerate(dates)}).to_numpy()
    shock = np.where(np.isin(k, OBSHCHIE) | ((k == 270) & (df["ticker"] == df["ticker"].iloc[0]).to_numpy()), 1.0, 0.0)
    return np.log(np.asarray(r["Eplus0"], float)) + shock, k  # без шума: на спокойных датах x ≤ τ — слой не срабатывает сам по себе


def podgotovit(monkeypatch, nt: int) -> tuple:
    df, cols = lenta21(nt)
    lnS, k = ln_s_hvost(df, cols, 5)
    monkeypatch.setattr(K.KR, "ln_s", lambda d, c, h: None if h == 1 else lnS)  # на h1 столбцов S нет — слой пуст, как в настоящем `pravila_kr.ln_s`
    return df, cols, k


@pytest.fixture
def hvost(monkeypatch):
    return podgotovit(monkeypatch, 5)


def test_og_sh_srabatyvaet_tolko_pri_obshchem_hvoste(hvost):
    df, cols, k = hvost
    r, c = K.ansambl(df, cols)
    E, E0, og = K.og_sh(df, cols, 5, c, r["Eplus"], r["Eplus0"])
    obsh, odna = np.isin(k, OBSHCHIE), k == 270
    assert (og["og_dln"][obsh] > 0).all() and (og["og_shirina"][obsh] == 1.0).all()  # хвост у всех пяти бумаг — слой действует
    assert (og["og_dln_ish"][odna] > 0).sum() == 1 and (og["og_dln"][odna] == 0).all() and og["og_shirina"][odna].max() == pytest.approx(0.2)  # у одной из пяти (0,2 < 0,5) — исходный Ог есть, Ог-ш нет
    np.testing.assert_allclose(E, np.asarray(r["Eplus"]) * np.exp(og["og_dln"]), rtol=1e-14)
    np.testing.assert_allclose(E0, np.asarray(r["Eplus0"]) * np.exp(og["og_dln"]), rtol=1e-14)
    assert (og["og_dln"][~obsh] == 0).all()


def test_og_sh_pusto_na_h1_i_bez_stolbcov_s():
    df, cols = lenta21()
    r, c = K.ansambl(df, cols)
    E, E0, og = K.og_sh(df, cols, 1, c, r["Eplus"], r["Eplus0"])  # h1: нет прогнозов более коротких горизонтов
    np.testing.assert_array_equal(E, r["Eplus"])
    assert (og["og_dln"] == 0).all() and (og["og_shirina"] == 0).all()


def test_g21_og_do_dk_i_v4_i_mutaciya_posle_dk_i_bez_usloviya_lovyatsya(hvost, monkeypatch):
    df, cols, k = hvost
    f, r, c, ek = K.cepochka(df, cols, 5, "G21")
    np.testing.assert_allclose(f, G.cepochka7(ek["E_og"], ek["E0_og"], c, 1, 1)[0], rtol=1e-14)  # слой — на входе ядра (ДК и В4)
    f19 = P7.cepochka(df, cols)[0]
    obsh = np.isin(k, OBSHCHIE)
    assert np.abs(f / f19 - 1)[obsh].min() > 1e-3 and (f[k < OBSHCHIE[0]] == f19[k < OBSHCHIE[0]]).all()  # слой меняет прогноз на датах общего хвоста; до первой такой даты цепочка равна Г19д (позже — оценки ДК и В4 на новом входе)
    posle = f19 * np.exp(ek["og_dln"])  # мутация: поправка после ДК и В4 (на прогноз цепочки)
    assert np.abs(posle / f - 1)[k == 287].max() > 1e-3  # на дате общего хвоста с гэпом (g² добавляется ДК) порядок виден: (Э·e^δ + c·g²) ≠ (Э + c·g²)·e^δ
    monkeypatch.setattr(SH, "POROG", 0.0)  # мутация: условие широты выключено — слой равен исходному Ог
    fm = K.cepochka(df, cols, 5, "G21")[0]
    assert np.abs(fm / f - 1).max() > 1e-6 and (np.abs(fm / f19 - 1)[k == 270] > 0).any()


def test_g21r_i_s21r_slagaemoe_posle_cepochki_i_do_lp_og_do_rs(hvost, dr_izvestnoe, rs_gamma_1):
    df, cols, k = hvost
    t = terms(len(df))[0]
    f21, *_ = K.cepochka(df, cols, 5, "G21")
    fr, _, _, ek = K.cepochka(df, cols, 5, "G21r")
    np.testing.assert_allclose(fr, f21 + t, rtol=1e-12)
    np.testing.assert_allclose(ek["dr_term"], t, rtol=0, atol=0)
    f22, r, c, e22 = K.cepochka(df, cols, 22, "S21r")
    tid, date, tp, rv = c["a"]
    L = PS.sloj_rs(date, tp, rv, tid, e22["E_og"], e22["E0_og"], PS.s2_ryada(df))  # Ог-ш — до Рс; Рс — на входе после Ог-ш
    f_rs = G.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
    honest = (f_rs + t) * LP.mnozhiteli_lp(date, tp, rv, f_rs + t, 0)["m"]
    np.testing.assert_allclose(f22, honest, rtol=1e-12)
    posle = f_rs * LP.mnozhiteli_lp(date, tp, rv, f_rs, 0)["m"] + t  # мутация: слагаемое после Лп
    assert np.abs(posle / f22 - 1).max() > 1e-6
    assert (e22["og_dln"] > 0).any()  # слой действует и на h22 цепочки С


def test_bez_og_ravno_osnove_i_smesi_skladyvayutsya(hvost, dr_izvestnoe):
    df, cols, k = hvost
    t = terms(len(df))[0]
    f19 = P7.cepochka(df, cols)[0]
    for imya, osnova in (("G21", f19), ("G21r", f19 + t)):
        f, r, c, ek = K.cepochka(df, cols, 5, imya)
        out = K.sloi(df, cols, f, r, c, ek, 5, imya)
        np.testing.assert_allclose(out["Ог-ш"], osnova, rtol=1e-12)  # без Ог-ш — Г19д (Г19д + слагаемое Др)
        L0 = poteri(f, df["rv"])
        for sl in ("Дс", "Ог-ш", *(("Др",) if imya == "G21r" else ())):
            L, a, b = (poteri(out[x], df["rv"]) for x in (sl, f"{sl}: помеченные строки", f"{sl}: пересчёт оценок"))
            assert (a - L0).sum() + (b - L0).sum() == pytest.approx((L - L0).sum(), abs=1e-9)
        assert abs((poteri(out["Ог-ш: помеченные строки"], df["rv"]) - L0).sum()) > 0  # слой действует на помеченных строках
        mk = ek["og_dln"] > 0
        np.testing.assert_allclose(out["Ог-ш: помеченные строки"][~mk], f[~mk], rtol=0, atol=0)  # вне помеченных — цепочка
        nav = K.PK18.chasti("Ог-ш", f, out["Ог-ш"], ~mk)  # мутация: смеси на маске наоборот
        assert abs((poteri(nav["Ог-ш: помеченные строки"], df["rv"]) - L0).sum() - (poteri(out["Ог-ш: помеченные строки"], df["rv"]) - L0).sum()) > 1e-9


def test_sloi_osnovy_pereotsenivayut_og_a_slagaemoe_dr_prezhnee(hvost, dr_izvestnoe):
    df, cols, k = hvost
    fd, rd, cd, ed = K.cepochka(df, cols, 5, "G21")
    fr, rr, cr, er = K.cepochka(df, cols, 5, "G21r")
    od, orr = K.sloi(df, cols, fd, rd, cd, ed, 5, "G21"), K.sloi(df, cols, fr, rr, cr, er, 5, "G21r")
    t = terms(len(df))[0]
    for s in P7.SLOI:
        np.testing.assert_allclose(orr[s], od[s] + t, rtol=1e-12)  # слой основы убран, слагаемое то же
    np.testing.assert_allclose(orr["Др"], fd, rtol=1e-14)  # без Др — Г21
    assert [x for x in od if ":" not in x] == [*P7.SLOI, "Дс", "Ог-ш"] and all(np.isfinite(v).all() and (v > 0).all() for v in orr.values())
    assert np.abs(od["Э+ → A2"] / P7.cepochka(df, cols)[0] - 1).max() > 1e-6  # вариант без слоя Э+ → A2 — другая цепочка (Ог-ш переоценён на нём)


def test_s21r_sostav_sloev_i_ne_vhodit(hvost, dr_izvestnoe, rs_gamma_1):
    df, cols, k = hvost
    f, r, c, ek = K.cepochka(df, cols, 22, "S21r")
    out = K.sloi(df, cols, f, r, c, ek, 22, "S21r")
    assert [x for x in out if ":" not in x] == [*PS_.SLOI, "Дс", "Ог-ш", "Др"]
    np.testing.assert_allclose(out["Др"], PS_.sloi_s(ek["E_og"], ek["E0_og"], c, PS.s2_ryada(df), ("Rs", "Lp"))[0], rtol=1e-14)  # без Др — С21 (Лп переоценён)
    assert K.zapis("G21")["ne_vhodit"](1) == ("Ог-ш",) and K.zapis("G21")["ne_vhodit"](5) == () and K.zapis("S21r")["ne_vhodit"](1) == ("Ог-ш", "Рс") and K.zapis("S21r")["ne_vhodit"](22) == ()
    assert "gruppy" in K.zapis("G21r") and "gruppy" in K.zapis("S21r") and "gruppy" not in K.zapis("G21") and all("dop" in K.zapis(i) for i in K.CEPOCHKI)


def test_tablica_og_po_godam_dat_shirota_i_strok_srabatyvaniya(monkeypatch, dr_izvestnoe):
    df, cols, k = podgotovit(monkeypatch, 17)
    f, r, c, ek = K.cepochka(df, cols, 5, "G21")
    sl = K.sloi(df, cols, f, r, c, ek, 5, "G21")
    t = K.po_godam_og(df, f, sl, ek, 5, "T2019")
    x = t[t["god"] == 2019].iloc[0]
    assert (x["n_dat_shirota"], x["n_srab"], x["n_srab_ishodnyj"]) == (2, 34, 35)  # две даты общего хвоста × 17 бумаг; исходный Ог — ещё одна строка (хвост у одной бумаги из 17)
    assert t[t["god"] == 0].iloc[0]["n_srab"] == 34 and x["n_strok"] == int((df["date"].dt.year == 2019).sum())
    P = df[["ticker", "date", "tp", "rv"]].assign(f_c=f, f_b=sl["Ог-ш"])
    assert x["m17_cepochki"] == pytest.approx(metr.m17(P, "f_c", (2019, 2019)), abs=1e-15) and x["prirashchenie"] == pytest.approx(x["m17_bez_og"] - x["m17_cepochki"], abs=1e-15)
    assert len(x["daty_shirota"].split()) == 2 and len(x["daty_srab"].split()) == 2 and set(x["daty_srab"].split()) <= set(x["daty_shirota"].split())  # перечни дат — только для 2019 и 2022
    h1 = K.po_godam_og(df, f, sl, K.cepochka(df, cols, 1, "G21")[3], 1, "T2019")
    assert (h1["n_dat_shirota"] == 0).all() and (h1["n_srab"] == 0).all()  # на h1 слой пуст
